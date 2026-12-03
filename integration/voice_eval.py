#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保存した発話の wav(voice_test.py --save-audio)を、別のモデルや設定で文字起こしし直して比べる。

    # 認識結果の CSV の「正解」列を手で記入してから、その CSV をそのまま渡す(wav の場所は CSV から分かる)
    python integration\\voice_eval.py --labels integration\\voice_logs\\voice_20261203_101500_ab12.csv

    # モデルとヒントの組み合わせを比べる(モデル × ヒントのすべての組み合わせ)
    python integration\\voice_eval.py --labels X.csv --models small large-v3-turbo --hints "" "スタート、ストップ"

    # 正解なしで、wav を直接(フォルダなら voice_*.wav すべて)
    python integration\\voice_eval.py integration\\voice_logs

    # 発話の区切りのしきい値を変えたら、同じ wav が区切られるか(捨てられないか)も確かめる
    python integration\\voice_eval.py --labels X.csv --resegment --start-dbfs -30

正解は「スタート」「ストップ」「コマンドなし」(start / stop / none、なし でもよい)。空の行は正解率に数えない。
結果は画面に表で出し、integration/voice_logs/eval_<日時>.csv にも 1 発話 1 行で保存する。
CSV の「判定」列(録ったときの判定)も、比べるため「録ったとき」として正解率を出す。
"""

import argparse
import csv
import datetime
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from voice import settings
from voice.commands import LABELS, START, STOP, parse_label
from voice.pipeline import judge
from voice.records import COL_ANSWER, COL_COMMAND, COL_TEXT, COL_WAV, read_rows
from voice.segmenter import Segmenter, SegmenterConfig
from voice.transcriber import WhisperEngine
from voice.wav_io import read_wav, to_float32

log = logging.getLogger("voice.eval")

LABEL_TO_KIND = {v: k for k, v in LABELS.items()}


@dataclass
class Item:
    wav: Path               # 無ければ None(録ったときの判定だけ使う)
    answer: str = None      # START / STOP / NONE / None(正解なし)
    original_text: str = ""
    original_kind: str = None


@dataclass
class Score:
    name: str
    n: int = 0
    labeled: int = 0
    correct: int = 0
    missed_start: int = 0       # 正解がスタートなのに、スタートにならなかった
    missed_stop: int = 0        # 正解がストップなのに、ストップにならなかった
    false_start: int = 0        # 正解がスタート以外なのに、スタートになった
    false_stop: int = 0         # 正解がストップ以外なのに、ストップになった
    times: list = field(default_factory=list)

    def add(self, answer, kind, sec=None):
        self.n += 1
        if sec is not None:
            self.times.append(sec)
        if answer is None:
            return
        self.labeled += 1
        self.correct += answer == kind
        self.missed_start += answer == START and kind != START
        self.missed_stop += answer == STOP and kind != STOP
        self.false_start += answer != START and kind == START
        self.false_stop += answer != STOP and kind == STOP

    def row(self):
        acc = f"{100 * self.correct / self.labeled:5.1f}%" if self.labeled else "   - "
        t = f"{np.mean(self.times):.2f}/{np.max(self.times):.2f}" if self.times else "-"
        return [self.name, str(self.n), f"{self.correct}/{self.labeled}", acc, str(self.missed_start),
                str(self.missed_stop), str(self.false_start), str(self.false_stop), t]


HEADER = ["設定", "件数", "正解", "正解率", "スタート見逃し", "ストップ見逃し", "誤ってスタート", "誤ってストップ",
          "文字起こし秒 平均/最大"]


def print_table(rows):
    widths = [max(_w(r[i]) for r in [HEADER] + rows) for i in range(len(HEADER))]
    for r in [HEADER] + rows:
        print("  ".join(c + " " * (widths[i] - _w(c)) for i, c in enumerate(r)))


def _w(s):
    return sum(2 if ord(c) > 0x2E7F else 1 for c in s)


def load_items(args):
    items = []
    for csv_path in args.labels or []:
        for row in read_rows(csv_path):
            wav = (csv_path.parent / row[COL_WAV]) if row.get(COL_WAV) else None
            answer = parse_label(row.get(COL_ANSWER, ""))
            if row.get(COL_ANSWER, "").strip() and answer is None:
                log.warning("%s: 正解「%s」が読めないので、正解なしとして扱います。", csv_path.name, row[COL_ANSWER])
            items.append(Item(wav if wav is not None and wav.exists() else None, answer,
                              row.get(COL_TEXT, ""), LABEL_TO_KIND.get(row.get(COL_COMMAND, ""))))
            if wav is not None and not wav.exists():
                log.warning("wav が見つかりません: %s", wav)
    for path in args.wav or []:
        paths = sorted(path.glob("voice_*.wav")) if path.is_dir() else [path]
        items += [Item(p) for p in paths]
    return items


def transcribe_item(engine, item, args):
    audio = read_wav(item.wav)
    if not args.resegment:
        t0 = time.monotonic()
        text = engine.transcribe(to_float32(audio)).text
        return text, time.monotonic() - t0, ""
    # 前後に無音を足して区切り直す(しきい値を変えたら、捨てられたり分かれたりしないか)
    cfg = SegmenterConfig(start_dbfs=args.start_dbfs,
                          continue_dbfs=args.start_dbfs + (settings.SEG_CONTINUE_DBFS - settings.SEG_START_DBFS))
    seg = Segmenter(cfg)
    pad = np.zeros(settings.SAMPLE_RATE, np.int16)
    utts = seg.feed(np.concatenate([pad, audio, pad, pad]), 0.0) + seg.flush(0.0)
    if not utts:
        return "", 0.0, "区切りで捨てた"
    t0 = time.monotonic()
    text = "".join(engine.transcribe(to_float32(u.audio)).text for u in utts)
    note = f"{len(utts)} つに分かれた" if len(utts) > 1 else ""
    return text, time.monotonic() - t0, note


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="保存した発話の wav を、モデルや設定を変えて文字起こしし直して比べる")
    p.add_argument("wav", type=Path, nargs="*", help="wav ファイル、または voice_*.wav のあるフォルダ")
    p.add_argument("--labels", type=Path, nargs="+", help="voice_test.py の認識結果の CSV(「正解」列を記入したもの)")
    p.add_argument("--models", nargs="+", default=[settings.WHISPER_MODEL])
    p.add_argument("--hints", nargs="+", default=[settings.WHISPER_HINT],
                   help='言葉のヒント。"" でヒントなし。例 --hints "" "スタート、ストップ"')
    p.add_argument("--device", default=settings.WHISPER_DEVICE, choices=["auto", "cuda", "cpu"])
    p.add_argument("--beam-size", type=int, default=settings.WHISPER_BEAM_SIZE)
    p.add_argument("--no-fallback", action="store_true", help="自信がなくても温度を上げてやり直さない(速くなる)")
    p.add_argument("--resegment", action="store_true", help="--start-dbfs で区切り直してから文字起こしする")
    p.add_argument("--start-dbfs", type=float, default=settings.SEG_START_DBFS)
    p.add_argument("--out", type=Path, default=None, help="結果の CSV(既定 voice_logs/eval_<日時>.csv)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.labels and not args.wav:
        print("--labels か wav を指定してください(-h で使い方)", file=sys.stderr)
        return 2
    items = load_items(args)
    audio_items = [it for it in items if it.wav is not None]
    print(f"発話 {len(items)} 件(wav あり {len(audio_items)} 件、正解あり {sum(it.answer is not None for it in items)} 件)")

    scores = []
    if args.labels:
        base = Score("録ったとき")
        for it in items:
            if it.original_kind is not None:
                base.add(it.answer, it.original_kind)
        scores.append(base)

    out = args.out or settings.LOG_DIR / f"eval_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["設定", "モデル", "装置", "ヒント", "音声ファイル", "正解", "文", "判定", "一致した言葉",
                         "捨てた理由", "区切り直し", "文字起こし_秒", "録ったときの文", "録ったときの判定"])
        for model in args.models:
            if not audio_items:
                break
            engine = WhisperEngine(model_name=model, device=args.device, beam_size=args.beam_size,
                                   temperature_fallback=not args.no_fallback)
            try:
                engine.load()
            except Exception as e:
                log.error("モデル %s を読み込めませんでした: %s", model, e)
                continue
            for hint in args.hints:
                engine.hint = hint or None
                name = f"{model}/{engine.device}" + (f"/ヒント「{hint}」" if hint else "") + \
                       (f"/区切り{args.start_dbfs:g}dB" if args.resegment else "") + \
                       ("/やり直しなし" if args.no_fallback else "")
                score = Score(name)
                print(f"--- {name} ---", flush=True)
                for it in audio_items:
                    text, sec, note = transcribe_item(engine, it, args)
                    command, reason = judge(text)
                    score.add(it.answer, command.kind, sec)
                    mark = "" if it.answer is None else ("○" if it.answer == command.kind else "×")
                    print(f"  {mark}{it.wav.name}: 「{text}」→ {command.label}"
                          + (f"(正解 {LABELS[it.answer]})" if it.answer else "") + (f" {reason}" if reason else ""))
                    writer.writerow([name, model, engine.device, hint, it.wav.name,
                                     LABELS[it.answer] if it.answer else "", text, command.label, command.matched,
                                     reason, note, f"{sec:.3f}", it.original_text,
                                     LABELS[it.original_kind] if it.original_kind else ""])
                scores.append(score)
    print()
    print_table([s.row() for s in scores])
    print(f"\n1 発話ごとの結果: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
