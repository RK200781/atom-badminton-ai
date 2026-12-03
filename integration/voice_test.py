#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音声テスト版:StickS3 のマイクの声を Whisper で文字に起こし、「スタート」「ストップ」と判定できるかを試す。
発射機にはつながない(判定した結果は画面とログ・CSV に出すだけ)。Windows 側(venv_win)で動かす。

    python integration\\voice_test.py                          StickS3 からの接続を待つ
    python integration\\voice_test.py --wav X.wav              StickS3 の代わりに wav を流す(同じ TCP の形式で)
    python integration\\voice_test.py --model small --device cpu
    python integration\\voice_test.py --save-audio             区切った発話ごとの wav も保存する(比べ直すため)

記録は integration/voice_logs/(Git の管理外)に voice_<日時>.csv、voice_<日時>.log、
(--save-audio のとき)voice_<日時>_NNNN.wav。終了は Q キー、ウィンドウを閉じる、Ctrl+C。
"""

import argparse
import collections
import datetime
import logging
import secrets
import sys
import threading
import time
from pathlib import Path

import cv2

from voice import settings
from voice.commands import NONE, START, STOP
from voice.pipeline import VoicePipeline
from voice.records import ResultLog
from voice.screen import CYAN, GRAY, GREEN, RED, WHITE, YELLOW, TextScreen
from voice.segmenter import SegmenterConfig
from voice.sender import send_samples
from voice.transcriber import STATE_ERROR, STATE_LOADING, STATE_READY, WhisperEngine
from voice.wav_io import read_wav

log = logging.getLogger("voice.test")

METER_MIN_DBFS, METER_MAX_DBFS = -80.0, 0.0
COMMAND_COLORS = {START: GREEN, STOP: RED, NONE: WHITE}


# ============================================================
# ログ(コンソール・ファイル・画面)。main.py と同じ作り
# ============================================================

class RecentMessages(logging.Handler):
    def __init__(self, maxlen: int = 6):
        super().__init__(level=logging.INFO)
        self._lock_ = threading.Lock()
        self._items = collections.deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        stamp = datetime.datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        with self._lock_:
            self._items.append((stamp, record.levelno, record.getMessage()))

    def items(self):
        with self._lock_:
            return list(self._items)


def setup_logging(log_dir: Path, session: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"voice_{session}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    recent = RecentMessages()
    for handler in (console, file_handler, recent):
        root.addHandler(handler)
    return recent, [console, file_handler, recent]


# ============================================================
# 集計
# ============================================================

class Tally:
    def __init__(self):
        self.counts = {START: 0, STOP: 0, NONE: 0}
        self.dropped = 0
        self.latencies = []

    def add(self, r) -> None:
        if r.dropped:
            self.dropped += 1
            return
        self.counts[r.command.kind] += 1
        self.latencies.append(r.latency_sec)

    def latency_text(self) -> str:
        if not self.latencies:
            return "遅れ:まだありません"
        return (f"遅れ:平均 {sum(self.latencies) / len(self.latencies):.2f} 秒、"
                f"最大 {max(self.latencies):.2f} 秒({len(self.latencies)} 件)")


# ============================================================
# 画面
# ============================================================

def build_lines(status, history, tally, messages, args, csv_path, wav_note):
    rs, ws = status.receiver, status.whisper
    lines = [("音声テスト版(発射機にはつながない。判定は表示するだけ)", CYAN)]
    if rs.connected:
        lines.append((f"StickS3:接続中 {rs.peer}(接続 {rs.connections} 回目、受信 {rs.audio_packets} 個"
                      + (f"、音声以外を読み飛ばし {rs.skipped_packets} 個" if rs.skipped_packets else "") + ")",
                      GREEN))
    else:
        lines.append((f"StickS3:接続を待っています(ポート {rs.port})" + (f"  {wav_note}" if wav_note else ""),
                      YELLOW))
    lines.append(("音量", WHITE))     # この行の右にメーターを描く
    whisper_color = {STATE_READY: GREEN, STATE_LOADING: YELLOW, STATE_ERROR: RED}.get(ws.state, GRAY)
    text = f"Whisper:{ws.state}  モデル {ws.model_name}  装置 {ws.device.upper() if ws.device != '-' else '-'}"
    if ws.queued:
        text += f"  処理待ち {ws.queued} 件"
    if ws.dropped:
        text += f"  追いつかず捨てた {ws.dropped} 件"
    lines.append((text, whisper_color))
    if ws.error:
        lines.append((f"  {ws.error}", RED))
    lines.append((("話しています…" if status.segment_active else "発話待ち")
                  + f"   短すぎて捨てた音:{status.segments_discarded} 件", GREEN if status.segment_active else GRAY))
    c = tally.counts
    lines.append((f"集計:スタート {c[START]}  ストップ {c[STOP]}  コマンドなし {c[NONE]}"
                  f"  捨てた文 {tally.dropped}   {tally.latency_text()}", WHITE))
    lines.append(("", WHITE))
    lines.append(("認識した文(新しい順):時刻 判定[一致した言葉] 「文」 遅れ(無音待ち+文字起こし) 発話の長さ", GRAY))
    if not history:
        lines.append(("  (まだありません)", GRAY))
    for r in history:
        stamp = r.wall_time.strftime("%H:%M:%S")
        timing = (f"遅れ {r.latency_sec:.2f}秒({r.silence_wait_sec:.2f}+{r.whisper_sec:.2f})"
                  f" 長さ {r.utterance.speech_sec:.1f}秒")
        if r.dropped:
            reason = r.dropped_reason.split("(")[0]   # 画面では短く(詳しくは CSV)
            lines.append((f"  {stamp} 捨てた({reason}) 「{r.text}」 {timing}", GRAY))
        else:
            matched = f"[{r.command.matched}]" if r.command.matched else ""
            lines.append((f"  {stamp} {r.command.label}{matched} 「{r.text}」 {timing}",
                          COMMAND_COLORS[r.command.kind]))
    lines.append(("", WHITE))
    lines.append(("最近のメッセージ:", GRAY))
    for stamp, level, msg in messages:
        color = RED if level >= logging.ERROR else YELLOW if level >= logging.WARNING else GRAY
        lines.append((f"  {stamp} {msg}", color))
    footer = [("", WHITE),
              (f"記録:{csv_path}" + ("(発話の wav も保存)" if args.save_audio else ""), GRAY),
              ("Q:終了(ウィンドウを閉じる・Ctrl+C でも終了)", GRAY)]
    return lines, footer


def draw_meter(img, screen: TextScreen, row: int, level: float, peak: float, start_dbfs: float, continue_dbfs: float):
    x0, x1 = screen.MARGIN + 60, screen.WIDTH - screen.MARGIN - 150
    y0 = screen.line_y(row) + 4
    y1 = y0 + screen.LINE - 10

    def x_of(db):
        t = (min(max(db, METER_MIN_DBFS), METER_MAX_DBFS) - METER_MIN_DBFS) / (METER_MAX_DBFS - METER_MIN_DBFS)
        return int(x0 + t * (x1 - x0))

    cv2.rectangle(img, (x0, y0), (x1, y1), (70, 70, 70), 1)
    color = GREEN if level >= start_dbfs else (120, 160, 120)
    if level > METER_MIN_DBFS:
        cv2.rectangle(img, (x0 + 1, y0 + 1), (x_of(level), y1 - 1), color, -1)
    cv2.line(img, (x_of(peak), y0), (x_of(peak), y1), WHITE, 2)
    cv2.line(img, (x_of(start_dbfs), y0 - 3), (x_of(start_dbfs), y1 + 3), YELLOW, 2)       # 開始のしきい値
    cv2.line(img, (x_of(continue_dbfs), y0 - 3), (x_of(continue_dbfs), y1 + 3), (40, 140, 160), 1)
    cv2.putText(img, f"{level:6.1f} dBFS" if level > -120 else "  --- dBFS", (x1 + 10, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


def render(screen, status, history, tally, messages, args, csv_path, wav_note, seg_cfg):
    body, footer = build_lines(status, history, tally, messages, args, csv_path, wav_note)
    body = screen.wrap(body)
    footer = screen.wrap(footer)
    room = screen.max_lines() - len(footer)
    lines = body[:room] + [("", WHITE)] * max(0, room - len(body)) + footer
    img = screen.render(lines)
    meter_row = next(i for i, (t, _) in enumerate(lines) if t == "音量")
    rs = status.receiver
    draw_meter(img, screen, meter_row, rs.level_dbfs, rs.peak_dbfs, seg_cfg.start_dbfs, seg_cfg.continue_dbfs)
    return img


# ============================================================
# wav を流す(StickS3 の代わり)
# ============================================================

class WavFeeder:
    """Whisper の準備ができるのを待ってから、wav を TCP で自分に送る(StickS3 と同じ道を通す)。"""

    def __init__(self, path: Path, pipeline: VoicePipeline, realtime: bool = True):
        self.path, self.pipeline, self.realtime = path, pipeline, realtime
        self.note = "wav を準備中"
        self.done = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="voice-wav", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _run(self):
        try:
            samples = read_wav(self.path)
            self.note = "Whisper の準備を待ってから wav を送ります"
            while not self._stop.is_set():
                state = self.pipeline.status().whisper.state
                if state == STATE_READY:
                    break
                if state == STATE_ERROR:
                    self.note = "Whisper がエラーのため、wav を送りません"
                    return
                time.sleep(0.2)
            else:
                return
            log.info("wav を送ります:%s(%.1f 秒)", self.path, len(samples) / settings.SAMPLE_RATE)
            self.note = "wav を送信中"
            send_samples("127.0.0.1", self.pipeline.port, samples, realtime=self.realtime, stop_event=self._stop)
            self.note = "wav の送信が終わりました"
            log.info("wav の送信が終わりました。")
        except Exception as e:
            self.note = f"wav を送れませんでした: {e}"
            log.error("wav を送れませんでした: %s", e)
        finally:
            self.done.set()


# ============================================================
# 起動
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="音声テスト版(StickS3 のマイク → Whisper → スタート/ストップの判定)")
    p.add_argument("--port", type=int, default=settings.LISTEN_PORT, help=f"受信ポート(既定 {settings.LISTEN_PORT})")
    p.add_argument("--model", default=settings.WHISPER_MODEL, help=f"Whisper のモデル(既定 {settings.WHISPER_MODEL})")
    p.add_argument("--device", default=settings.WHISPER_DEVICE, choices=["auto", "cuda", "cpu"],
                   help="Whisper を動かす装置(既定 auto:GPU が使えれば GPU)")
    p.add_argument("--hint", default=settings.WHISPER_HINT,
                   help="Whisper に渡す言葉のヒント(例 \"スタート、ストップ\"。既定はなし)")
    p.add_argument("--no-fallback", action="store_true",
                   help="自信がなくても温度を上げてやり直さない(雑音が多いときに速くなる)")
    p.add_argument("--save-audio", action="store_true", help="区切った発話ごとの wav を保存する(既定は保存しない)")
    p.add_argument("--wav", type=Path, default=None, metavar="FILE", help="StickS3 の代わりに wav を流す")
    p.add_argument("--wav-fast", action="store_true", help="--wav を実際の速さでなく、できるだけ速く流す")
    p.add_argument("--quit-after-wav", action="store_true", help="--wav を流し終えて判定が出たら終了する")
    p.add_argument("--log-dir", type=Path, default=settings.LOG_DIR, help=f"記録のフォルダ(既定 {settings.LOG_DIR})")
    p.add_argument("--start-dbfs", type=float, default=settings.SEG_START_DBFS,
                   help=f"発話の開始とみなす音量(既定 {settings.SEG_START_DBFS})")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.wav is not None and not args.wav.exists():
        print(f"wav が見つかりません: {args.wav}", file=sys.stderr)
        return 2
    session = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
    recent, handlers = setup_logging(args.log_dir, session)
    seg_cfg = SegmenterConfig(start_dbfs=args.start_dbfs,
                              continue_dbfs=args.start_dbfs + (settings.SEG_CONTINUE_DBFS - settings.SEG_START_DBFS))
    engine = WhisperEngine(model_name=args.model, device=args.device, hint=args.hint,
                           temperature_fallback=not args.no_fallback)
    pipeline = VoicePipeline(port=args.port, engine=engine, segmenter_config=seg_cfg)
    result_log = None
    feeder = None
    exit_code = 0
    window_open = False
    try:
        result_log = ResultLog(args.log_dir, session, save_audio=args.save_audio)
        log.info("音声テスト版を起動します(モデル %s、装置 %s、記録 %s)。", args.model, args.device, result_log.path)
        if args.hint:
            log.info("Whisper に言葉のヒントを渡します:「%s」", args.hint)
        try:
            pipeline.start()
        except OSError as e:
            log.error("ポート %d で待ち受けできませんでした: %s(別のプログラムが使っていないか確認)", args.port, e)
            return 1
        if args.wav is not None:
            feeder = WavFeeder(args.wav, pipeline, realtime=not args.wav_fast)
            feeder.start()
        screen = TextScreen()
        history = collections.deque(maxlen=settings.HISTORY_SIZE)
        tally = Tally()
        cv2.namedWindow(settings.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        window_open = True
        done_since = None
        while True:
            for r in pipeline.results():
                history.appendleft(r)
                tally.add(r)
                result_log.write(r)
            status = pipeline.status()
            wav_note = feeder.note if feeder is not None else ""
            cv2.imshow(settings.WINDOW_NAME, render(screen, status, history, tally, recent.items(), args,
                                                    result_log.path, wav_note, seg_cfg))
            key = cv2.waitKey(settings.UI_REFRESH_MS) & 0xFF
            if key in (ord("q"), ord("Q")):
                log.info("Q キーが押されたので終了します。")
                break
            if cv2.getWindowProperty(settings.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                log.info("画面が閉じられたので終了します。")
                break
            if args.quit_after_wav and feeder is not None and feeder.done.is_set():
                # 送り終えてから、区切り・文字起こしが残っていないのを確かめて終わる
                busy = (status.segment_active or status.whisper.queued or status.whisper.working
                        or status.whisper.state == STATE_LOADING)
                done_since = None if busy else (done_since or time.monotonic())
                if done_since is not None and time.monotonic() - done_since > 1.5:
                    log.info("wav を流し終えたので終了します。")
                    break
    except KeyboardInterrupt:
        log.info("Ctrl+C が押されたので終了します。")
    except Exception:
        log.exception("エラーで終了します。")
        exit_code = 1
    finally:
        if feeder is not None:
            feeder.stop()
        pipeline.stop()
        # 終了の直前に出た結果も記録する
        if result_log is not None:
            for r in pipeline.results():
                result_log.write(r)
            log.info("認識結果 %d 件を記録しました:%s", result_log.count, result_log.path)
            result_log.close()
        if window_open:
            cv2.destroyAllWindows()
        for h in handlers:
            logging.getLogger().removeHandler(h)
            h.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
