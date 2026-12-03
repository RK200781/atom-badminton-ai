# -*- coding: utf-8 -*-
"""認識結果の CSV(1 行ずつ追記)と、発話の wav の保存。

「正解」の列は空で書き、あとで手で記入する(スタート/ストップ/コマンドなし)。
記入した CSV は、そのまま voice_eval.py --labels に渡せる。
「判定の方法」は今はすべて「ルール」。「Gemini の出力」は将来用で、今は空。
Excel でそのまま開けるよう、UTF-8(BOM 付き)で書く。
"""

import csv
from pathlib import Path

from .wav_io import write_wav

COLUMNS = [
    "時刻", "文", "判定", "一致した言葉", "判定の方法", "Geminiの出力",
    "遅れ_秒", "無音待ち_秒", "文字起こし_秒", "発話の長さ_秒", "音声の長さ_秒", "音量の最大_dBFS",
    "モデル", "装置", "捨てた理由", "最長で区切り", "音声ファイル", "正解",
]
COL_TEXT, COL_COMMAND, COL_WAV, COL_ANSWER = "文", "判定", "音声ファイル", "正解"


class ResultLog:
    def __init__(self, directory: Path, session: str, save_audio: bool = False):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = session
        self.save_audio = save_audio
        self.path = self.dir / f"voice_{session}.csv"
        self._count = 0
        self._file = open(self.path, "w", newline="", encoding="utf-8-sig")
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self._writer.writeheader()
        self._file.flush()

    def write(self, r) -> str:
        """VoiceResult を 1 行書く。保存した wav のファイル名を返す(保存しなければ "")。"""
        self._count += 1
        wav_name = ""
        if self.save_audio:
            wav_name = f"voice_{self.session}_{self._count:04d}.wav"
            write_wav(self.dir / wav_name, r.utterance.audio, r.utterance.sample_rate)
        u = r.utterance
        self._writer.writerow({
            "時刻": r.wall_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "文": r.text,
            "判定": r.command.label,
            "一致した言葉": r.command.matched,
            "判定の方法": r.command.method,
            "Geminiの出力": "",
            "遅れ_秒": f"{r.latency_sec:.3f}",
            "無音待ち_秒": f"{r.silence_wait_sec:.3f}",
            "文字起こし_秒": f"{r.whisper_sec:.3f}",
            "発話の長さ_秒": f"{u.speech_sec:.2f}",
            "音声の長さ_秒": f"{u.duration_sec:.2f}",
            "音量の最大_dBFS": f"{u.peak_dbfs:.1f}",
            "モデル": r.model_name,
            "装置": r.device,
            "捨てた理由": r.dropped_reason,
            "最長で区切り": "はい" if u.forced else "",
            "音声ファイル": wav_name,
            "正解": "",
        })
        self._file.flush()
        return wav_name

    @property
    def count(self) -> int:
        return self._count

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def read_rows(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
