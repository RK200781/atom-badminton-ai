# -*- coding: utf-8 -*-
"""認識結果の CSV(1 行ずつ追記)と、発話の wav の保存。

「正解」の列は空で書き、あとで手で記入する(スタート/ストップ/コマンドなし)。
記入した CSV は、そのまま voice_eval.py --labels に渡せる。
「判定の方法」は今はすべて「ルール」。「Gemini の出力」は将来用で、今は空。
「抜けたパケット」は UDP のとき、その発話の区切り中に連番の抜けを無音で埋めた数(TCP のときは空)。
Excel でそのまま開けるよう、UTF-8(BOM 付き)で書く。

ImuLog は voice_test.py --save-imu のときだけ使う IMU の記録。
"""

import csv
import datetime
import time
from pathlib import Path

from .wav_io import write_wav

COLUMNS = [
    "時刻", "文", "判定", "一致した言葉", "判定の方法", "Geminiの出力",
    "遅れ_秒", "無音待ち_秒", "文字起こし_秒", "発話の長さ_秒", "音声の長さ_秒", "音量の最大_dBFS",
    "モデル", "装置", "捨てた理由", "最長で区切り", "音声ファイル", "抜けたパケット", "正解",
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
            "抜けたパケット": u.extra.get("lost_packets", ""),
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


IMU_COLUMNS = ["PCの時刻", "装置ID", "連番", "時刻_us", "ax", "ay", "az", "gx", "gy", "gz",
               "加速度の大きさ", "角速度の大きさ"]


class ImuLog:
    """IMU を 1 行ずつ CSV に書く(voice_logs/imu_<日時>.csv)。書き込みは 1 秒ごとにまとめて反映する。"""

    def __init__(self, directory: Path, session: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"imu_{session}.csv"
        self.count = 0
        self._file = open(self.path, "w", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._file)
        self._writer.writerow(IMU_COLUMNS)
        self._last_flush = time.monotonic()

    def write(self, imu) -> None:
        """ImuSample を 1 行書く。"""
        stamp = datetime.datetime.fromtimestamp(imu.wall_time or time.time())
        self._writer.writerow([stamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], imu.device_id, imu.seq, imu.stick_us,
                               f"{imu.ax:.4f}", f"{imu.ay:.4f}", f"{imu.az:.4f}",
                               f"{imu.gx:.2f}", f"{imu.gy:.2f}", f"{imu.gz:.2f}",
                               f"{imu.accel_mag:.4f}", f"{imu.gyro_mag:.2f}"])
        self.count += 1
        now = time.monotonic()
        if now - self._last_flush >= 1.0:
            self._file.flush()
            self._last_flush = now

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


EVENT_COLUMNS = ["時刻", "種類", "内容", "返事まで_秒", "モード"]


class EventLog:
    """Gemini Live と切り替えの記録(voice_logs/gemini_<セッション>.csv。Git の管理外)。

    種類:接続・切断・会話(聞き取った文と返事)・関数(start_launcher など)・発射機(受け付けたか)・
    切り替え(Gemini Live ⇔ 安全策)・返事まで(話し終わりから返事が届き始めるまでの秒。GitHub issue #5 の実測用)。
    """

    def __init__(self, directory: Path, session: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"gemini_{session}.csv"
        self._file = open(self.path, "w", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._file)
        self._writer.writerow(EVENT_COLUMNS)
        self._file.flush()

    def write(self, kind: str, text: str, latency: float = None, mode: str = "") -> None:
        if self._file.closed:
            return
        self._writer.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], kind, text,
                               "" if latency is None else f"{latency:.3f}", mode])
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
