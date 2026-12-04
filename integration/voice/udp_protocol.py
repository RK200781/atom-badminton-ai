# -*- coding: utf-8 -*-
"""今の StickS3 のファームウェアの UDP の形式(mic_IMU.ipynb で受信を確認済みのもの)。通信そのものは扱わない。

音声(PC の 5004 番)
    見出し 18 バイト(struct "<8sIIH"、リトルエンディアン)+ PCM
        装置ID    8 バイトの ASCII(後ろは \\0 で埋める。例 RACKET2)
        連番      uint32
        時刻_us   uint32(StickS3 の起動からのマイクロ秒。約 71.6 分で一周して 0 に戻る)
        サンプル数 uint16(常に 320)
    PCM は 16kHz・16bit(符号付き、リトルエンディアン)・モノラルの 320 サンプル(20ms)。1 パケット 658 バイト

IMU とボタンのコマンド(PC の 5001 番)。UTF-8 のテキスト 1 行
    装置ID,連番,時刻_us,ax,ay,az,gx,gy,gz       加速度は G、角速度は deg/s。1 秒に 100 回
    装置ID,CMD,START  /  装置ID,CMD,STOP        StickS3 のボタン
"""

import math
import struct
from dataclasses import dataclass

import numpy as np

from . import settings

AUDIO_HEADER = struct.Struct("<8sIIH")
AUDIO_HEADER_SIZE = AUDIO_HEADER.size                   # 18
AUDIO_SAMPLES = settings.UDP_AUDIO_SAMPLES              # 320
AUDIO_PACKET_SIZE = AUDIO_HEADER_SIZE + AUDIO_SAMPLES * 2   # 658

U32 = 1 << 32
BUTTON_SOURCE = "ボタン"     # 音声の「スタート」「ストップ」と区別するため


class BadPacket(ValueError):
    """形式が合わないパケット・行(捨てて数える)。"""


# ============================================================
# 音声
# ============================================================

@dataclass(frozen=True)
class AudioPacket:
    device_id: str
    seq: int
    stick_us: int
    samples: np.ndarray      # int16、320 個


def parse_audio_packet(data: bytes) -> AudioPacket:
    if len(data) < AUDIO_HEADER_SIZE:
        raise BadPacket(f"短すぎます({len(data)} バイト)")
    raw_id, seq, stick_us, count = AUDIO_HEADER.unpack_from(data, 0)
    if count != AUDIO_SAMPLES:
        raise BadPacket(f"サンプル数が {count} です({AUDIO_SAMPLES} のはず)")
    if len(data) != AUDIO_PACKET_SIZE:
        raise BadPacket(f"長さが {len(data)} バイトです({AUDIO_PACKET_SIZE} のはず)")
    device_id = raw_id.split(b"\0", 1)[0].decode("ascii", errors="replace")
    samples = np.frombuffer(data, dtype="<i2", count=count, offset=AUDIO_HEADER_SIZE).astype(np.int16)
    return AudioPacket(device_id, seq, stick_us, samples)


def encode_audio_packet(device_id: str, seq: int, stick_us: int, samples: np.ndarray) -> bytes:
    samples = np.asarray(samples, dtype=np.int16)
    if samples.size != AUDIO_SAMPLES:
        raise ValueError(f"サンプル数は {AUDIO_SAMPLES} にする({samples.size} 個でした)")
    raw_id = device_id.encode("ascii")[:8]
    return AUDIO_HEADER.pack(raw_id, seq % U32, stick_us % U32, samples.size) + samples.astype("<i2").tobytes()


# ============================================================
# IMU とボタンのコマンド
# ============================================================

@dataclass
class ImuSample:
    device_id: str
    seq: int
    stick_us: int
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    pc_time: float = 0.0            # 受け取った時刻(monotonic)
    wall_time: float = 0.0          # 受け取った時刻(time.time())

    @property
    def accel_mag(self) -> float:
        return math.sqrt(self.ax ** 2 + self.ay ** 2 + self.az ** 2)

    @property
    def gyro_mag(self) -> float:
        return math.sqrt(self.gx ** 2 + self.gy ** 2 + self.gz ** 2)


@dataclass
class ButtonCommand:
    device_id: str
    command: str                    # "START" / "STOP"(そのほかの文字も、そのまま入れる)
    source: str = BUTTON_SOURCE
    pc_time: float = 0.0
    wall_time: float = 0.0
    peer: str = ""


def parse_text_line(line: str):
    """1 行 → ImuSample か ButtonCommand。合わなければ BadPacket。"""
    values = [v.strip() for v in line.strip().split(",")]
    if len(values) == 3 and values[1] == "CMD":
        if not values[0] or not values[2]:
            raise BadPacket(f"コマンドの行が空です: {line!r}")
        return ButtonCommand(values[0], values[2])
    if len(values) != 9:
        raise BadPacket(f"項目の数が {len(values)} です(IMU は 9、コマンドは 3): {line[:60]!r}")
    try:
        seq, stick_us = int(values[1]), int(values[2])
        nums = [float(v) for v in values[3:]]
    except ValueError:
        raise BadPacket(f"数字にできない値があります: {line[:60]!r}") from None
    if not all(math.isfinite(v) for v in nums):
        raise BadPacket(f"数字でない値があります: {line[:60]!r}")
    return ImuSample(values[0], seq, stick_us, *nums)


def parse_text_packet(data: bytes):
    """5001 番のパケット → (読めたもののリスト, 捨てた行の数)。1 つのパケットに複数の行があっても読む。"""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [], 1
    items, bad = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            items.append(parse_text_line(line))
        except BadPacket:
            bad += 1
    if not items and bad == 0:
        bad = 1     # 空のパケット
    return items, bad


def encode_imu_line(device_id, seq, stick_us, ax, ay, az, gx, gy, gz) -> bytes:
    return (f"{device_id},{seq},{stick_us % U32},{ax:.3f},{ay:.3f},{az:.3f},{gx:.1f},{gy:.1f},{gz:.1f}"
            .encode("utf-8"))


def encode_command_line(device_id: str, command: str) -> bytes:
    return f"{device_id},CMD,{command}".encode("utf-8")


# ============================================================
# 時刻・連番の折り返し
# ============================================================

def u32_diff(a: int, b: int) -> int:
    """a − b を、uint32 の一周(2^32)をまたいでも正しく出す(−2^31 〜 2^31−1)。"""
    return ((a - b + (1 << 31)) % U32) - (1 << 31)


class Unwrapper:
    """一周して 0 に戻る uint32 の値を、増え続ける整数に直す(StickS3 の時刻_us 用)。"""

    def __init__(self):
        self._last = None
        self._value = None

    def reset(self) -> None:
        self._last = self._value = None

    def __call__(self, raw: int) -> int:
        if self._last is None:
            self._value = raw
        else:
            self._value += u32_diff(raw, self._last)
        self._last = raw
        return self._value


# ============================================================
# 音声の連番
# ============================================================

ACCEPT = "受け付け"          # 次の連番
FILL = "無音で埋める"        # 少し抜けた。抜けた分を無音で埋めてから受け付ける
RESTART = "やり直し"         # 最初のパケット、大きな抜け、大きく戻った、しばらく届かなかった後
DROP = "捨てる"              # 順番違い・重複


@dataclass
class SeqDecision:
    action: str
    missing: int = 0        # FILL のとき、抜けたパケットの数
    reason: str = ""        # RESTART のときの理由


@dataclass
class SequenceTracker:
    """音声パケットの連番を見て、どう扱うかを決める。"""
    fill_max_packets: int = int(round(settings.UDP_FILL_MAX_SEC / (AUDIO_SAMPLES / settings.SAMPLE_RATE)))
    restart_back_packets: int = settings.UDP_RESTART_BACK_PACKETS
    alive_sec: float = settings.UDP_ALIVE_SEC
    last_seq: int = None
    last_time: float = None
    filled: int = 0             # 無音で埋めたパケットの数
    big_gaps: int = 0           # 大きく飛んだ回数
    lost_in_big_gaps: int = 0   # 大きく飛んだときに抜けたパケットの数(埋めていない)
    restarts: int = 0           # StickS3 の再起動とみなした回数(大きく戻った)
    dropped_old: int = 0        # 順番違い・重複で捨てた数

    def check(self, seq: int, now: float) -> SeqDecision:
        last, last_time = self.last_seq, self.last_time
        if last is None:
            return self._accept(seq, now, SeqDecision(RESTART, reason="最初のパケット"))
        if last_time is not None and now - last_time > self.alive_sec:
            return self._accept(seq, now, SeqDecision(RESTART, reason=f"{now - last_time:.1f} 秒届かなかった後"))
        d = u32_diff(seq, last)
        if d == 1:
            return self._accept(seq, now, SeqDecision(ACCEPT))
        if d > 1:
            missing = d - 1
            if missing <= self.fill_max_packets:
                self.filled += missing
                return self._accept(seq, now, SeqDecision(FILL, missing=missing))
            self.big_gaps += 1
            self.lost_in_big_gaps += missing
            return self._accept(seq, now, SeqDecision(RESTART, reason=f"連番が {missing} 個飛んだ"))
        if -d > self.restart_back_packets:
            self.restarts += 1
            return self._accept(seq, now, SeqDecision(RESTART, reason=f"連番が {last} から {seq} に戻った(再起動)"))
        self.dropped_old += 1
        return SeqDecision(DROP)

    def _accept(self, seq, now, decision):
        self.last_seq, self.last_time = seq, now
        return decision
