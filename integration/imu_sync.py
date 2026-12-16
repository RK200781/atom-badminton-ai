# -*- coding: utf-8 -*-
"""IMU(StickS3)の時刻を PC の時刻に直す。後の段階が使えるよう、補正した IMU を一定の秒数ためておく。

StickS3 の時刻 stick_us は uint32 の µs(約 71.6 分で一周)。PC で受け取った時刻 pc_time(monotonic)は
Wi-Fi の遅れで揺れる(遅れは 0 以上で、ときどき大きい)。そこで

    基準 = 直近 IMU_SYNC_WINDOW_SEC 秒の (pc_time − StickS3 の時刻) の最小値(遅れが一番小さかったパケット)
    補正した時刻 = StickS3 の時刻 + 基準

とする。補正した時刻は PC の monotonic と同じ物差しなので、カメラの時刻(camera_worker の t_mono から
config.CAMERA_LATENCY_SEC を引いたもの)と比べられる。

    sync = ImuSync()
    item = sync.add(sample)            # ImuSample → CorrectedImu(t が補正した時刻)
    sync.buffer.between(t0, t1)        # 時刻 t0〜t1 の IMU(古い順)
    sync.status(now)                   # 受信の有無、1 秒あたりの数、推定した遅れ

扱うこと:一周、StickS3 の再起動(時刻が大きく戻る・基準が大きくずれる → 作り直す)、時計の速さのずれ
(窓の中の最小値なので、ずれは窓の長さ分しか効かない)、パケットの抜け(連番で数える)、順番違い
(届いた順に関係なく、それぞれの StickS3 の時刻で補正する)。

通信・画面・ファイルには触らない(テストで合成データを入れて確かめる)。
"""

import bisect
import collections
import statistics
from dataclasses import dataclass
from typing import List, Optional

import config

U32 = 1 << 32
HALF = U32 // 2


@dataclass
class CorrectedImu:
    t: float                    # 補正した時刻(PC の monotonic の物差し)
    delay: float                # 受け取るまでの遅れの推定 = pc_time − t(秒。0 以上)
    sample: object              # 元の ImuSample


@dataclass
class ImuSyncStatus:
    receiving: bool
    rate: float                 # 直近 1 秒の数
    delay_ms: Optional[float]   # 直近 1 秒の、遅れの推定の中央値(ms)
    settled: bool               # 基準を決めるのに十分なデータがあるか
    count: int = 0
    lost: int = 0               # 連番の抜けの数
    out_of_order: int = 0       # 順番違い・重複の数
    restarts: int = 0           # StickS3 の再起動とみなした回数


class StickClock:
    """StickS3 の時刻(uint32 µs)→ PC の monotonic の物差し。"""

    def __init__(self, window_sec: float = config.IMU_SYNC_WINDOW_SEC,
                 reboot_jump_sec: float = config.IMU_REBOOT_JUMP_SEC):
        self.window_sec = window_sec
        self.reboot_jump_sec = reboot_jump_sec
        self.restarts = 0
        self._reset()

    def _reset(self) -> None:
        self._wraps = 0
        self._last_raw = None
        self._mins = collections.deque()    # (pc_time, offset)。offset が小さい順に並ぶ(窓の最小値用)
        self._first_pc = None
        self._high_since = None

    @property
    def offset(self) -> Optional[float]:
        return self._mins[0][1] if self._mins else None

    def settled(self, now: float) -> bool:
        return self._first_pc is not None and now - self._first_pc >= min(2.0, self.window_sec)

    def add(self, stick_us: int, pc_time: float) -> float:
        """1 つ入れて、補正した時刻を返す。"""
        stick_sec = self._unwrap(int(stick_us) % U32)
        if stick_sec is None:                   # 再起動:基準を作り直す
            self.restarts += 1
            self._reset()
            stick_sec = self._unwrap(int(stick_us) % U32)
        off = pc_time - stick_sec
        if self._jumped(off, pc_time):
            # 時刻は続いているように見えるが、基準が大きくずれた(電源を入れ直して、たまたま近い時刻だった等)
            self.restarts += 1
            self._reset()
            stick_sec = self._unwrap(int(stick_us) % U32)
            off = pc_time - stick_sec
        if self._first_pc is None:
            self._first_pc = pc_time
        while self._mins and self._mins[-1][1] >= off:
            self._mins.pop()
        self._mins.append((pc_time, off))
        while self._mins[0][0] < pc_time - self.window_sec and len(self._mins) > 1:
            self._mins.popleft()
        return stick_sec + self.offset

    def _jumped(self, off: float, pc_time: float) -> bool:
        """基準が大きくずれたか。StickS3 の時刻が PC より大きく進んだら、すぐ。
        遅れて見える(Wi-Fi が一時止まった)だけかもしれないので、大きく遅れた状態が 2 秒続いたときだけ。"""
        base = self.offset
        if base is None:
            return False
        if off < base - self.reboot_jump_sec:
            return True
        if off > base + self.reboot_jump_sec:
            if self._high_since is None:
                self._high_since = pc_time
            return pc_time - self._high_since >= 2.0
        self._high_since = None
        return False

    def _unwrap(self, raw: int) -> Optional[float]:
        """一周をつなげた秒。時刻が大きく戻った(再起動)なら None。"""
        if self._last_raw is None:
            self._last_raw = raw
            return raw / 1e6
        d = raw - self._last_raw
        wraps = self._wraps
        if d < -HALF:                           # 一周した
            self._wraps += 1
            wraps = self._wraps
            self._last_raw = raw
        elif d > HALF:                          # 一周する前の、遅れて届いた分
            wraps -= 1
        elif d < 0:
            if -d > self.reboot_jump_sec * 1e6:
                return None                     # 大きく戻った = 再起動
            # 少しだけ戻った = 順番違い。_last_raw は進めない
        else:
            self._last_raw = raw
        return (raw + wraps * U32) / 1e6


class ImuBuffer:
    """補正した IMU を、時刻の順に、一定の秒数ためておく。"""

    def __init__(self, seconds: float = config.IMU_BUFFER_SEC):
        self.seconds = seconds
        self._times: List[float] = []
        self._items: List[CorrectedImu] = []

    def add(self, item: CorrectedImu) -> None:
        i = bisect.bisect_right(self._times, item.t)    # 順番違いでも時刻の順に入れる
        self._times.insert(i, item.t)
        self._items.insert(i, item)
        newest = self._times[-1]
        cut = bisect.bisect_left(self._times, newest - self.seconds)
        if cut:
            del self._times[:cut]
            del self._items[:cut]

    def between(self, t0: float, t1: float) -> List[CorrectedImu]:
        """時刻 t0 以上 t1 以下の IMU(古い順)。"""
        return self._items[bisect.bisect_left(self._times, t0):bisect.bisect_right(self._times, t1)]

    def latest(self) -> Optional[CorrectedImu]:
        return self._items[-1] if self._items else None

    def __len__(self) -> int:
        return len(self._items)


class ImuSync:
    """StickClock + ImuBuffer + 受信の数え方(連番の抜け・順番違い、1 秒あたりの数、遅れ)。"""

    def __init__(self, clock: StickClock = None, buffer: ImuBuffer = None, alive_sec: float = config.IMU_ALIVE_SEC):
        self.clock = StickClock() if clock is None else clock
        self.buffer = ImuBuffer() if buffer is None else buffer
        self.alive_sec = alive_sec
        self.count = 0
        self.lost = 0
        self.out_of_order = 0
        self._last_seq = None
        self._device = None     # 直前の IMU の装置ID(ラケットが切り替わったら、時刻合わせを作り直す)
        self._missing = collections.deque(maxlen=200)   # 抜けとして数えた連番(後から届いたら数え直す)
        self._last_pc = None
        self._recent = collections.deque()      # (pc_time, delay)

    def add(self, sample) -> CorrectedImu:
        device = getattr(sample, "device_id", None)
        if device != self._device:
            if self._device is not None:    # 別の StickS3:時計も連番も続いていない
                self.clock.restarts += 1
                self.clock._reset()
                self._last_seq = None
            self._device = device
        restarts = self.clock.restarts
        t = self.clock.add(sample.stick_us, sample.pc_time)
        if self.clock.restarts != restarts:
            self._last_seq = None
        self._count_seq(sample.seq)
        item = CorrectedImu(t=t, delay=max(0.0, sample.pc_time - t), sample=sample)
        self.buffer.add(item)
        self.count += 1
        self._last_pc = sample.pc_time if self._last_pc is None else max(self._last_pc, sample.pc_time)
        self._recent.append((sample.pc_time, item.delay))
        self._trim(self._last_pc)
        return item

    def _count_seq(self, seq: int) -> None:
        if self._last_seq is None:
            self._last_seq = seq
            return
        d = (seq - self._last_seq) % U32
        if d == 0 or d > HALF:
            self.out_of_order += 1
            if seq in self._missing:            # 抜けたと思った分が、遅れて届いた
                self._missing.remove(seq)
                self.lost -= 1
        else:
            self.lost += d - 1
            for k in range(1, min(d, 50)):
                self._missing.append((self._last_seq + k) % U32)
            self._last_seq = seq

    def _trim(self, now: float) -> None:
        while self._recent and self._recent[0][0] < now - 1.0:
            self._recent.popleft()

    def status(self, now: float) -> ImuSyncStatus:
        self._trim(now)
        receiving = self._last_pc is not None and now - self._last_pc <= self.alive_sec
        delays = [d for _, d in self._recent]
        return ImuSyncStatus(
            receiving=receiving, rate=float(len(self._recent)),
            delay_ms=statistics.median(delays) * 1000 if delays else None,
            settled=self.clock.settled(now), count=self.count, lost=self.lost,
            out_of_order=self.out_of_order, restarts=self.clock.restarts)


def camera_capture_time(t_mono: float, latency_sec: float = None) -> float:
    """カメラの映像の時刻(取得した直後の monotonic)→ 実際に撮った時刻(カメラの遅れを引く)。"""
    return t_mono - (config.CAMERA_LATENCY_SEC if latency_sec is None else latency_sec)
