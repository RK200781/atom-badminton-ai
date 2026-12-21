# -*- coding: utf-8 -*-
"""音量による発話の区切り(簡易版)。

一定以上の音量で始まり、SEG_END_SILENCE_SEC 静かになったら終わり。短すぎるものは捨て、長すぎるものは
SEG_MAX_SEC で区切る。通信やスレッドは扱わない(feed に音を入れると、区切れた発話を返す)。

しきい値は周りの音に合わせて上げる(SEG_ADAPTIVE):直近 SEG_NOISE_WINDOW_SEC の音量の小さい方から
SEG_NOISE_PERCENTILE % を「周りの音」とし、それに余裕を足す。固定の値(SEG_START_DBFS / SEG_CONTINUE_DBFS)は下限。

時間の長さはサンプル数で数える(受信が遅れても長さは変わらない)。遅れの計算に使う時刻だけは、
PC がその音を受け取った時刻(time.monotonic())を使う。
"""

import collections
from dataclasses import dataclass, field

import numpy as np

from . import settings


def dbfs(samples: np.ndarray) -> float:
    """16bit の音の大きさ(RMS)を dBFS で返す。無音は -120。"""
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms < 1e-6:
        return -120.0
    return max(-120.0, 20.0 * np.log10(rms / 32768.0))


@dataclass
class SegmenterConfig:
    sample_rate: int = settings.SAMPLE_RATE
    frame_sec: float = settings.SEG_FRAME_SEC
    start_dbfs: float = settings.SEG_START_DBFS
    continue_dbfs: float = settings.SEG_CONTINUE_DBFS
    end_silence_sec: float = settings.SEG_END_SILENCE_SEC
    min_speech_sec: float = settings.SEG_MIN_SPEECH_SEC
    max_sec: float = settings.SEG_MAX_SEC
    preroll_sec: float = settings.SEG_PREROLL_SEC
    tail_sec: float = settings.SEG_TAIL_SEC
    adaptive: bool = settings.SEG_ADAPTIVE
    noise_window_sec: float = settings.SEG_NOISE_WINDOW_SEC
    noise_percentile: float = settings.SEG_NOISE_PERCENTILE
    noise_min_sec: float = settings.SEG_NOISE_MIN_SEC
    start_margin_db: float = settings.SEG_START_MARGIN_DB
    continue_margin_db: float = settings.SEG_CONTINUE_MARGIN_DB
    start_max_dbfs: float = settings.SEG_START_MAX_DBFS
    continue_max_dbfs: float = settings.SEG_CONTINUE_MAX_DBFS


@dataclass
class Utterance:
    audio: np.ndarray               # int16、モノラル
    sample_rate: int
    speech_sec: float               # 音が始まってから最後に音があったところまで
    peak_dbfs: float                # 区切った中で一番大きかったフレームの音量
    speech_end_time: float          # 最後に音があった音を PC が受け取った時刻(monotonic)
    finalized_time: float           # 発話の終わりと判断した時刻(monotonic)
    forced: bool = False            # 最長の時間で区切った
    stick_ms: int = None            # 話し始めの音の StickS3 の時刻
    extra: dict = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        return len(self.audio) / self.sample_rate


class Segmenter:
    def __init__(self, config: SegmenterConfig = None):
        self.cfg = config or SegmenterConfig()
        c = self.cfg
        self._frame = max(1, int(round(c.frame_sec * c.sample_rate)))
        self._preroll_frames = int(round(c.preroll_sec / c.frame_sec))
        self._end_frames = max(1, int(round(c.end_silence_sec / c.frame_sec)))
        self._tail_frames = int(round(c.tail_sec / c.frame_sec))
        self._max_frames = max(1, int(round(c.max_sec / c.frame_sec)))
        self.discarded = 0          # 短すぎて捨てた数(reset では戻さない)
        # 周りの音(reset では戻さない:部屋の音は接続が切れても変わらない)
        self._levels = collections.deque(maxlen=max(1, int(round(c.noise_window_sec / c.frame_sec))))
        self._noise_min_frames = max(1, int(round(c.noise_min_sec / c.frame_sec)))
        self._since_noise_update = 0
        self.noise_floor_dbfs = None        # 周りの音(まだ分からなければ None)
        self.start_dbfs = c.start_dbfs      # 今使っているしきい値
        self.continue_dbfs = c.continue_dbfs
        self.reset()

    def reset(self) -> None:
        """途中の発話を捨てる(接続が切れたときなど)。"""
        self._rest = np.zeros(0, np.int16)
        self._rest_ms = None
        self._preroll = collections.deque(maxlen=self._preroll_frames)
        self._active = False
        self._frames = []           # 発話中のフレーム(先頭に preroll を含む)
        self._speech_start = 0      # _frames の中で、音が始まったフレームの位置
        self._last_loud = 0         # _frames の中で、最後に音があったフレームの位置
        self._silent_run = 0
        self._peak = -120.0
        self._last_loud_time = 0.0
        self._start_ms = None
        self.level_dbfs = -120.0    # 直前のフレームの音量(表示用)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def last_loud_time(self) -> float:
        """区切り中の発話で、最後に音があった音を受け取った時刻(monotonic。区切り中でなければ None)。"""
        return self._last_loud_time if self._active else None

    def feed(self, samples: np.ndarray, recv_time: float, stick_ms: int = None):
        """音を入れる。区切れた発話(Utterance)のリストを返す。"""
        samples = np.asarray(samples, dtype=np.int16)
        if self._rest.size:
            samples = np.concatenate([self._rest, samples])
        out = []
        n = samples.size // self._frame
        for i in range(n):
            frame = samples[i * self._frame:(i + 1) * self._frame]
            utt = self._feed_frame(frame, recv_time, stick_ms)
            if utt is not None:
                out.append(utt)
        self._rest = samples[n * self._frame:].copy()
        return out

    def flush(self, now: float):
        """終わりを待たずに、今までの発話を区切る(wav の最後など)。"""
        if not self._active:
            return []
        utt = self._finish(now, forced=False)
        return [utt] if utt is not None else []

    def _update_noise(self, level: float) -> None:
        c = self.cfg
        if level <= -119.0:         # 抜けたパケットを埋めた無音は、周りの音に数えない
            return
        self._levels.append(level)
        self._since_noise_update += 1
        if len(self._levels) < self._noise_min_frames or self._since_noise_update < 25:   # 0.5 秒ごとに出し直す
            return
        self._since_noise_update = 0
        floor = float(np.percentile(np.fromiter(self._levels, float), c.noise_percentile))
        self.noise_floor_dbfs = floor
        self.start_dbfs = max(c.start_dbfs, min(c.start_max_dbfs, floor + c.start_margin_db))
        self.continue_dbfs = min(self.start_dbfs, max(c.continue_dbfs, floor + c.continue_margin_db))
        if len(self._levels) == self._levels.maxlen and self.continue_dbfs < floor + c.continue_margin_db:
            # 周りの音が大きすぎて、始まりのしきい値の上限に届いている。そのままでは、静かになったと一度も判定されないので、
            # 「まだ話している」だけを周りの音より上げる。窓いっぱいに音がたまるまでは待つ(話し声を周りの音と取り違えないように)
            self.continue_dbfs = max(self.start_dbfs, min(c.continue_max_dbfs, floor + c.continue_margin_db))

    def _feed_frame(self, frame, recv_time, stick_ms):
        level = dbfs(frame)
        self.level_dbfs = level
        if self.cfg.adaptive:
            self._update_noise(level)
        if not self._active:
            if level >= self.start_dbfs:
                self._active = True
                self._frames = list(self._preroll) + [frame]
                self._speech_start = len(self._frames) - 1
                self._last_loud = self._speech_start
                self._silent_run = 0
                self._peak = level
                self._last_loud_time = recv_time
                self._start_ms = stick_ms
                self._preroll.clear()
            else:
                self._preroll.append(frame)
            return None

        self._frames.append(frame)
        self._peak = max(self._peak, level)
        if level >= self.continue_dbfs:
            self._last_loud = len(self._frames) - 1
            self._silent_run = 0
            self._last_loud_time = recv_time
        else:
            self._silent_run += 1
        if self._silent_run >= self._end_frames:
            return self._finish(recv_time, forced=False)
        if len(self._frames) - self._speech_start >= self._max_frames:
            return self._finish(recv_time, forced=True)
        return None

    def _finish(self, now, forced):
        end = len(self._frames) if forced else min(len(self._frames), self._last_loud + 1 + self._tail_frames)
        frames = self._frames[:end]
        speech_frames = self._last_loud - self._speech_start + 1
        speech_sec = speech_frames * self._frame / self.cfg.sample_rate
        peak, last_loud_time, start_ms = self._peak, self._last_loud_time, self._start_ms
        self._active = False
        self._frames = []
        self._silent_run = 0
        # 最長の時間で区切った後も話し続けていれば、次の発話としてすぐ始まる
        if speech_sec + 1e-9 < self.cfg.min_speech_sec:
            self.discarded += 1
            return None
        return Utterance(audio=np.concatenate(frames), sample_rate=self.cfg.sample_rate, speech_sec=speech_sec,
                         peak_dbfs=peak, speech_end_time=last_loud_time, finalized_time=now, forced=forced,
                         stick_ms=start_ms)
