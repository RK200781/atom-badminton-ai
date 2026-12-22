# -*- coding: utf-8 -*-
"""IMU(ラケットの StickS3)でスイングを見つけ、発射と結び付ける(段階2)。

    det = SwingDetector()
    for item in 時刻の順の CorrectedImu: ev = det.feed_imu(item)   # 終わったスイングがあれば SwingEvent
    det.flush(now_t)                                              # IMU が止まったら、途中のスイングを終わらせる

    link = SwingLinker()
    link.on_fire(shot_id, fire_t)        # 発射(AutoController の on_event「発射」)
    link.add_swing(ev)
    for m in link.poll(now): ...         # 範囲が終わった発射ごとに SwingMatch

見つけ方(しきい値は config.py。**すべて仮の値**):
    角速度の大きさ(gyro_mag)が SWING_START_DPS 以上で始まり、SWING_END_DPS 未満が SWING_END_HOLD_SEC 続いたら終わり。
    ピークが SWING_MIN_PEAK_DPS 未満なら数えない(初心者モードでは BEGINNER_SWING_* の小さいスイングも数える)。SWING_MAX_SEC より長ければ区切る。
    終わった後 SWING_REFRACTORY_SEC は次を数えない。
    スイングは 0.1 秒ほどで、100Hz では約 10 点しかないので、ピークの時刻は前後 3 点の放物線で求める
    (頭打ちのときは、上限の近くの点の真ん中)。

**「ラケットの速さ」(km/h など)は出さない**(取り付け位置と回転の中心が分からないので正しく出せない)。
角速度 [deg/s] のまま扱う。スイングの種類(クリア・スマッシュ等)も分けない。

通信・画面・時計には触らない(テストで合成データを入れて確かめる)。
"""

import collections
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import config


@dataclass
class SwingConfig:
    start_dps: float = config.SWING_START_DPS
    end_dps: float = config.SWING_END_DPS
    end_hold_sec: float = config.SWING_END_HOLD_SEC
    min_peak_dps: float = config.SWING_MIN_PEAK_DPS
    beginner_start_dps: float = config.BEGINNER_SWING_START_DPS
    beginner_min_peak_dps: float = config.BEGINNER_SWING_MIN_PEAK_DPS
    beginner_min_accel_g: float = config.BEGINNER_SWING_MIN_ACCEL_G
    max_sec: float = config.SWING_MAX_SEC
    refractory_sec: float = config.SWING_REFRACTORY_SEC
    max_gap_sec: float = config.SWING_MAX_GAP_SEC
    rate_hz: float = 100.0
    gyro_limit_dps: float = config.IMU_GYRO_LIMIT_DPS
    accel_limit_g: float = config.IMU_ACCEL_LIMIT_G
    clip_ratio: float = config.IMU_CLIP_RATIO


@dataclass
class SwingEvent:
    start_t: float
    peak_t: float
    end_t: float
    peak_gyro_dps: float
    peak_accel_g: float
    clipped: bool               # どれかの軸が上限で頭打ちになった(実際の最大はもっと大きいかもしれない)
    missing_samples: int        # 途中で抜けた IMU の数
    samples: int
    forced_end: bool = False    # SWING_MAX_SEC で区切った、または IMU が途中で止まった

    @property
    def duration_sec(self) -> float:
        return self.end_t - self.start_t

    def describe(self) -> str:
        notes = []
        if self.clipped:
            notes.append("頭打ち")
        if self.missing_samples:
            notes.append(f"抜け {self.missing_samples}")
        if self.forced_end:
            notes.append("途中で区切った")
        return (f"角速度 最大 {self.peak_gyro_dps:.0f}deg/s、加速度 最大 {self.peak_accel_g:.1f}G、"
                f"長さ {self.duration_sec:.2f} 秒" + (f"({'、'.join(notes)})" if notes else ""))


def is_clipped(sample, cfg: SwingConfig) -> bool:
    g_lim, a_lim = cfg.gyro_limit_dps * cfg.clip_ratio, cfg.accel_limit_g * cfg.clip_ratio
    return (max(abs(sample.gx), abs(sample.gy), abs(sample.gz)) >= g_lim
            or max(abs(sample.ax), abs(sample.ay), abs(sample.az)) >= a_lim)


class SwingDetector:
    def __init__(self, cfg: SwingConfig = None):
        self.cfg = cfg or SwingConfig()
        self.count = 0
        self.beginner = False       # 初心者モード:小さいスイングも数える(呼ぶ側が合わせる)
        self._active = False
        self._refractory_until = None
        self._last_t = None
        self._reset_swing()

    def _reset_swing(self) -> None:
        self._points = []           # (t, gyro_mag)
        self._peak_accel = 0.0
        self._clipped = False
        self._missing = 0
        self._below_since = None

    # ---- 入れる ----

    def feed_imu(self, item) -> Optional[SwingEvent]:
        """imu_sync.CorrectedImu を 1 つ(時刻の順に)。"""
        s = item.sample
        return self.feed(item.t, s.gyro_mag, s.accel_mag, is_clipped(s, self.cfg))

    def feed(self, t: float, gyro_mag: float, accel_mag: float, clipped: bool = False) -> Optional[SwingEvent]:
        if self._last_t is not None and t <= self._last_t:
            return None                 # 時刻が戻った(呼ぶ側で順にそろえる)
        c = self.cfg
        done = None
        if self._active and t - self._last_t > c.max_gap_sec:
            done = self._finish(self._last_t, forced=True)      # IMU が途中で止まっていた
        if self._active:
            gap = round((t - self._last_t) * c.rate_hz) - 1
            if gap > 0:
                self._missing += gap
        self._last_t = t
        if not self._active:
            if self._refractory_until is not None and t < self._refractory_until:
                return done
            if gyro_mag < (c.beginner_start_dps if self.beginner else c.start_dps):
                return done
            self._active = True
            self._reset_swing()
        self._points.append((t, gyro_mag))
        self._peak_accel = max(self._peak_accel, accel_mag)
        self._clipped = self._clipped or clipped
        if gyro_mag < c.end_dps:
            if self._below_since is None:
                self._below_since = t
            if t - self._below_since >= c.end_hold_sec - 1e-9:
                return self._finish(self._below_since) or done
        else:
            self._below_since = None
        if t - self._points[0][0] >= c.max_sec:
            return self._finish(t, forced=True) or done
        return done

    def flush(self, now_t: float) -> Optional[SwingEvent]:
        """IMU が届かないまま max_gap_sec たったら、途中のスイングを終わらせる。"""
        if self._active and self._last_t is not None and now_t - self._last_t > self.cfg.max_gap_sec:
            return self._finish(self._last_t, forced=True)
        return None

    # ---- 内部 ----

    def _finish(self, end_t: float, forced: bool = False) -> Optional[SwingEvent]:
        self._active = False
        pts = [p for p in self._points if p[0] <= end_t] or self._points
        peak = max(g for _, g in pts)
        c = self.cfg
        small = self.beginner and peak >= c.beginner_min_peak_dps and self._peak_accel >= c.beginner_min_accel_g
        if peak < c.min_peak_dps and not small:
            return None
        self._refractory_until = end_t + self.cfg.refractory_sec
        self.count += 1
        return SwingEvent(start_t=pts[0][0], peak_t=peak_time(pts, self._clipped, self.cfg.clip_ratio),
                          end_t=end_t, peak_gyro_dps=peak, peak_accel_g=self._peak_accel, clipped=self._clipped,
                          missing_samples=self._missing, samples=len(pts), forced_end=forced)


def peak_time(points, clipped: bool = False, clip_ratio: float = 0.98) -> float:
    """[(t, 値)] のピークの時刻。前後 3 点の放物線で 1 点の間隔より細かく求める。頭打ちなら上限付近の点の真ん中。"""
    values = [v for _, v in points]
    i = max(range(len(values)), key=values.__getitem__)
    if clipped:
        top = [t for t, v in points if v >= values[i] * clip_ratio]
        return (top[0] + top[-1]) / 2
    if 0 < i < len(points) - 1:
        (t0, y0), (t1, y1), (t2, y2) = points[i - 1], points[i], points[i + 1]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            shift = 0.5 * (y0 - y2) / denom          # -0.5〜0.5(点の間隔を 1 として)
            step = (t2 - t0) / 2
            return t1 + max(-0.5, min(0.5, shift)) * step
    return points[i][0]


# ============================================================
# 発射との結び付け
# ============================================================

@dataclass
class SwingMatch:
    shot_id: int
    fire_t: float
    swing: Optional[SwingEvent]
    candidates: int
    reason: str

    @property
    def since_fire_sec(self) -> Optional[float]:
        return None if self.swing is None else self.swing.peak_t - self.fire_t

    def describe(self) -> str:
        if self.swing is None:
            return f"#{self.shot_id}: スイングなし({self.reason})"
        return (f"#{self.shot_id}: 発射から {self.since_fire_sec:.2f} 秒のスイング、{self.swing.describe()}"
                f"({self.reason})")


def match_swing(fire_t: float, swings: List[SwingEvent], window_end: float, min_sec: float = config.SWING_MATCH_MIN_SEC):
    """発射 fire_t に対するスイングを 1 つ選ぶ。(スイング or None, 候補の数, 理由)。

    候補:ピークが fire_t + min_sec 以上、window_end 以下。複数なら角速度が一番大きいもの
    (打ち返すスイングは、構え直しや振り戻しより強いはず)。
    """
    cands = [s for s in swings if fire_t + min_sec <= s.peak_t <= window_end]
    if not cands:
        return None, 0, "範囲にスイングがない"
    if len(cands) == 1:
        return cands[0], 1, "範囲のスイングは 1 回"
    best = max(cands, key=lambda s: s.peak_gyro_dps)
    return best, len(cands), f"範囲の候補 {len(cands)} 回のうち角速度が最大"


@dataclass
class _PendingFire:
    shot_id: int
    fire_t: float


class SwingLinker:
    """発射ごとに、範囲が終わったら(次の発射が来たら、その分だけ範囲を縮めて)スイングを決める。"""

    def __init__(self, min_sec: float = config.SWING_MATCH_MIN_SEC, max_sec: float = config.SWING_MATCH_MAX_SEC,
                 settle_sec: float = config.SWING_MATCH_SETTLE_SEC, min_imu_ratio: float = 0.5, rate_hz: float = 100.0):
        self.min_sec, self.max_sec, self.settle_sec = min_sec, max_sec, settle_sec
        self.min_imu_ratio = min_imu_ratio
        self.rate_hz = rate_hz
        self._pending: List[_PendingFire] = []
        self._swings = collections.deque(maxlen=200)
        self.last_match: Optional[SwingMatch] = None
        self.last_swing: Optional[SwingEvent] = None

    def on_event(self, kind: str, shot_id, text: str, t: float) -> None:
        """AutoController.on_event と同じ形。「発射」だけを使う。"""
        if kind == "発射" and shot_id is not None:
            self.on_fire(shot_id, t)

    def on_fire(self, shot_id: int, fire_t: float) -> None:
        self._pending.append(_PendingFire(shot_id, fire_t))

    def add_swing(self, ev: SwingEvent) -> None:
        self._swings.append(ev)
        self.last_swing = ev

    def poll(self, now: float, imu_count: Callable[[float, float], int] = None) -> List[SwingMatch]:
        """now(monotonic)の時点で範囲が終わった発射を決める。imu_count(t0, t1) で範囲の IMU の数を数えられれば、
        足りないときは「IMU のデータが足りない」とする(スイングがなかったのか分からないため)。"""
        out = []
        while self._pending:
            p = self._pending[0]
            end = p.fire_t + self.max_sec
            if len(self._pending) > 1:          # 次の発射の直後のスイングは、次の発射のもの
                end = min(end, self._pending[1].fire_t + self.min_sec)
            if now < end + self.settle_sec:
                break
            self._pending.pop(0)
            swing, n, reason = match_swing(p.fire_t, list(self._swings), end, self.min_sec)
            if swing is None and imu_count is not None:
                t0 = p.fire_t + self.min_sec
                expected = max(0.0, end - t0) * self.rate_hz
                got = imu_count(t0, end)
                if expected > 0 and got < expected * self.min_imu_ratio:
                    reason = f"IMU のデータが足りない({got}/{expected:.0f} 個)"
            m = SwingMatch(p.shot_id, p.fire_t, swing, n, reason)
            self.last_match = m
            out.append(m)
        return out


class SwingMonitor:
    """自動版のメインループから使う:IMU のバッファ(imu_sync.ImuBuffer)から時刻の順に検出に入れ、発射と結び付ける。

    届いてから SWING_FEED_LAG_SEC 待った分だけ入れる(順番違いで遅れて届いた IMU を、時刻の順にそろえてから)。
    """

    def __init__(self, buffer, detector: SwingDetector = None, linker: SwingLinker = None,
                 lag_sec: float = config.SWING_FEED_LAG_SEC):
        self.buffer = buffer
        self.detector = detector or SwingDetector()
        self.linker = linker or SwingLinker()
        self.lag_sec = lag_sec
        self._fed_t = None

    def on_event(self, kind, shot_id, text, t) -> None:
        self.linker.on_event(kind, shot_id, text, t)

    def update(self, now: float):
        """(新しく終わったスイング, 決まった発射とスイング) を返す。"""
        swings = []
        latest = self.buffer.latest()
        if latest is not None:
            upto = latest.t - self.lag_sec
            start = float("-inf") if self._fed_t is None else self._fed_t
            for item in self.buffer.between(start, upto):
                if self._fed_t is not None and item.t <= self._fed_t:
                    continue
                ev = self.detector.feed_imu(item)
                self._fed_t = item.t
                if ev is not None:
                    swings.append(ev)
        ev = self.detector.flush(now - self.lag_sec)
        if ev is not None:
            swings.append(ev)
        for ev in swings:
            self.linker.add_swing(ev)
        matches = self.linker.poll(now, lambda t0, t1: len(self.buffer.between(t0, t1)))
        return swings, matches

    @property
    def last_swing(self) -> Optional[SwingEvent]:
        return self.linker.last_swing

    @property
    def last_match(self) -> Optional[SwingMatch]:
        return self.linker.last_match
