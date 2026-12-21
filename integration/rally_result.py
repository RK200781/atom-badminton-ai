# -*- coding: utf-8 -*-
"""打ち返せたかの自動判定(段階3)。発射 1 回ごとに次のどれかを出す。

    hit         打ち返した
    swing_miss  振ったが当たらなかった
    no_swing    振らなかった(手で取った、見送った)
    unknown     判定できない

材料は、段階2のスイング(swing.SwingMatch)と、スイングのピークの前後のシャトルの動き(画像の中の枠の位置と大きさ)。
**シャトルの距離 Z は使わない**(実際の約 1/3 に出る問題が残っている)。

    ・IMU のデータが足りない                         → unknown
    ・範囲にスイングがない                           → no_swing
    ・スイングがあり、
        ピークの前にシャトルが遠ざかっていて(枠が小さくなる)、
        ピークの後に近づいてくる(枠が大きくなる)、かつ人から離れていく(人が映っていれば)  → hit
        ピークの後も遠ざかり続け、人から離れていかない                                     → swing_miss
        それ以外、点が足りない、外れた点を除くと足りない                                     → unknown

カメラで unknown になった球は、打球音で決められることがある(impact_sound.py。当たったかどうかまで)。

**根拠が足りないときは必ず unknown にする**(打てていないのに褒めると信用を失うため、hit は特に厳しく)。
シャトルが映らなかったことだけを理由に swing_miss にしない。

今ある「受け手が取った位置」の自動判定(catch_label.py)と学習は変えない。記録は別のファイル(rally.csv)。
通信・画面・時計には触らない(テストで合成データを入れて確かめる)。
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import config

HIT = "hit"
SWING_MISS = "swing_miss"
NO_SWING = "no_swing"
UNKNOWN = "unknown"
RESULTS = (HIT, SWING_MISS, NO_SWING, UNKNOWN)
RESULT_LABELS = {HIT: "打ち返した", SWING_MISS: "空振り", NO_SWING: "振らなかった", UNKNOWN: "判定できない"}


@dataclass
class ShuttlePoint:
    t: float            # 撮った時刻(camera_capture_time の後。IMU と同じ物差し)
    u: float            # 枠の中心 [px]
    v: float
    w: float            # 枠の幅・高さ [px]
    h: float
    confidence: float


@dataclass
class PersonPoint:
    t: float
    u: float            # 両肩の中点 [px]
    v: float


@dataclass
class RallyConfig:
    pre_sec: float = config.RALLY_PRE_SEC
    post_sec: float = config.RALLY_POST_SEC
    gap_sec: float = config.RALLY_GAP_SEC
    min_points: int = config.RALLY_MIN_POINTS
    min_confidence: float = config.RALLY_MIN_CONFIDENCE
    size_slope: float = config.RALLY_SIZE_SLOPE
    person_slope: float = config.RALLY_PERSON_SLOPE
    outlier_log_size: float = config.RALLY_OUTLIER_LOG_SIZE
    outlier_pos: float = config.RALLY_OUTLIER_POS


@dataclass
class RallyEvidence:
    """判定の根拠(記録に残す)。"""
    swing_peak_t: Optional[float] = None
    swing_dps: Optional[float] = None
    points_before: int = 0
    points_after: int = 0
    dropped_points: int = 0             # 外れた点として除いた数
    size_slope_before: Optional[float] = None   # d(ln 幅)/dt [1/秒]
    size_slope_after: Optional[float] = None
    person_slope_before: Optional[float] = None  # 人との距離 [画像の幅の割合/秒]
    person_slope_after: Optional[float] = None
    person_seen: bool = False

    def describe(self) -> str:
        def f(x, fmt="+.2f"):
            return "---" if x is None else format(x, fmt)
        return (f"点 前{self.points_before}・後{self.points_after}(除いた {self.dropped_points})、"
                f"大きさの変化 前{f(self.size_slope_before)}・後{f(self.size_slope_after)}、"
                f"人との距離の変化 前{f(self.person_slope_before)}・後{f(self.person_slope_after)}")


@dataclass
class RallyResult:
    shot_id: int
    fire_t: float
    result: str
    reason: str
    evidence: RallyEvidence = field(default_factory=RallyEvidence)
    provisional: bool = False       # 打球音の仮の基準で決めた(間違うことがある。アドバイスの数字には入れない)

    @property
    def label(self) -> str:
        return RESULT_LABELS[self.result]

    def describe(self) -> str:
        return f"#{self.shot_id}: {self.label}({self.reason})"


# ============================================================
# 直線の当てはめ(外れた点に強い)
# ============================================================

def theil_sen(ts: List[float], ys: List[float]) -> Tuple[float, float]:
    """(傾き, 切片)。2 点ずつの傾きの中央値(1〜2 点の外れに強い)。"""
    slopes = [(ys[j] - ys[i]) / (ts[j] - ts[i]) for i in range(len(ts)) for j in range(i + 1, len(ts))
              if ts[j] != ts[i]]
    if not slopes:
        return 0.0, statistics.median(ys)
    slope = statistics.median(slopes)
    return slope, statistics.median([y - slope * t for t, y in zip(ts, ys)])


def clean_track(points: List[ShuttlePoint], width: float, cfg: RallyConfig):
    """外れた点(誤検出)を除く。(残った点, 除いた数)。"""
    if len(points) < 3:
        return points, 0
    ts = [p.t for p in points]
    keep = [True] * len(points)
    for ys, limit in (([math.log(max(p.w, 1.0)) for p in points], cfg.outlier_log_size),
                      ([p.u / width for p in points], cfg.outlier_pos),
                      ([p.v / width for p in points], cfg.outlier_pos)):
        a, b = theil_sen(ts, ys)
        for k, (t, y) in enumerate(zip(ts, ys)):
            if abs(y - (a * t + b)) > limit:
                keep[k] = False
    kept = [p for p, k in zip(points, keep) if k]
    return kept, len(points) - len(kept)


def size_slope(points: List[ShuttlePoint]) -> Optional[float]:
    if len(points) < 2:
        return None
    return theil_sen([p.t for p in points], [math.log(max(p.w, 1.0)) for p in points])[0]


def person_distance_slope(points: List[ShuttlePoint], person: List[PersonPoint], width: float) -> Optional[float]:
    """シャトルと人(両肩の中点)の画像の中の距離の変化の速さ。人の点は、それぞれの時刻に一番近いもの。"""
    if len(points) < 2 or not person:
        return None
    ts, ds = [], []
    for p in points:
        q = min(person, key=lambda q: abs(q.t - p.t))
        if abs(q.t - p.t) > 0.5:
            continue
        ts.append(p.t)
        ds.append(math.hypot(p.u - q.u, p.v - q.v) / width)
    if len(ts) < 2:
        return None
    return theil_sen(ts, ds)[0]


# ============================================================
# 判定
# ============================================================

def judge(shot_id: int, fire_t: float, match, shuttle: List[ShuttlePoint], person: List[PersonPoint],
          width: float, next_fire_t: Optional[float] = None, cfg: RallyConfig = None) -> RallyResult:
    """match は swing.SwingMatch(None なら IMU の情報がない)。shuttle・person は時刻の順。"""
    cfg = cfg or RallyConfig()
    ev = RallyEvidence()
    if match is None:
        return RallyResult(shot_id, fire_t, UNKNOWN, "スイングの情報がない(IMU なし)", ev)
    if match.swing is None:
        if "IMU" in match.reason:
            return RallyResult(shot_id, fire_t, UNKNOWN, match.reason, ev)
        return RallyResult(shot_id, fire_t, NO_SWING, f"発射の後にスイングがない({match.reason})", ev)
    s = match.swing
    ev.swing_peak_t, ev.swing_dps = s.peak_t, s.peak_gyro_dps
    peak = s.peak_t
    after_end = peak + cfg.post_sec
    if next_fire_t is not None:
        after_end = min(after_end, next_fire_t)     # 次の発射のシャトルを混ぜない
    good = [p for p in shuttle if p.confidence >= cfg.min_confidence]
    before = [p for p in good if max(fire_t, peak - cfg.pre_sec) <= p.t <= peak - cfg.gap_sec]
    after = [p for p in good if peak + cfg.gap_sec <= p.t <= after_end]
    before, d1 = clean_track(before, width, cfg)
    after, d2 = clean_track(after, width, cfg)
    ev.points_before, ev.points_after, ev.dropped_points = len(before), len(after), d1 + d2
    ev.person_seen = bool(person)
    if len(before) < cfg.min_points or len(after) < cfg.min_points:
        return RallyResult(shot_id, fire_t, UNKNOWN,
                           f"スイングはあったが、シャトルの点が足りない(前 {len(before)}・後 {len(after)}、"
                           f"それぞれ {cfg.min_points} 必要)", ev)
    ev.size_slope_before, ev.size_slope_after = size_slope(before), size_slope(after)
    ev.person_slope_before = person_distance_slope(before, person, width)
    ev.person_slope_after = person_distance_slope(after, person, width)
    approaching = ev.size_slope_before <= -cfg.size_slope
    if not approaching:
        return RallyResult(shot_id, fire_t, UNKNOWN, "スイングの前に、シャトルが遠ざかっていく様子が見えない", ev)
    leaving_person = ev.person_slope_after is not None and ev.person_slope_after >= cfg.person_slope
    if ev.size_slope_after >= cfg.size_slope:
        if ev.person_slope_after is None or leaving_person:
            why = "スイングの後、シャトルが向きを変えて戻ってきた" + ("・人から離れていった" if leaving_person else "(人は映っていない)")
            return RallyResult(shot_id, fire_t, HIT, why, ev)
        return RallyResult(shot_id, fire_t, UNKNOWN, "シャトルは戻ってくるように見えるが、人から離れていかない", ev)
    if ev.size_slope_after <= -cfg.size_slope and not leaving_person:
        return RallyResult(shot_id, fire_t, SWING_MISS, "スイングの後も、シャトルが同じ向きに遠ざかり続けた", ev)
    return RallyResult(shot_id, fire_t, UNKNOWN, "スイングの後のシャトルの向きがはっきりしない", ev)


@dataclass
class _Waiting:
    match: object
    ready_t: float


class RallyJudge:
    """自動版のメインループから使う:SwingMatch を受け取り、シャトルの点がそろったら判定する。

    shuttle_track(t0, t1) / person_track(t0, t1) はカメラのスレッドが残した点(CameraWorker から)。
    カメラがなければ空のリストを返す関数を渡す(そのときスイングがあれば unknown)。
    人の入力(J/K/L)は自動の判定より優先する(final で引く)。
    """

    def __init__(self, shuttle_track: Callable, person_track: Callable, width: float, cfg: RallyConfig = None,
                 settle_sec: float = config.RALLY_SETTLE_SEC):
        self.shuttle_track = shuttle_track
        self.person_track = person_track
        self.width = width
        self.cfg = cfg or RallyConfig()
        self.settle_sec = settle_sec
        self._fires: List[Tuple[int, float]] = []
        self._waiting: List[_Waiting] = []
        self.auto = {}              # shot_id → RallyResult
        self.human = {}             # shot_id → 結果(人の入力)
        self.last: Optional[RallyResult] = None
        self.sound = None           # 打球音の判定(impact_sound.SoundJudge)。カメラで判定できない球を音で決める
        self.after_shot = 0         # この番号までの発射は、前の利用者のもの

    def reset_user(self, after_shot: int) -> None:
        """利用者が変わった:after_shot 番までの判定を数えない。判定待ちの前の人の球は、記録のために判定だけはする。"""
        self.after_shot = after_shot
        self.auto.clear()
        self.human.clear()
        self.last = None

    def on_event(self, kind, shot_id, text, t) -> None:
        if kind == "発射" and shot_id is not None:
            self._fires.append((shot_id, t))
            self._fires = self._fires[-50:]

    def add_match(self, match, now: float) -> None:
        peak = match.swing.peak_t if match.swing is not None else now
        self._waiting.append(_Waiting(match, peak + self.cfg.post_sec + self.settle_sec))

    def poll(self, now: float) -> List[RallyResult]:
        out, rest = [], []
        for w in self._waiting:
            if now < w.ready_t:
                rest.append(w)
                continue
            m = w.match
            nxt = next((t for sid, t in self._fires if t > m.fire_t), None)
            t0, t1 = m.fire_t, m.fire_t + config.SWING_MATCH_MAX_SEC + self.cfg.post_sec
            r = judge(m.shot_id, m.fire_t, m, self.shuttle_track(t0, t1), self.person_track(t0, t1), self.width,
                      next_fire_t=nxt, cfg=self.cfg)
            if self.sound is not None:
                r = self.sound.refine(r)
            if r.shot_id > self.after_shot:
                self.auto[r.shot_id] = r
                self.last = r
            out.append(r)
        self._waiting = rest
        return out

    def set_human(self, shot_id: int, result: str) -> None:
        if result not in RESULTS:
            raise ValueError(result)
        self.human[shot_id] = result
        if self.sound is not None:
            self.sound.set_label(shot_id, result)

    def final(self, shot_id: int) -> Optional[str]:
        """人の入力があればそれ、なければ自動の判定。"""
        if shot_id in self.human:
            return self.human[shot_id]
        r = self.auto.get(shot_id)
        return None if r is None else r.result

    def trusted(self, shot_id: int) -> Optional[str]:
        """final と同じ。ただし、打球音の仮の基準で決めた球は「判定できない」にする(アドバイスの材料用)。"""
        r = self.auto.get(shot_id)
        if shot_id not in self.human and r is not None and r.provisional:
            return UNKNOWN
        return self.final(shot_id)

    def shot_at(self, t: float) -> Optional[int]:
        """時刻 t の直前の発射(今の利用者のもの)。声で言った結果が、どの球のことか。"""
        ids = [sid for sid, fire_t in self._fires if fire_t <= t]
        return ids[-1] if ids and ids[-1] > self.after_shot else None

    def counts(self):
        ids = set(self.auto) | set(self.human)
        out = {k: 0 for k in RESULTS}
        for sid in ids:
            out[self.final(sid)] += 1
        return out

    def latest_shot(self) -> Optional[int]:
        if not self._fires or self._fires[-1][0] <= self.after_shot:
            return None
        return self._fires[-1][0]
