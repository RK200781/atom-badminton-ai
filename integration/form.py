# -*- coding: utf-8 -*-
"""フォームの評価(段階5):関節の角度を出し、スイングごとにまとめ、本人の過去と比べる。

    angles = joint_angles(world_landmarks, hand="right")     # {"肘": 152.3, "肩": 95.1, "左膝": 160.2, "右膝": 171.0}
    summary = summarize_swing(peak_t, frames)                 # FormSummary(角度ごとに、ピークに一番近い値・最大・最小・フレーム数)
    compare(records)                                          # 打ち返した・空振りの中央値と件数。件数が少なければ比較しない

角度は MediaPipe の pose_world_landmarks(3 次元、メートル)から出す。**カメラ 1 台なので、奥行き方向は誤差が大きい(目安)。**
「正しいフォームは何度」という基準は作らない。けがや体の状態の判断もしない。比べるのは本人の、打ち返したときと空振りのとき。
通信・画面・時計には触らない。
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import config

# MediaPipe Pose のランドマーク番号(人から見た左右)
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

ELBOW, SHOULDER, LEFT_KNEE, RIGHT_KNEE = "肘", "肩", "左膝", "右膝"
ANGLES = (ELBOW, SHOULDER, LEFT_KNEE, RIGHT_KNEE)
# 比べるときの言い方(角度が大きい = 伸びている / 開いている)
WORDS = {ELBOW: ("伸びている", "曲がっている"), SHOULDER: ("上がっている", "下がっている"),
         LEFT_KNEE: ("伸びている", "曲がっている"), RIGHT_KNEE: ("伸びている", "曲がっている")}


def angle_at(a, b, c) -> Optional[float]:
    """b を頂点とする a-b-c の角度 [度]。長さ 0 なら None。"""
    v1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cos = sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _point(lm, i, min_visibility):
    p = lm[i]
    vis = getattr(p, "visibility", 1.0)
    if vis is None or vis < min_visibility:
        return None
    return (p.x, p.y, p.z)


def joint_triples(hand: str) -> Dict[str, tuple]:
    if hand == "left":
        shoulder, elbow, wrist, hip = L_SHOULDER, L_ELBOW, L_WRIST, L_HIP
    else:
        shoulder, elbow, wrist, hip = R_SHOULDER, R_ELBOW, R_WRIST, R_HIP
    return {ELBOW: (shoulder, elbow, wrist),        # 肩-肘-手首
            SHOULDER: (hip, shoulder, elbow),       # 腰-肩-肘(脇の開き)
            LEFT_KNEE: (L_HIP, L_KNEE, L_ANKLE),
            RIGHT_KNEE: (R_HIP, R_KNEE, R_ANKLE)}


def joint_angles(world_landmarks, hand: str = config.FORM_DOMINANT_ARM,
                 min_visibility: float = config.FORM_MIN_VISIBILITY) -> Dict[str, float]:
    """角度の辞書。見えにくい点(visibility が低い)を含む角度は入れない。"""
    if not world_landmarks or len(world_landmarks) < 33:
        return {}
    out = {}
    for name, (a, b, c) in joint_triples(hand).items():
        pts = [_point(world_landmarks, i, min_visibility) for i in (a, b, c)]
        if any(p is None for p in pts):
            continue
        v = angle_at(*pts)
        if v is not None:
            out[name] = v
    return out


@dataclass
class FormFrame:
    t: float                    # 撮った時刻(monotonic。カメラの遅れを引いた時刻)
    angles: Dict[str, float]


@dataclass
class AngleSummary:
    at_peak: float              # ピークに一番近い値
    max: float
    min: float
    frames: int


@dataclass
class FormSummary:
    peak_t: float
    angles: Dict[str, AngleSummary] = field(default_factory=dict)
    missing: Dict[str, str] = field(default_factory=dict)       # 測れない角度と理由

    def describe(self) -> str:
        parts = [f"{k} {a.at_peak:.0f}°" for k, a in self.angles.items()]
        parts += [f"{k} 測れない" for k in self.missing]
        return "、".join(parts) if parts else "測れない"


def summarize_swing(peak_t: float, frames: Iterable[FormFrame], pre_sec: float = config.FORM_PRE_SEC,
                    post_sec: float = config.FORM_POST_SEC, min_frames: int = config.FORM_MIN_FRAMES) -> FormSummary:
    """スイングのピークの前後の骨格から、角度ごとにまとめる。フレームが足りない角度は「測れない」。"""
    use = [f for f in frames if peak_t - pre_sec <= f.t <= peak_t + post_sec]
    out = FormSummary(peak_t)
    for name in ANGLES:
        vals = [(f.t, f.angles[name]) for f in use if name in f.angles]
        if len(vals) < min_frames:
            out.missing[name] = f"骨格が足りない({len(vals)}/{min_frames} フレーム)"
            continue
        nearest = min(vals, key=lambda tv: abs(tv[0] - peak_t))[1]
        vs = [v for _, v in vals]
        out.angles[name] = AngleSummary(nearest, max(vs), min(vs), len(vs))
    return out


# ---- 本人の過去との比較 ----

@dataclass
class FormRecord:
    shot_id: Optional[int]
    result: Optional[str]           # 段階3の結果(hit / swing_miss / …)。無ければ None
    at_peak: Dict[str, float]       # 角度ごとの、ピークに一番近い値


@dataclass
class AngleCompare:
    name: str
    hit_median: Optional[float]
    hit_n: int
    miss_median: Optional[float]
    miss_n: int
    ready: bool                     # 両方の件数が足りて、比較を出せる
    text: str


def compare(records: Sequence[FormRecord], min_count: int = config.FORM_COMPARE_MIN,
            min_diff: float = config.FORM_COMPARE_MIN_DIFF_DEG) -> List[AngleCompare]:
    """打ち返したとき(hit)と空振り(swing_miss)の、角度ごとの中央値と件数。件数が少ないうちは比較しない。"""
    out = []
    for name in ANGLES:
        hit = [r.at_peak[name] for r in records if r.result == "hit" and name in r.at_peak]
        miss = [r.at_peak[name] for r in records if r.result == "swing_miss" and name in r.at_peak]
        hm = statistics.median(hit) if hit else None
        mm = statistics.median(miss) if miss else None
        ready = len(hit) >= min_count and len(miss) >= min_count
        if not ready:
            text = f"{name}: まだ比べられません(打ち返した {len(hit)} 回・空振り {len(miss)} 回。それぞれ {min_count} 回から)"
        elif abs(hm - mm) < min_diff:
            text = f"{name}: 打ち返したときと空振りのときで、大きな差はありません(目安)"
        else:
            word = WORDS[name][0] if hm > mm else WORDS[name][1]
            text = f"{name}: 打ち返したときは、空振りのときより {abs(hm - mm):.0f}° {word}(目安)"
        out.append(AngleCompare(name, hm, len(hit), mm, len(miss), ready, text))
    return out


class FormTracker:
    """自動版から使う:スイングを受け取り、ピークの後少し待ってから、カメラの骨格の角度でまとめる。

    frames_between(t0, t1) はカメラのスレッドの角度の履歴(CameraWorker.form_frames)。
    """

    def __init__(self, frames_between, pre_sec: float = config.FORM_PRE_SEC, post_sec: float = config.FORM_POST_SEC,
                 settle_sec: float = config.FORM_SETTLE_SEC, min_frames: int = config.FORM_MIN_FRAMES):
        self._frames_between = frames_between
        self.pre_sec, self.post_sec, self.settle_sec, self.min_frames = pre_sec, post_sec, settle_sec, min_frames
        self._pending: List[float] = []              # まとめ待ちのスイングのピークの時刻
        self._shot_by_peak: Dict[float, int] = {}
        self._records: Dict[float, FormRecord] = {}  # スイングのピークの時刻 → 記録
        self.summaries: Dict[float, FormSummary] = {}
        self.last: Optional[FormSummary] = None
        self._user_since = float("-inf")             # これより前のスイングは、前の利用者のもの

    def reset_user(self, now: float) -> None:
        """利用者が変わった:比較の材料を消す。まとめ待ちの前の人のスイングは、記録には出すが比較に入れない。"""
        self._user_since = now
        self._records.clear()
        self.summaries.clear()
        self.last = None

    def add_swing(self, swing) -> None:
        self._pending.append(swing.peak_t)

    def add_match(self, match) -> None:
        """発射とスイングの結び付き(段階2)。どの発射のスイングかを覚える。"""
        if match.swing is not None:
            peak = match.swing.peak_t
            self._shot_by_peak[peak] = match.shot_id
            if peak in self._records:
                self._records[peak].shot_id = match.shot_id

    @property
    def records(self) -> List[FormRecord]:
        return list(self._records.values())

    def poll(self, now: float) -> List[FormSummary]:
        done = []
        keep = []
        for peak in self._pending:
            if now < peak + self.post_sec + self.settle_sec:
                keep.append(peak)
                continue
            s = summarize_swing(peak, self._frames_between(peak - self.pre_sec, peak + self.post_sec),
                                self.pre_sec, self.post_sec, self.min_frames)
            if peak <= self._user_since:
                done.append(s)
                continue
            self.summaries[peak] = s
            self.last = s
            if s.angles:
                self._records[peak] = FormRecord(self._shot_by_peak.get(peak), None,
                                                 {k: a.at_peak for k, a in s.angles.items()})
            done.append(s)
        self._pending = keep
        return done

    def shot_of(self, summary: FormSummary) -> Optional[int]:
        return self._shot_by_peak.get(summary.peak_t)

    def compare(self, result_of) -> List[AngleCompare]:
        """result_of(shot_id) → 段階3の結果(人の入力が優先)。"""
        recs = [FormRecord(r.shot_id, result_of(r.shot_id) if r.shot_id is not None else None, r.at_peak)
                for r in self.records]
        return compare(recs)
