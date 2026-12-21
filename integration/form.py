# -*- coding: utf-8 -*-
"""フォームの評価(段階5):関節の角度を出し、スイングごとにまとめ、本人の過去と比べる。

    angles = joint_angles(world_landmarks, hand="right")     # {"肘": 152.3, "肩": 95.1, "左膝": 160.2, "右膝": 171.0}
    summary = summarize_swing(peak_t, frames)                 # FormSummary(角度ごとに、ピークに一番近い値・最大・最小・フレーム数)
    overview(swings)                                          # アドバイスの材料:本人の中での変化と、振るたびの違い(判定は使わない)
    compare(records)                                          # 打ち返した・空振りの中央値と件数。件数が少なければ比較しない

角度は MediaPipe の pose_world_landmarks(3 次元、メートル)から出す。**カメラ 1 台なので、奥行き方向は誤差が大きい(目安)。**
「正しいフォームは何度」という基準は作らない。けがや体の状態の判断もしない。比べるのは本人の、打ち返したときと空振りのとき。
通信・画面・時計には触らない。
"""

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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


# ---- アドバイスの材料(打てたかどうかの判定は使わない) ----

# (大きくなった, 小さくなった, 振るたびに違う) それぞれの (様子, 次に試すこと)
_HINTS = {
    "肘": (("打つときの肘が、{base}より伸びている", "その振り方を続けて、打ちやすいか確かめる"),
           ("打つときの肘が、{base}より曲がっている", "シャトルを体の少し前でとらえて、肘を伸ばしていく"),
           ("打つときの肘の曲げ具合が、振るたびに違う", "毎回同じ構えに戻ってから振る")),
    "肩": (("打つときの腕が、{base}より上がっている", "その高さを続けて、打ちやすいか確かめる"),
           ("打つときの腕が、{base}より下がっている", "早めにラケットを上げて待つ"),
           ("打つときの腕の上がり方が、振るたびに違う", "ラケットを同じ高さに構えて待つ")),
    "膝": (("打つときの膝が、{base}より伸びている", "膝を軽く曲げて構える"),
           ("打つときの膝が、{base}より曲がっている", "その構えを続けて、動きやすいか確かめる"),
           ("打つときの膝の曲げ具合が、振るたびに違う", "打つ前に、膝を軽く曲げた同じ構えに戻る")),
}


@dataclass
class FormOverview:
    swings: int = 0                                     # 使ったスイングの数(発射に結び付いて、角度が測れたもの)
    facts: List[str] = field(default_factory=list)      # 角度ごとの中央値と幅
    findings: List[Tuple[str, str]] = field(default_factory=list)   # (気づき, 次に試すこと)。目立つ順

    @property
    def ready(self) -> bool:
        return bool(self.facts)     # 十分な回数を測れた角度が 1 つもなければ、フォームの話はしない


def last_bout(times: Sequence[float], gap: float = config.FORM_BOUT_GAP_SEC) -> int:
    """時刻(古い順)の、最後のまとまり(間が gap 秒より空かない)が始まる位置。"""
    start = 0
    for i in range(1, len(times)):
        if times[i] - times[i - 1] > gap:
            start = i
    return start


def _spread(vals: Sequence[float]) -> Tuple[float, float]:
    q = statistics.quantiles(vals, n=4)
    return q[0], q[2]


def overview(swings: Sequence[Tuple[float, Dict[str, float]]], max_findings: int = 3) -> FormOverview:
    """[(ピークの時刻, 角度ごとの値)] から、本人の中での変化と、振るたびの違いを出す。

    「正しい角度」とは比べない(カメラ 1 台で誤差が大きく、誰にでも同じ指摘になるため)。最後の練習を、その前の練習と比べる。
    どちらかの回数が足りなければ、全体の前半と後半を比べる。差は、振るたびの違いから見て偶然ではなさそうなものだけ。
    """
    n = config.FORM_ADVICE_MIN
    swings = sorted((s for s in swings if s[1]), key=lambda s: s[0])
    out = FormOverview(len(swings))
    if len(swings) < n:
        return out
    cut = last_bout([t for t, _ in swings])
    if cut >= n and len(swings) - cut >= n:
        before, now, base = swings[:cut], swings[cut:], "前の練習のとき"
    elif len(swings) >= 2 * n:
        half = len(swings) // 2
        before, now, base = swings[:half], swings[half:], "始めのころ"
    else:
        before, now, base = [], swings, ""
    found = {}          # 部位(左右の膝は 1 つ)と種類ごとに、一番目立つもの → (目立ち方, 気づき, 試すこと)
    for name in ANGLES:
        part = "膝" if name in (LEFT_KNEE, RIGHT_KNEE) else name
        new = [a[name] for _, a in now if name in a]
        old = [a[name] for _, a in before if name in a]
        if len(new) < n:
            continue
        lo, hi = _spread(new)
        med = statistics.median(new)
        out.facts.append(f"{name}={med:.0f}度({lo:.0f}〜{hi:.0f})")
        cands = [("違い", (hi - lo) / config.FORM_SPREAD_DEG[part], _HINTS[part][2])]
        if len(old) >= n:
            lo0, hi0 = _spread(old)
            diff = med - statistics.median(old)
            noise = 1.4 * math.sqrt((hi - lo) ** 2 / len(new) + (hi0 - lo0) ** 2 / len(old))
            if abs(diff) >= noise:
                cands.append(("変化", abs(diff) / config.FORM_CHANGE_DEG[part], _HINTS[part][0 if diff > 0 else 1]))
        for kind, score, (what, hint) in cands:
            if score >= 1.0 and score > found.get((part, kind), (0.0,))[0]:
                found[(part, kind)] = (score, what.format(base=base), hint)
    top = sorted(found.values(), key=lambda f: -f[0])[:max_findings]
    out.findings = [(what, hint) for _, what, hint in top]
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

    def overview(self) -> FormOverview:
        """アドバイスの材料。発射に結び付いたスイングだけを使う(素振り・構え直しを混ぜない)。打てたかは問わない。"""
        return overview([(t, r.at_peak) for t, r in self._records.items() if r.shot_id is not None])

    def compare(self, result_of) -> List[AngleCompare]:
        """result_of(shot_id) → 段階3の結果(人の入力が優先)。"""
        recs = [FormRecord(r.shot_id, result_of(r.shot_id) if r.shot_id is not None else None, r.at_peak)
                for r in self.records]
        return compare(recs)
