# -*- coding: utf-8 -*-
"""練習の集計(段階6)。Gemini Live に知らせるのは、ここの数字だけ(映像・骨格の座標・名前は送らない)。

    s = summarize(shots, results, swing_dps, form_compare)
    s.notice_body()        → 「練習の集計 発射=20 打ち返し=12 …」
    rule_advice(s)         → Gemini が使えないときに画面に出す、決まった形の一言
"""

import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import ballistics

HIT, SWING_MISS, NO_SWING, UNKNOWN = "hit", "swing_miss", "no_swing", "unknown"
ARC_KEYS = {ballistics.ARC_LOW: "drive", ballistics.ARC_HIGH: "lob"}
ARC_WORDS = {"drive": "ドライブ", "lob": "ロブ"}


@dataclass
class PracticeSummary:
    shots: int = 0
    counts: Dict[str, int] = field(default_factory=lambda: {HIT: 0, SWING_MISS: 0, NO_SWING: 0, UNKNOWN: 0})
    by_arc: Dict[str, Tuple[int, int]] = field(default_factory=dict)    # 弾道 → (打ち返し, 判定できた球)
    swing_dps_median: Optional[float] = None
    best_streak: int = 0
    form_notes: List[str] = field(default_factory=list)                 # 比較が出せた角度の文(目安)

    @property
    def judged(self) -> int:
        """打ち返せたかが分かった球(hit / swing_miss / no_swing)。unknown は入れない。"""
        return self.counts[HIT] + self.counts[SWING_MISS] + self.counts[NO_SWING]

    def success_rate(self, min_judged: int = 5) -> Optional[float]:
        return self.counts[HIT] / self.judged if self.judged >= min_judged else None

    def arc_rate(self, arc: str, min_judged: int = 5) -> Optional[float]:
        hit, judged = self.by_arc.get(arc, (0, 0))
        return hit / judged if judged >= min_judged else None

    def notice_body(self) -> str:
        c = self.counts
        parts = [f"練習の集計 発射={self.shots}", f"打ち返し={c[HIT]}", f"空振り={c[SWING_MISS]}",
                 f"振らず={c[NO_SWING]}", f"判定できず={c[UNKNOWN]}"]
        for arc in ("drive", "lob"):
            hit, judged = self.by_arc.get(arc, (0, 0))
            if judged:
                parts.append(f"{ARC_WORDS[arc]}成功率={hit * 100 // judged}%({judged}球)")
        if self.swing_dps_median is not None:
            parts.append(f"スイング角速度の中央値={self.swing_dps_median:.0f}deg/s")
        parts.append(f"最大連続={self.best_streak}")
        for n in self.form_notes:
            parts.append(f"フォーム(目安)「{n}」")
        return " ".join(parts)


def summarize(shots: Sequence[Tuple[int, str]], results: Dict[int, str], swing_dps: Iterable[float] = (),
              form_notes: Iterable[str] = ()) -> PracticeSummary:
    """shots = [(発射番号, 弾道 ARC_LOW/ARC_HIGH)](撃った順)、results = 発射番号 → 段階3の結果(人の入力が優先)。"""
    s = PracticeSummary(shots=len(shots))
    streak = 0
    by_arc: Dict[str, List[int]] = {}
    for sid, arc in shots:
        r = results.get(sid, UNKNOWN)
        if r not in s.counts:
            r = UNKNOWN
        s.counts[r] += 1
        if r == HIT:
            streak += 1
            s.best_streak = max(s.best_streak, streak)
        elif r in (SWING_MISS, NO_SWING):
            streak = 0
        key = ARC_KEYS.get(arc)
        if key is not None and r != UNKNOWN:
            h, j = by_arc.setdefault(key, [0, 0])
            by_arc[key] = [h + (r == HIT), j + 1]
    s.by_arc = {k: (v[0], v[1]) for k, v in by_arc.items()}
    dps = [float(x) for x in swing_dps]
    s.swing_dps_median = statistics.median(dps) if dps else None
    s.form_notes = list(form_notes)
    return s


def rule_advice(s: PracticeSummary) -> str:
    """Gemini が使えないときに画面に出す一言(集計の数字だけから)。"""
    if s.shots == 0:
        return "まだ発射していません。"
    rate = s.success_rate()
    if rate is None:
        return f"{s.shots} 球打ちました。判定できた球が少ないので、J/K/L で結果を入れると集計が詳しくなります。"
    text = f"{s.shots} 球のうち {s.counts[HIT]} 球打ち返しました(成功率 {rate * 100:.0f}%)。"
    rates = {a: s.arc_rate(a) for a in ("drive", "lob")}
    known = {a: r for a, r in rates.items() if r is not None}
    if len(known) == 2 and abs(known["drive"] - known["lob"]) >= 0.2:
        weak = min(known, key=known.get)
        text += f"次は{ARC_WORDS[weak]}を多めにしてみましょう。"
    elif s.best_streak >= 3:
        text += f"最大 {s.best_streak} 回続けて打ち返せました。"
    return text
