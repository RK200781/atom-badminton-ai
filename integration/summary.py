# -*- coding: utf-8 -*-
"""練習の集計(段階6)。Gemini Live に知らせるのは、ここの数字だけ(映像・骨格の座標・名前は送らない)。

    s = summarize(shots, results, swing_dps, form_compare)
    s.advice_body()        → アドバイス用:結果が分からない球が多ければ打てたかを入れず、フォームの気づきを入れる
    s.notice_body()        → 「練習の集計 発射=20 打ち返し=12 …」
    rule_advice(s)         → Gemini が使えないときに画面に出す、決まった形の一言
"""

import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import ballistics
from form import FormOverview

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
    estimate: Tuple[int, int] = (0, 0)                                  # 打球音の仮の基準による (当たり, 空振り)
    form: Optional[FormOverview] = None                                 # フォームの気づき(None = フォームを測っていない)

    @property
    def judged(self) -> int:
        """打ち返せたかが分かった球(hit / swing_miss / no_swing)。unknown は入れない。"""
        return self.counts[HIT] + self.counts[SWING_MISS] + self.counts[NO_SWING]

    def success_rate(self, min_judged: int = 5) -> Optional[float]:
        return self.counts[HIT] / self.judged if self.judged >= min_judged else None

    def arc_rate(self, arc: str, min_judged: int = 5) -> Optional[float]:
        hit, judged = self.by_arc.get(arc, (0, 0))
        return hit / judged if judged >= min_judged else None

    @property
    def results_known(self) -> bool:
        """打てたかどうかを話してよいか:結果の分かった球が 5 球以上で、全体の半分以上。"""
        return self.judged >= 5 and self.judged * 2 >= self.shots

    def advice_body(self) -> str:
        """アドバイスの材料。分からない球の「空振り=0」を「空振りなし」と読まれないよう、少ないときは数字を出さない。"""
        c = self.counts
        parts = [f"練習の集計 発射={self.shots}"]
        if self.results_known:
            parts.append(f"結果の分かった球={self.judged}(その中で 打ち返し={c[HIT]} 空振り={c[SWING_MISS]} 振らず={c[NO_SWING]})")
        else:
            parts.append("打ち返せたかどうか=不明")
            if any(self.estimate):
                parts.append(f"音からの推定=当たり {self.estimate[0]} 空振り {self.estimate[1]}")
        if self.swing_dps_median is not None:
            parts.append(f"スイング角速度の中央値={self.swing_dps_median:.0f}deg/s")
        f = self.form
        if f is None:
            parts.append("フォーム=測っていない")
        elif not f.ready:
            parts.append(f"フォーム=まだ十分に測れていない({f.swings} 回分)")
        else:
            parts.append(f"フォーム(目安、{f.swings} 回分)打つ瞬間の角度の中央値と幅: " + "、".join(f.facts))
            parts += [f"気づき{i}「{what}」→ 試すこと「{hint}」" for i, (what, hint) in enumerate(f.findings, 1)]
            if not f.findings:
                parts.append("気づき=なし(大きな変化も、振るたびの大きな違いもない)")
        parts += [f"フォームの比較(目安)「{n}」" for n in self.form_notes]
        return " ".join(parts)

    def advice_request(self) -> str:
        """Gemini に渡す、材料とアドバイスのしかた。"""
        rules = ["この材料だけを根拠に、3 文以内でアドバイスしてください。"]
        f = self.form
        if f is not None and f.ready and f.findings:
            rules.append("フォームの気づきを 1 つ選び(前に話したものと違うものがあれば、そちらを)、"
                         "様子を 1 文、次に試すことを 1 文で、具体的に伝えてください。")
        elif f is not None and f.ready:
            rules.append("フォームが安定していることを伝えてください。")
        else:
            rules.append("フォームはまだ話せる材料がないと、正直に伝えてください。")
        if not self.results_known:
            rules.append("打ち返せたか・空振りしたかははっきりしないので、自分からは話題にしないでください。"
                         + ("回数を聞かれたときだけ、音からの推定を「たぶん」と付けて答えてください。" if any(self.estimate) else ""))
        rules.append("角度は目安なので、度数は言わず、正しい・間違いとも決めつけないでください。"
                     "「シャトルをよく見て」のような、材料とつながらない一般論は言わないでください。")
        return f"{self.advice_body()}。" + "".join(rules)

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
              form_notes: Iterable[str] = (), form: Optional[FormOverview] = None) -> PracticeSummary:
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
    s.form = form
    return s


def rule_advice(s: PracticeSummary) -> str:
    """Gemini が使えないときに画面に出す一言(集計の数字だけから)。"""
    if s.shots == 0:
        return "まだ発射していません。"
    if s.form is not None and s.form.findings:
        what, hint = s.form.findings[0]
        return f"フォーム(目安): {what}ようです。次に試すこと: {hint}。"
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
