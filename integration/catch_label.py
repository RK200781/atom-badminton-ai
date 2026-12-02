# -*- coding: utf-8 -*-
"""
発射の結果を、受け手が取りに行った位置から自動で求める(自動版の学習用)。

学習中は、受け手が「飛んできたシャトルを必ず取りに行く(手で取る・打ち返す)」ことが前提。
手前に落ちそうなら前へ、奥なら後ろへ動くので、
    撃った時の立ち位置(狙った位置) → 取った位置
の差がそのまま「どれだけずれたか」になる。狙いも結果も同じカメラ・同じ計算で測るので、
カメラの傾きなどの誤差は打ち消し合う。

取った瞬間は分からないので、撃ってから一定時間の立ち位置を(揺れをならしてから)見て、
撃った時の立ち位置から一番離れた位置を「取った位置」とする。取った後に元の位置へ戻っても影響しない。
ほとんど動かなかったときは「その場で取れた(ちょうど)」とみなす。見送ったときは区別できないので、
人が Z/X/C キー(足りない/ちょうど/超えた)か文章で直す(人の入力が優先される)。
"""

import math
import statistics
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import config


@dataclass
class CatchResult:
    X_cm: Optional[float]      # 取った位置(カメラが基準。右 +X、奥 +Z)。判定できなければ None
    Z_cm: Optional[float]
    move_cm: Optional[float]   # 撃った時の立ち位置からの移動量
    samples: int               # 判定に使った立ち位置の数
    note: str                  # 判定できなかった理由など(表示・記録用)

    @property
    def usable(self) -> bool:
        return self.X_cm is not None and self.Z_cm is not None


def _rolling_median(values: Sequence[float], k: int) -> List[float]:
    half = k // 2
    return [statistics.median(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


def estimate_catch(baseline_xz: Tuple[float, float], samples: Sequence[Tuple[float, float, float]],
                   t_fire: float) -> CatchResult:
    """baseline_xz: 撃った時の立ち位置。samples: (時刻, X, Z) の列(時刻は t_fire と同じ時計)。"""
    t0 = t_fire + config.AUTO_LABEL_START_SEC
    t1 = t_fire + config.AUTO_LABEL_WINDOW_SEC
    pts = sorted((t, x, z) for t, x, z in samples if t0 <= t <= t1)
    if len(pts) < config.AUTO_LABEL_MIN_SAMPLES:
        return CatchResult(None, None, None, len(pts),
                           f"撃った後に人が見えていた時間が短い({len(pts)} 回)")
    k = max(1, config.AUTO_LABEL_SMOOTH_SAMPLES)
    xs = _rolling_median([p[1] for p in pts], k)
    zs = _rolling_median([p[2] for p in pts], k)
    bx, bz = baseline_xz
    moves = [math.hypot(x - bx, z - bz) for x, z in zip(xs, zs)]
    i = max(range(len(moves)), key=moves.__getitem__)
    if moves[i] > config.AUTO_LABEL_MAX_MOVE_CM:
        return CatchResult(None, None, moves[i], len(pts),
                           f"{moves[i] / 100:.1f}m も動いたことになるので、人の検出の間違いとみなしました")
    return CatchResult(xs[i], zs[i], moves[i], len(pts), "")
