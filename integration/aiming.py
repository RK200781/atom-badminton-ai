# -*- coding: utf-8 -*-
"""
人の立ち位置から、発射機の yaw・pitch を決める(自動版)。学習もここで行う。

座標(カメラが基準。vision.py と同じ):右 +X、奥 +Z [cm]、床の上の位置。
発射口はカメラの真後ろ LAUNCHER_MUZZLE_BEHIND_CAMERA_CM、左右のずれ無し、正面は同じ向き。

    yaw   = atan2(X, Z + 後ろのずれ) + 学習した yaw のずれ          (yaw はプラスが右)
    pitch = −(飛距離が「発射口から人まで」になる上向きの角度)        (pitch はマイナスが上。高い弾道のとき)
    ドライブ(低い弾道)のときは pitch = DRIVE_PITCH_DEG に固定(受け手がその場で取る球。距離で変えない)

学習(shots/ のすべての shots_*.csv から、起動時と結果が付くたびに計算し直す):
  - 発射の速さ:強さごとに、結果に一番合う速さを探す(ballistics.fit_speed_mixed)。結果は発射ごとに
    文章の入力 > キー入力(Z/X/C)> 自動判定(受け手が取った位置)の順に1つだけ使う(Shot.label_source)。
    記録が無い強さは、初期値に「記録がある強さで、初期値から何倍になったか」の中央値を掛ける。
  - yaw のずれ:「発射機が向いていた方向」と「実際に落ちた方向」の差の平均(新しい LEARN_RECENT 件)。
"""

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import ballistics
import config
from shots import Shot

log = logging.getLogger("launcher.aiming")

LEARN_RECENT = config.LEARN_RECENT_SHOTS   # 学習に使う、新しい方からの件数(config で変える)


def person_from_muzzle(X_cm: float, Z_cm: float):
    """人の立ち位置 → (発射口から見た方向 yaw [deg], 発射口からの水平距離 [cm])。"""
    forward = Z_cm + config.LAUNCHER_MUZZLE_BEHIND_CAMERA_CM
    return math.degrees(math.atan2(X_cm, forward)), math.hypot(X_cm, forward)


def fit_speed_for(shots: List[Shot], speed: int) -> Optional[Tuple[float, int]]:
    """強さ speed の発射の速さを、結果のある新しい LEARN_RECENT 件から求める → (速さ [m/s], 使った件数)。

    使える結果が無ければ None。AimModel.learn と、学習の効果の確認(learning_report.py)で使う。
    初心者モードの発射(出力が強さ 1〜3 の値でない)は使わない(Shot.learn_speed)。
    """
    if speed not in config.INITIAL_LAUNCH_SPEED_MS:
        return None
    labeled = [s for s in shots if s.learn_speed() == speed and s.label_source() is not None][-LEARN_RECENT:]
    numeric, ordinal = [], []
    for s in labeled:
        source = s.label_source()
        if source == "manual":
            if s.actual_distance_cm() > 0:
                numeric.append((s.elevation_deg, s.actual_distance_cm(), config.MANUAL_LABEL_HEIGHT_CM))
        elif source == "key":
            ordinal.append((s.elevation_deg, s.person_distance_cm, s.quick_label))
        else:
            numeric.append((s.elevation_deg, s.auto_catch_from_muzzle()[1], config.CATCH_HEIGHT_CM))
    if not numeric and not ordinal:
        return None
    v = ballistics.fit_speed_mixed(numeric, ordinal, config.INITIAL_LAUNCH_SPEED_MS[speed])
    lo, hi = config.LAUNCH_SPEED_FIT_RANGE_MS
    if v <= lo + 0.05 or v >= hi - 0.05:
        log.warning("強さ %d の発射の速さが、探す範囲の端(%.1f m/s)になりました。入力した結果を確かめてください。",
                    speed, v)
    return v, len(numeric) + len(ordinal)


def fill_unlearned_speeds(fitted: Dict[int, Tuple[float, int]]) -> Tuple[Dict[int, float], Dict[int, int]]:
    """強さごとの学習結果 {強さ: (速さ, 件数)} → (すべての強さの速さ, 件数)。

    記録が無い強さは、初期値に「記録がある強さで、初期値から何倍になったか」の中央値を掛ける。
    """
    speeds = dict(config.INITIAL_LAUNCH_SPEED_MS)
    counts = {s: 0 for s in speeds}
    for speed, (v, n) in fitted.items():
        speeds[speed], counts[speed] = v, n
    ratios = [v / config.INITIAL_LAUNCH_SPEED_MS[s] for s, (v, _) in fitted.items()]
    if ratios:
        r = statistics.median(ratios)
        for speed in speeds:
            if counts[speed] == 0:
                speeds[speed] = config.INITIAL_LAUNCH_SPEED_MS[speed] * r
    return speeds, counts


def learn_yaw_bias(shots: List[Shot]) -> Tuple[float, int]:
    """yaw のずれ(「発射機が向いていた方向」−「実際に落ちた方向」の、新しい LEARN_RECENT 件の平均)と件数。"""
    biases = []
    for s in shots:
        direction = s.actual_direction_deg()
        if direction is not None:
            biases.append(s.yaw_deg - direction)
    biases = biases[-LEARN_RECENT:]
    return (statistics.fmean(biases) if biases else 0.0), len(biases)


@dataclass
class AimSolution:
    yaw_deg: float
    pitch_deg: Optional[float]     # 強さ 0 のときは None(pitch は決められない)
    person_yaw_deg: float
    person_distance_cm: float
    target_distance_cm: float      # 狙う飛距離(人の立ち位置+AIM_LANDING_OFFSET_CM)
    predicted_distance_cm: Optional[float]
    launch_speed_ms: Optional[float]
    warnings: List[str] = field(default_factory=list)


@dataclass
class ModelState:
    speeds_ms: Dict[int, float]     # 強さ → 発射の速さ
    speed_counts: Dict[int, int]    # 強さ → 学習に使った件数
    yaw_bias_deg: float
    yaw_count: int


class AimModel:
    def __init__(self):
        self.state = ModelState(dict(config.INITIAL_LAUNCH_SPEED_MS), {s: 0 for s in config.INITIAL_LAUNCH_SPEED_MS},
                                0.0, 0)

    # ---- 学習 ------------------------------------------------------------------

    def learn(self, shots: List[Shot]) -> ModelState:
        fitted = {}
        for speed in config.INITIAL_LAUNCH_SPEED_MS:
            result = fit_speed_for(shots, speed)
            if result is not None:
                fitted[speed] = result
        speeds, counts = fill_unlearned_speeds(fitted)
        yaw_bias, yaw_count = learn_yaw_bias(shots)
        self.state = ModelState(speeds, counts, yaw_bias, yaw_count)
        return self.state

    def describe(self) -> str:
        st = self.state
        parts = [f"強さ{s}: {v:.1f}m/s({st.speed_counts[s]}件)" for s, v in sorted(st.speeds_ms.items())]
        parts.append(f"yaw のずれ {st.yaw_bias_deg:+.1f}°({st.yaw_count}件)")
        return "  ".join(parts)

    # ---- 狙い ------------------------------------------------------------------

    def solve(self, X_cm: float, Z_cm: float, speed: int, arc: str = ballistics.ARC_LOW,
              beginner: bool = False) -> AimSolution:
        """arc: 弾道("low" 低い / "high" 高い)。

        beginner=True(初心者モード):ドライブで、pitch は BEGINNER_PITCH_DEG に固定。出力は強さ 1〜3 の値ではなく
        発射の速さが未測定なので、速さと予想飛距離は出さない(None)。強さ 0(止まっている)なら pitch も決めない。
        """
        person_yaw, person_dist = person_from_muzzle(X_cm, Z_cm)
        warnings = []
        yaw = person_yaw + self.state.yaw_bias_deg
        if not (config.YAW_MIN_DEG <= yaw <= config.YAW_MAX_DEG):
            warnings.append(f"yaw {yaw:+.0f}° は可動範囲外(端に合わせます)")
            yaw = min(max(yaw, config.YAW_MIN_DEG), config.YAW_MAX_DEG)
        target = person_dist + config.AIM_LANDING_OFFSET_CM
        v0 = self.state.speeds_ms.get(speed)
        if v0 is None:
            return AimSolution(yaw, None, person_yaw, person_dist, target, None, None,
                               warnings + ["強さが 0 なので pitch は決められません(yaw だけ合わせます)"])
        if beginner:
            return AimSolution(yaw, config.BEGINNER_PITCH_DEG, person_yaw, person_dist, target, None, None, warnings)
        if arc == ballistics.ARC_LOW:
            return self._solve_drive(yaw, person_yaw, person_dist, target, speed, v0, warnings)
        elevation, result = ballistics.elevation_for_distance(target, v0, arc)
        if result == ballistics.SOLVE_TOO_FAR:
            warnings.append(f"強さ {speed} では届きません(最大 約{ballistics.max_range_cm(v0) / 100:.1f}m)。強くしてください")
        elif result == ballistics.SOLVE_TOO_NEAR:
            warnings.append(f"強さ {speed} では近すぎます。弱くしてください")
        pitch = -elevation
        pitch = min(max(pitch, config.PITCH_MIN_DEG), config.PITCH_MAX_DEG)
        predicted = ballistics.table_range_cm(-pitch, v0)
        return AimSolution(yaw, pitch, person_yaw, person_dist, target, predicted, v0, warnings)

    def choose_speed(self, X_cm: float, Z_cm: float, arc: str = ballistics.ARC_LOW,
                     current: Optional[int] = None):
        """人の立ち位置に向けて撃つ強さ(1〜3)を、学習した発射の速さから選ぶ → (強さ, 説明)。

        ドライブ(arc="low")は DRIVE_SPEED に固定。以下は高い弾道のとき。

        強さごとの速さは、これまでの発射の結果から学習した値(self.state)を使う。選ぶ順:
          1. 届く距離の AUTO_SPEED_MAX_REACH 以内で、学習した件数が AUTO_SPEED_MIN_SHOTS 以上 → 一番弱いもの
             (届く限界の近くは、速さの見積もりが少し違うだけで届かなくなり、立ち位置の揺れで pitch も
             大きく動くので避ける。学習した件数が多い強さは、速さの見積もりが確かなので優先する)
          2. 届く距離の AUTO_SPEED_MAX_REACH 以内 → 一番弱いもの
          3. 届くが限界に近い → 一番強いもの(一番余裕がある)
          4. どれでも届かなければ一番強いもの、どれでも近すぎれば一番弱いもの
        current(今の強さ)が、選んだのと同じ順位に入っていれば、ローラーの回転を変えないように今の強さのままにする。
        """
        if arc == ballistics.ARC_LOW:
            return config.DRIVE_SPEED, f"ドライブの強さ(角度 {config.DRIVE_PITCH_DEG:+.1f}° と一緒に固定)"
        speeds = sorted(s for s in self.state.speeds_ms if s in (1, 2, 3))
        if not speeds:
            return current, "強さの値がありません"
        margin, reach, too_far = [], [], []
        for speed in speeds:
            sol = self.solve(X_cm, Z_cm, speed, arc)
            if sol.pitch_deg is None:
                continue
            if any("届きません" in w for w in sol.warnings):
                too_far.append(speed)
                continue
            if any("近すぎ" in w for w in sol.warnings):
                continue
            # pitch が可動範囲の端で丸められて、狙った距離に届かないときも使わない
            if sol.predicted_distance_cm is not None and not math.isnan(sol.predicted_distance_cm) \
                    and abs(sol.predicted_distance_cm - sol.target_distance_cm) > config.AUTO_SPEED_TOLERANCE_CM:
                continue
            max_range = ballistics.max_range_cm(sol.launch_speed_ms)
            if not math.isnan(max_range) and sol.target_distance_cm <= config.AUTO_SPEED_MAX_REACH * max_range:
                margin.append(speed)
            else:
                reach.append(speed)
        learned = [s for s in margin if self.state.speed_counts.get(s, 0) >= config.AUTO_SPEED_MIN_SHOTS]
        dist = person_from_muzzle(X_cm, Z_cm)[1] / 100
        tiers = [   # (候補, 選ぶ強さ, 条件, 今の強さが候補なら そのままにするか)
            (learned, learned[:1], "余裕を持って届く・学習済み", True),
            (margin, margin[:1], "余裕を持って届く", True),
            (reach, reach[-1:], "届くが限界に近い", False),
        ]
        for group, pick, label, keep in tiers:
            if not group:
                continue
            if keep and current in group:
                return current, f"発射口から {dist:.1f}m。今の強さ {current} も「{label}」なのでそのまま"
            speed = pick[0]
            which = "一番強い" if group is reach else "一番弱い"
            return speed, (f"発射口から {dist:.1f}m に「{label}」強さのうち{which}もの"
                           f"(学習した速さ {self.state.speeds_ms[speed]:.1f}m/s、{self.state.speed_counts.get(speed, 0)}件)")
        if len(too_far) == len(speeds):
            return speeds[-1], "どの強さでも届かないので、一番強い強さ"
        return speeds[0], "ちょうど合う強さがないので、一番弱い強さ"

    @staticmethod
    def _solve_drive(yaw, person_yaw, person_dist, target, speed, v0, warnings) -> AimSolution:
        """ドライブ:pitch は DRIVE_PITCH_DEG に固定(距離で変えない)。距離では撃つ・撃たないも決めない。"""
        return AimSolution(yaw, config.DRIVE_PITCH_DEG, person_yaw, person_dist, target, None, v0, warnings)

    def predicted_distance(self, pitch_deg: float, speed: int) -> Optional[float]:
        v0 = self.state.speeds_ms.get(speed)
        if v0 is None:
            return None
        d = ballistics.table_range_cm(-pitch_deg, v0)
        if math.isnan(d):
            d = ballistics.range_cm(-pitch_deg, v0)
        return None if math.isnan(d) else d
