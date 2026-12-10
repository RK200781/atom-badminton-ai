# -*- coding: utf-8 -*-
"""
シャトルの飛び方の計算(自動版で使う)。

シャトルは空気抵抗が大きいので、速さの2乗に比例する抵抗を入れて計算する:
    加速度 = 重力 − (g / 終端速度²) × |速度| × 速度
発射口(床からの高さ h0)から、上向き θ [deg]、速さ v0 [m/s] で撃ったとき、
狙う高さ(AIM_TARGET_HEIGHT_CM)を下りながら通過するまでの水平距離を「飛距離」とする。

計算は、いくつもの角度をまとめて numpy で進める(1回 数ms)。
"""

import functools
import math
from typing import Optional, Sequence, Tuple

import numpy as np

import config

DT_SEC = 0.002
MAX_TIME_SEC = 15.0
ANGLE_STEP_DEG = 0.25


def muzzle_height_cm() -> float:
    return config.CAMERA_MOUNT_HEIGHT_CM + config.LAUNCHER_MUZZLE_ABOVE_CAMERA_CM


def ranges_cm(elevations_deg: Sequence[float], speeds_ms, h0_cm: Optional[float] = None,
              target_height_cm: Optional[float] = None,
              terminal_velocity_ms: Optional[float] = None) -> np.ndarray:
    """角度(と速さ)の組ごとの飛距離 [cm]。speeds_ms は1つの値か、角度と同じ数の配列。

    狙う高さに届かない(発射口より高い高さを狙って届かない)組は nan。
    """
    h0 = (muzzle_height_cm() if h0_cm is None else h0_cm) / 100.0
    target = (config.AIM_TARGET_HEIGHT_CM if target_height_cm is None else target_height_cm) / 100.0
    vt = config.SHUTTLE_TERMINAL_VELOCITY_MS if terminal_velocity_ms is None else terminal_velocity_ms
    g = config.GRAVITY_MS2
    k = g / (vt * vt)

    th = np.radians(np.asarray(elevations_deg, dtype=float))
    v0 = np.broadcast_to(np.asarray(speeds_ms, dtype=float), th.shape)
    x = np.zeros_like(th)
    y = np.full_like(th, h0)
    vx = v0 * np.cos(th)
    vy = v0 * np.sin(th)
    result = np.full(th.shape, np.nan)
    active = np.ones(th.shape, dtype=bool)
    for _ in range(int(MAX_TIME_SEC / DT_SEC)):
        # 中点法(2次のルンゲ・クッタ)で1ステップ進める
        sp = np.hypot(vx, vy)
        ax, ay = -k * sp * vx, -g - k * sp * vy
        mvx, mvy = vx + ax * DT_SEC / 2, vy + ay * DT_SEC / 2
        msp = np.hypot(mvx, mvy)
        nx = x + mvx * DT_SEC
        ny = y + mvy * DT_SEC
        nvx = vx + (-k * msp * mvx) * DT_SEC
        nvy = vy + (-g - k * msp * mvy) * DT_SEC
        # 下りながら狙う高さを通過したら、その間を直線で補間して記録する
        crossed = active & (y >= target) & (ny < target)
        if crossed.any():
            frac = (y[crossed] - target) / (y[crossed] - ny[crossed])
            result[crossed] = (x[crossed] + frac * (nx[crossed] - x[crossed])) * 100.0
            active &= ~crossed
        x, y, vx, vy = nx, ny, nvx, nvy
        # 狙う高さより下で下り始めたら、もう届かない(狙う高さが発射口より高いとき)
        active &= ~((vy < 0) & (y < target))
        if not active.any():
            break
    return result


def range_cm(elevation_deg: float, speed_ms: float) -> float:
    return float(ranges_cm([elevation_deg], speed_ms)[0])


@functools.lru_cache(maxsize=64)
def _table(speed_ms: float, h0_cm: float, target_height_cm: float, vt: float,
           min_deg: float, max_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.arange(min_deg, max_deg + 1e-9, ANGLE_STEP_DEG)
    lo, hi = config.LAUNCH_SPEED_FIT_RANGE_MS
    if FIT_MIN_ELEVATION_DEG <= min_deg and max_deg <= FIT_MAX_ELEVATION_DEG and lo <= speed_ms <= hi:
        # 学習の表から補間する(学習で速さが変わるたびにシミュレーションすると、その間モーターの制御が止まる)
        return angles, fast_ranges_cm(angles, speed_ms, target_height_cm, h0_cm, vt)
    return angles, ranges_cm(angles, speed_ms, h0_cm, target_height_cm, vt)


def range_table(speed_ms: float) -> Tuple[np.ndarray, np.ndarray]:
    """(角度の配列, 飛距離の配列)。速さごとに覚えておく。"""
    return _table(round(float(speed_ms), 4), muzzle_height_cm(), float(config.AIM_TARGET_HEIGHT_CM),
                  float(config.SHUTTLE_TERMINAL_VELOCITY_MS),
                  float(config.AIM_ELEVATION_MIN_DEG), float(config.AIM_ELEVATION_MAX_DEG))


# ---- 学習(速さの当てはめ)用の表 --------------------------------------------------
# 当てはめでは、いろいろな速さで飛距離を何十回も計算する。毎回シミュレーションすると 1 回の学習に 0.4〜1.4 秒かかり、
# その間モーターの制御が止まって発射機が頭を振った(2026-12-09 の実機。撃つ瞬間に前の発射の学習が走る)。
# そこで速さを FIT_SPEED_STEP_MS 刻みにした表(角度 FIT_ANGLE_STEP_DEG 刻み)を作って覚えておき、
# 表の間は角度・速さとも直線で補間する(0.2 m/s 刻みでも、そのまま計算した値との差は 0.02cm 以下)。
# 全部の表は起動時に prepare_fit_tables() でまとめて作る(数秒。モーターの制御を始める前)。
FIT_SPEED_STEP_MS = 0.25
FIT_ANGLE_STEP_DEG = 0.25
FIT_MIN_ELEVATION_DEG = -40.0   # pitch の可動範囲(下向き 30°〜上向き 50°)より少し広く
FIT_MAX_ELEVATION_DEG = 60.0


_FIT_ANGLES = np.arange(FIT_MIN_ELEVATION_DEG, FIT_MAX_ELEVATION_DEG + 1e-9, FIT_ANGLE_STEP_DEG)
_fit_tables = {}   # (速さの番号, 発射口の高さ, 狙う高さ, 終端速度) → 角度ごとの飛距離


def _fit_table(speed_index: int, h0_cm: float, target_height_cm: float, vt: float) -> np.ndarray:
    key = (speed_index, h0_cm, target_height_cm, vt)
    tab = _fit_tables.get(key)
    if tab is None:
        tab = ranges_cm(_FIT_ANGLES, speed_index * FIT_SPEED_STEP_MS, h0_cm, target_height_cm, vt)
        _fit_tables[key] = tab
    return tab


def prepare_fit_tables(target_heights_cm: Sequence[float] = ()) -> int:
    """学習の範囲(LAUNCH_SPEED_FIT_RANGE_MS)の表をまとめて作る → 新しく作った表の数。

    学習の途中で表を作ると、そのぶん止まる(1つ 約 25ms)ので、起動時に全部作っておく。
    """
    h0 = muzzle_height_cm()
    vt = float(config.SHUTTLE_TERMINAL_VELOCITY_MS)
    lo, hi = config.LAUNCH_SPEED_FIT_RANGE_MS
    first, last = int(math.floor(lo / FIT_SPEED_STEP_MS)), int(math.ceil(hi / FIT_SPEED_STEP_MS)) + 1
    heights = {float(config.AIM_TARGET_HEIGHT_CM)} | {float(h) for h in target_heights_cm}
    made = 0
    for h in sorted(heights):
        missing = [i for i in range(first, last + 1) if (i, h0, h, vt) not in _fit_tables]
        if not missing:
            continue
        # 全部の速さ×角度を1回のシミュレーションでまとめて計算する
        speeds = np.repeat(np.asarray(missing, dtype=float) * FIT_SPEED_STEP_MS, len(_FIT_ANGLES))
        angles = np.tile(_FIT_ANGLES, len(missing))
        ranges = ranges_cm(angles, speeds, h0, h, vt).reshape(len(missing), len(_FIT_ANGLES))
        for i, row in zip(missing, ranges):
            _fit_tables[(i, h0, h, vt)] = row
        made += len(missing)
    return made


def fast_ranges_cm(elevations_deg: Sequence[float], speed_ms: float,
                   target_height_cm: Optional[float] = None, h0_cm: Optional[float] = None,
                   vt: Optional[float] = None) -> np.ndarray:
    """ranges_cm() の速い版(速さ1つ、表から補間)。表の角度の範囲外、届かない組は nan。"""
    h0 = float(muzzle_height_cm() if h0_cm is None else h0_cm)
    target = float(config.AIM_TARGET_HEIGHT_CM if target_height_cm is None else target_height_cm)
    vt = float(config.SHUTTLE_TERMINAL_VELOCITY_MS if vt is None else vt)
    s = float(speed_ms) / FIT_SPEED_STEP_MS
    i0 = int(math.floor(s))
    ws = s - i0
    el = np.asarray(elevations_deg, dtype=float)
    pos = (el - FIT_MIN_ELEVATION_DEG) / FIT_ANGLE_STEP_DEG
    j = np.floor(pos).astype(int)
    inside = (j >= 0) & (j < int(round((FIT_MAX_ELEVATION_DEG - FIT_MIN_ELEVATION_DEG) / FIT_ANGLE_STEP_DEG)))
    j = np.clip(j, 0, None)
    wa = pos - j
    out = np.zeros(el.shape)
    for idx, w in ((i0, 1.0 - ws), (i0 + 1, ws)):
        if w == 0.0:
            continue
        tab = _fit_table(idx, h0, target, vt)
        jj = np.clip(j, 0, len(tab) - 2)
        out = out + w * (tab[jj] * (1.0 - wa) + tab[jj + 1] * wa)
    return np.where(inside, out, np.nan)


SOLVE_OK = "ok"
SOLVE_TOO_FAR = "too_far"    # 一番遠くまで飛ぶ角度でも届かない → その角度で撃つ
SOLVE_TOO_NEAR = "too_near"  # 一番低い角度でも飛びすぎる → その角度で撃つ


ARC_LOW = "low"     # 低い弾道(ドライブのような球)
ARC_HIGH = "high"   # 高い弾道(ロブ・クリアのような球)
ARC_LABELS = {ARC_LOW: "ドライブ(角度・強さ固定)", ARC_HIGH: "高い弾道(ロブ)"}


def elevation_for_distance(distance_cm: float, speed_ms: float, arc: str = ARC_LOW) -> Tuple[float, str]:
    """飛距離が distance_cm になる上向きの角度 [deg] と、結果の種類を返す。

    同じ飛距離になる角度は低い弾道と高い弾道の2つある。arc で選ぶ(既定は低い方。届くまでが速い)。
    高い弾道は、一番遠くまで飛ぶ角度より上の角度を使う。届かないときはどちらも一番遠くまで飛ぶ角度、
    近すぎるときは低い弾道なら一番低い角度、高い弾道なら一番高い角度を返す。
    """
    angles, ranges = range_table(speed_ms)
    valid = ~np.isnan(ranges)
    if not valid.any():
        return float(angles[-1]), SOLVE_TOO_FAR
    angles, ranges = angles[valid], ranges[valid]
    peak = int(np.argmax(ranges))
    if arc == ARC_HIGH:
        # 高い弾道の側は、角度が上がるほど近くに落ちる → 角度を逆順に並べると単調増加になる
        high_angles, high_ranges = angles[peak:][::-1], ranges[peak:][::-1]
        high_ranges = np.maximum.accumulate(high_ranges)
        if distance_cm > high_ranges[-1]:
            return float(high_angles[-1]), SOLVE_TOO_FAR
        if distance_cm < high_ranges[0]:
            return float(high_angles[0]), SOLVE_TOO_NEAR
        return float(np.interp(distance_cm, high_ranges, high_angles)), SOLVE_OK
    if arc != ARC_LOW:
        raise ValueError(f"弾道は {ARC_LOW} か {ARC_HIGH}: {arc}")
    low_angles, low_ranges = angles[:peak + 1], ranges[:peak + 1]
    # 低い弾道の側は、角度が上がるほど遠くへ飛ぶ(単調増加)
    low_ranges = np.maximum.accumulate(low_ranges)
    if distance_cm > low_ranges[-1]:
        return float(low_angles[-1]), SOLVE_TOO_FAR
    if distance_cm < low_ranges[0]:
        return float(low_angles[0]), SOLVE_TOO_NEAR
    return float(np.interp(distance_cm, low_ranges, low_angles)), SOLVE_OK


def table_range_cm(elevation_deg: float, speed_ms: float) -> float:
    """range_cm() の速い版(表から補間)。表の角度の範囲外なら nan。"""
    angles, ranges = range_table(speed_ms)
    if not (angles[0] <= elevation_deg <= angles[-1]):
        return math.nan
    return float(np.interp(elevation_deg, angles, ranges))


def max_range_cm(speed_ms: float) -> float:
    _, ranges = range_table(speed_ms)
    return float(np.nanmax(ranges)) if not np.isnan(ranges).all() else math.nan


def fit_speed(elevations_deg: Sequence[float], distances_cm: Sequence[float],
              bounds=None, iterations: int = 40) -> float:
    """実際の飛距離に一番合う発射の速さ [m/s] を探す(誤差の2乗の和が最小になる値。黄金分割探索)。"""
    lo, hi = bounds or config.LAUNCH_SPEED_FIT_RANGE_MS
    el = np.asarray(elevations_deg, dtype=float)
    d = np.asarray(distances_cm, dtype=float)

    def cost(v):
        r = fast_ranges_cm(el, v)
        r = np.where(np.isnan(r), 0.0, r)
        return float(np.sum((r - d) ** 2))

    ratio = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, e = b - ratio * (b - a), a + ratio * (b - a)
    fc, fe = cost(c), cost(e)
    for _ in range(iterations):
        if fc < fe:
            b, e, fe = e, c, fc
            c = b - ratio * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, e, fe
            e = a + ratio * (b - a)
            fe = cost(e)
    return (a + b) / 2


def fit_speed_mixed(numeric, ordinal, prior_ms: float, bounds=None, iterations: int = 40,
                    ok_cm: Optional[float] = None, prior_weight: Optional[float] = None) -> float:
    """数字のある結果とキー入力の結果を合わせて、発射の速さ [m/s] を探す。

    numeric: (上向きの角度, 実際の距離 [cm], その距離を測った高さ [cm]) の列。
             文章の入力は床(MANUAL_LABEL_HEIGHT_CM)、自動判定は取った高さ(CATCH_HEIGHT_CM)。
    ordinal: (上向きの角度, 人の立ち位置までの距離 [cm], "short" / "ok" / "long") の列(キー入力)。
             short は「立ち位置より ok_cm 以上手前」、ok は「±ok_cm 以内」、long は「ok_cm 以上奥」になる速さを求める。
    数字の結果は誤差の2乗、キー入力は条件からはみ出した分の2乗を足し、さらに prior_ms(初期値)からの差の2乗に
    小さな重みを掛けて足したものが最小になる速さを選ぶ(キー入力だけだと合う速さに幅があるので、
    その中で初期値に一番近いものを選ぶため)。
    """
    lo, hi = bounds or config.LAUNCH_SPEED_FIT_RANGE_MS
    ok_cm = config.QUICK_LABEL_OK_CM if ok_cm is None else ok_cm
    w = config.LEARN_PRIOR_WEIGHT if prior_weight is None else prior_weight
    groups = {}
    for el, d, h in numeric:
        groups.setdefault(float(h), ([], []))
        groups[float(h)][0].append(el)
        groups[float(h)][1].append(d)
    groups = {h: (np.asarray(e, dtype=float), np.asarray(d, dtype=float)) for h, (e, d) in groups.items()}
    o_el = np.asarray([o[0] for o in ordinal], dtype=float)
    o_target = np.asarray([o[1] for o in ordinal], dtype=float)
    o_kind = [o[2] for o in ordinal]

    def cost(v):
        total = w * (v - prior_ms) ** 2
        for h, (el, d) in groups.items():
            r = fast_ranges_cm(el, v, target_height_cm=h)
            r = np.where(np.isnan(r), 0.0, r)
            total += float(np.sum((r - d) ** 2))
        if len(o_el):
            r = fast_ranges_cm(o_el, v)
            r = np.where(np.isnan(r), 0.0, r)
            for ri, target, kind in zip(r, o_target, o_kind):
                if kind == "short":
                    over = ri - (target - ok_cm)
                elif kind == "long":
                    over = (target + ok_cm) - ri
                else:
                    over = abs(ri - target) - ok_cm
                total += max(0.0, float(over)) ** 2
        return total

    ratio = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, e = b - ratio * (b - a), a + ratio * (b - a)
    fc, fe = cost(c), cost(e)
    for _ in range(iterations):
        if fc < fe:
            b, e, fe = e, c, fc
            c = b - ratio * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, e, fe
            e = a + ratio * (b - a)
            fe = cost(e)
    return (a + b) / 2
