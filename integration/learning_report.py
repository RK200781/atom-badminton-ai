#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
学習の効果を数字で見る(確認用。記録は何も書き換えない)。

    python integration\\learning_report.py
    python integration\\learning_report.py --block 10 --csv learning_report.csv --plot learning_report.png
    python integration\\learning_report.py --shots-dir 別のフォルダ

shots/ のすべての shots_*.csv を古い順にたどり、結果の付いた発射ごとに次の2つを比べる。

  学習なし:初期値(config.INITIAL_LAUNCH_SPEED_MS、yaw のずれ 0)で計算した、落ちる位置
  学習あり:その発射より「前」の記録だけで学習した値で計算した、落ちる位置

どちらも「実際に落ちた位置(文章の入力 または 自動判定で取った位置)」との差を出す。その発射自身の結果は
学習に使わない(答えを見てから当てることにならないように)ので、「その時点の学習で、次の1発をどれだけ
当てられたか」になる。学習が効いていれば、学習ありの方が差が小さく、後の発射ほど小さくなる。

あわせて、自動で狙った発射の「実際の外れ方」(人の立ち位置から何 cm ずれて落ちたか)も、古い順に並べる。
こちらは人の立ち位置の誤差なども含む、本番での外れ方そのもの。

キー入力(Z/X/C)の発射は数字が無いので、計算した位置が「足りない/ちょうど/超えた」のどれになるかを
入力と比べ、合っていた割合(一致率)を出す。
"""

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import ballistics
import config
from aiming import AimModel, fill_unlearned_speeds, fit_speed_for, learn_yaw_bias
from shots import QUICK_LABEL_TEXT, Shot, ShotLog


@dataclass
class ShotEval:
    """1発ぶんの比べた結果。距離は cm、前後はプラスが奥、左右はプラスが右(発射機から見て)。"""
    shot: Shot
    order: int                       # 全記録を通した順番(1 から)
    source: str                      # "manual"(文章)/ "key" / "auto"
    learned_count: int               # その強さで、この発射より前に学習に使えた件数
    speed_initial_ms: float
    speed_learned_ms: float
    yaw_bias_learned_deg: float
    actual_cm: Optional[float] = None          # 実際に落ちた(取った)位置までの距離(発射口から)
    pred_initial_cm: Optional[float] = None
    pred_learned_cm: Optional[float] = None
    lateral_initial_cm: Optional[float] = None  # 予想した方向と実際の方向の差を、距離で cm にしたもの
    lateral_learned_cm: Optional[float] = None
    key_match_initial: Optional[bool] = None    # キー入力の発射:計算の判定が入力と合っていたか
    key_match_learned: Optional[bool] = None
    aim_miss_cm: Optional[float] = None         # 実際の外れ方(前後):落ちた位置 − 人の立ち位置
    aim_miss_lateral_cm: Optional[float] = None  # 実際の外れ方(左右)

    @property
    def err_initial_cm(self) -> Optional[float]:
        return _diff(self.pred_initial_cm, self.actual_cm)

    @property
    def err_learned_cm(self) -> Optional[float]:
        return _diff(self.pred_learned_cm, self.actual_cm)


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else a - b


def _range(elevation_deg: float, speed_ms: float, height_cm: float) -> Optional[float]:
    r = float(ballistics.ranges_cm([elevation_deg], speed_ms, target_height_cm=height_cm)[0])
    return None if math.isnan(r) else r


def _key_label(predicted_cm: Optional[float], person_cm: float) -> Optional[str]:
    if predicted_cm is None:
        return None
    e = predicted_cm - person_cm
    if e < -config.QUICK_LABEL_OK_CM:
        return "short"
    if e > config.QUICK_LABEL_OK_CM:
        return "long"
    return "ok"


def _actual(shot: Shot, source: str) -> Tuple[Optional[float], float]:
    """(実際の距離, その距離を測った高さ)。"""
    if source == "manual":
        return shot.actual_distance_cm(), config.MANUAL_LABEL_HEIGHT_CM
    if source == "auto":
        return shot.auto_catch_from_muzzle()[1], config.CATCH_HEIGHT_CM
    return None, config.AIM_TARGET_HEIGHT_CM


def _lateral_cm(pred_dir_deg: float, actual_dir_deg: float, distance_cm: float) -> float:
    return math.tan(math.radians(pred_dir_deg - actual_dir_deg)) * distance_cm


def _aim_miss_lateral(shot: Shot, source: str, actual_cm: Optional[float]) -> Optional[float]:
    if shot.lateral_cm is not None:
        return shot.lateral_cm
    if source == "auto" and shot.person_yaw_deg is not None and actual_cm:
        return _lateral_cm(shot.auto_catch_from_muzzle()[0], shot.person_yaw_deg, actual_cm)
    return None


def evaluate(shots: Sequence[Shot]) -> List[ShotEval]:
    """古い順にたどり、結果の付いた発射ごとに「学習なし」と「その時点の学習あり」を比べる。"""
    shots = sorted(shots, key=lambda s: s.time)   # 時刻の文字列は「年-月-日 時:分:秒」なので文字列の順 = 時刻の順
    fitted: Dict[int, Tuple[float, int]] = {}     # 強さ → (学習した速さ, 件数)。結果が付くたびにその強さだけ計算し直す
    results = []
    for i, shot in enumerate(shots):
        source = shot.label_source()
        if source is None:
            continue
        prior = shots[:i]
        speeds, counts = fill_unlearned_speeds(fitted)
        yaw_bias, _ = learn_yaw_bias(prior)
        speed = shot.learn_speed()     # 初心者モードの発射(強さ 1〜3 の出力でない)は比べない
        v0 = config.INITIAL_LAUNCH_SPEED_MS.get(speed) if speed is not None else None
        if v0 is not None:
            ev = ShotEval(shot, i + 1, source, counts.get(speed, 0), v0, speeds[speed], yaw_bias)
            el = shot.elevation_deg
            actual, height = _actual(shot, source)
            if source == "key":
                if shot.person_distance_cm is not None:
                    p0 = _range(el, v0, config.AIM_TARGET_HEIGHT_CM)
                    p1 = _range(el, ev.speed_learned_ms, config.AIM_TARGET_HEIGHT_CM)
                    ev.pred_initial_cm, ev.pred_learned_cm = p0, p1
                    l0, l1 = _key_label(p0, shot.person_distance_cm), _key_label(p1, shot.person_distance_cm)
                    ev.key_match_initial = None if l0 is None else l0 == shot.quick_label
                    ev.key_match_learned = None if l1 is None else l1 == shot.quick_label
            elif actual is not None and actual > 0:
                ev.actual_cm = actual
                ev.pred_initial_cm = _range(el, v0, height)
                ev.pred_learned_cm = _range(el, ev.speed_learned_ms, height)
                if shot.person_distance_cm is not None:
                    ev.aim_miss_cm = actual - shot.person_distance_cm
                ev.aim_miss_lateral_cm = _aim_miss_lateral(shot, source, actual)
            direction = shot.actual_direction_deg()
            if direction is not None:
                distance = ev.actual_cm or shot.person_distance_cm
                if distance:
                    ev.lateral_initial_cm = _lateral_cm(shot.yaw_deg, direction, distance)
                    ev.lateral_learned_cm = _lateral_cm(shot.yaw_deg - yaw_bias, direction, distance)
            results.append(ev)
        refit = fit_speed_for(shots[:i + 1], speed) if speed is not None else None
        if refit is not None:
            fitted[speed] = refit
    return results


# ---- まとめ ----------------------------------------------------------------------

def mean_abs(values) -> Optional[float]:
    values = [abs(v) for v in values if v is not None]
    return statistics.fmean(values) if values else None


def rate(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _cm(v: Optional[float], width: int = 7) -> str:
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.0f}"


def _pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{v * 100:.0f}%"


def _improvement(before: Optional[float], after: Optional[float]) -> str:
    if before is None or after is None or before <= 0:
        return ""
    change = (after / before - 1) * 100
    return f"(学習で {abs(change):.0f}% {'減った' if change <= 0 else '増えた'})"


def blocks(evals: Sequence[ShotEval], size: int) -> List[List[ShotEval]]:
    return [list(evals[i:i + size]) for i in range(0, len(evals), size)]


def report(evals: Sequence[ShotEval], all_shots: Sequence[Shot], block: int, out=None) -> None:
    out = out or sys.stdout
    p = lambda *a: print(*a, file=out)  # noqa: E731
    numeric = [e for e in evals if e.actual_cm is not None]
    keyed = [e for e in evals if e.key_match_learned is not None or e.key_match_initial is not None]
    lateral = [e for e in evals if e.lateral_learned_cm is not None]
    aimed = [e for e in numeric if e.shot.auto_aim and e.aim_miss_cm is not None]

    p(f"発射 {len(all_shots)} 件のうち、結果の付いた発射 {len(evals)} 件"
      f"(数字の結果 {len(numeric)} 件、キー入力 {len(keyed)} 件)")
    p(f"今の学習の値: {_describe(all_shots)}")
    p("")

    p("■ 計算した落下位置と、実際に落ちた位置の差(前後。数字の結果がある発射)")
    p("   学習ありは、その発射より前の記録だけで学習した値。小さいほど当たっている。")
    if numeric:
        a0, a1 = mean_abs(e.err_initial_cm for e in numeric), mean_abs(e.err_learned_cm for e in numeric)
        p(f"   平均の差  学習なし {_cm(a0, 0)}cm  →  学習あり {_cm(a1, 0)}cm  {_improvement(a0, a1)}")
        p(f"   {block} 発ずつ(古い順):")
        p(f"     {'発射':<14}{'学習なし':>8}{'学習あり':>8}   件数")
        for b in blocks(numeric, block):
            name = f"{b[0].order}〜{b[-1].order}番目" if len(b) > 1 else f"{b[0].order}番目"
            p(f"     {name:<14}{_cm(mean_abs(e.err_initial_cm for e in b), 8)}"
              f"{_cm(mean_abs(e.err_learned_cm for e in b), 8)}   {len(b)}")
    else:
        p("   (まだありません。文章で結果を入れるか、自動判定で結果が付いた発射が必要です)")
    p("")

    if lateral:
        p("■ 左右の差(計算した方向と実際の方向。落ちた距離で cm にしたもの)")
        a0, a1 = mean_abs(e.lateral_initial_cm for e in lateral), mean_abs(e.lateral_learned_cm for e in lateral)
        p(f"   平均の差  学習なし {_cm(a0, 0)}cm  →  学習あり {_cm(a1, 0)}cm  {_improvement(a0, a1)}"
          f"  ({len(lateral)} 件)")
        p("")

    if keyed:
        p("■ キー入力(Z/X/C)の発射:計算の判定が入力と合っていた割合")
        r0 = rate(e.key_match_initial for e in keyed)
        r1 = rate(e.key_match_learned for e in keyed)
        p(f"   一致率  学習なし {_pct(r0)}  →  学習あり {_pct(r1)}  ({len(keyed)} 件)")
        p("")

    p("■ 自動で狙った発射の、実際の外れ方(人の立ち位置からのずれ。古い順)")
    if aimed:
        p(f"   平均  前後 {_cm(mean_abs(e.aim_miss_cm for e in aimed), 0)}cm"
          f"  左右 {_cm(mean_abs(e.aim_miss_lateral_cm for e in aimed), 0)}cm  ({len(aimed)} 件)")
        p(f"     {'発射':<14}{'前後':>8}{'左右':>8}   件数")
        for b in blocks(aimed, block):
            name = f"{b[0].order}〜{b[-1].order}番目" if len(b) > 1 else f"{b[0].order}番目"
            p(f"     {name:<14}{_cm(mean_abs(e.aim_miss_cm for e in b), 8)}"
              f"{_cm(mean_abs(e.aim_miss_lateral_cm for e in b), 8)}   {len(b)}")
    else:
        p("   (まだありません)")
    p("")

    p("■ 1発ごと(差 = 計算した位置 − 実際の位置。プラスは計算の方が奥)")
    p(f"   {'番目':>4} {'記録':<26}{'強さ':>4} {'結果':<6}{'学習件数':>6}"
      f"{'速さ(なし→あり)':>16}{'実際':>7}{'差なし':>7}{'差あり':>7}{'外れ前後':>8}")
    for e in evals:
        s = e.shot
        name = f"{s.session[:15]} #{s.shot_id}"
        src = {"manual": "文章", "auto": "自動", "key": "キー"}[e.source]
        if e.source == "key":
            label = QUICK_LABEL_TEXT.get(s.quick_label, s.quick_label)
            mark = lambda m: "-" if m is None else ("○" if m else "×")  # noqa: E731
            tail = f"  入力「{label}」 判定 なし{mark(e.key_match_initial)} あり{mark(e.key_match_learned)}"
            p(f"   {e.order:>4} {name:<26}{s.speed:>4} {src:<6}{e.learned_count:>6}"
              f"{e.speed_initial_ms:>8.1f}→{e.speed_learned_ms:<6.1f}{tail}")
            continue
        p(f"   {e.order:>4} {name:<26}{s.speed:>4} {src:<6}{e.learned_count:>6}"
          f"{e.speed_initial_ms:>8.1f}→{e.speed_learned_ms:<6.1f}{_cm(e.actual_cm)}{_cm(e.err_initial_cm)}"
          f"{_cm(e.err_learned_cm)}{_cm(e.aim_miss_cm, 8)}")


def _describe(all_shots: Sequence[Shot]) -> str:
    model = AimModel()
    model.learn(list(all_shots))
    return model.describe()


CSV_COLUMNS = ["order", "session", "shot_id", "time", "speed", "source", "auto_aim", "learned_count",
               "speed_initial_ms", "speed_learned_ms", "yaw_bias_learned_deg", "actual_cm",
               "pred_initial_cm", "pred_learned_cm", "err_initial_cm", "err_learned_cm",
               "lateral_initial_cm", "lateral_learned_cm", "quick_label", "key_match_initial", "key_match_learned",
               "aim_miss_cm", "aim_miss_lateral_cm"]


def write_csv(evals: Sequence[ShotEval], path: Path) -> None:
    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return "1" if v else "0"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # BOM 付き:Excel で文字化けしないように
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for e in evals:
            s = e.shot
            row = {"session": s.session, "shot_id": s.shot_id, "time": s.time, "speed": s.speed,
                   "auto_aim": s.auto_aim, "quick_label": s.quick_label,
                   "err_initial_cm": e.err_initial_cm, "err_learned_cm": e.err_learned_cm}
            w.writerow([fmt(row[c] if c in row else getattr(e, c)) for c in CSV_COLUMNS])


def write_plot(evals: Sequence[ShotEval], path: Path, block: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans",
                                              "Noto Sans CJK JP", "IPAexGothic", "DejaVu Sans"]

    numeric = [e for e in evals if e.actual_cm is not None]
    aimed = [e for e in numeric if e.shot.auto_aim and e.aim_miss_cm is not None]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    def rolling(values):
        out = []
        for i in range(len(values)):
            window = [abs(v) for v in values[max(0, i - block + 1):i + 1] if v is not None]
            out.append(statistics.fmean(window) if window else math.nan)
        return out

    ax = axes[0]
    x = [e.order for e in numeric]
    for attr, label, color in (("err_initial_cm", "学習なし", "#9aa0a6"), ("err_learned_cm", "学習あり", "#1a73e8")):
        values = [getattr(e, attr) for e in numeric]
        ax.scatter(x, [math.nan if v is None else abs(v) for v in values], s=14, color=color, alpha=0.5)
        ax.plot(x, rolling(values), color=color, label=f"{label}(直近 {block} 発の平均)")
    ax.set_ylabel("計算と実際の差 [cm]")
    ax.set_title("計算した落下位置と、実際に落ちた位置の差(前後)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    x = [e.order for e in aimed]
    for attr, label, color in (("aim_miss_cm", "前後", "#d93025"), ("aim_miss_lateral_cm", "左右", "#188038")):
        values = [getattr(e, attr) for e in aimed]
        ax.scatter(x, [math.nan if v is None else abs(v) for v in values], s=14, color=color, alpha=0.5)
        ax.plot(x, rolling(values), color=color, label=f"{label}(直近 {block} 発の平均)")
    ax.set_ylabel("人の立ち位置からのずれ [cm]")
    ax.set_title("自動で狙った発射の、実際の外れ方")
    ax.set_xlabel("何番目の発射か(全記録を通して古い順)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    if aimed:
        ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="学習の効果(外れ方がどれだけ減ったか)を数字で見る")
    parser.add_argument("--shots-dir", type=Path, default=config.SHOTS_DIR)
    parser.add_argument("--block", type=int, default=5, help="何発ずつまとめて平均するか(既定 5)")
    parser.add_argument("--csv", type=Path, help="1発ごとの結果を CSV に書き出す")
    parser.add_argument("--plot", type=Path, help="グラフを画像(png)に書き出す(matplotlib が必要)")
    args = parser.parse_args(argv)
    block = max(1, args.block)

    shots = ShotLog(args.shots_dir, "__report__").all()   # 読むだけ(このセッションのファイルは作らない)
    evals = evaluate(shots)
    report(evals, shots, block)
    if args.csv:
        write_csv(evals, args.csv)
        print(f"\n1発ごとの結果を書き出しました: {args.csv}")
    if args.plot:
        try:
            write_plot(evals, args.plot, block)
            print(f"グラフを書き出しました: {args.plot}")
        except ImportError:
            print("グラフには matplotlib が必要です(pip install matplotlib)。グラフ以外はそのまま使えます。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
