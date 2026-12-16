# -*- coding: utf-8 -*-
"""保存した IMU(practice_logs/<セッション>/imu.csv)でスイングを検出し、人が付けた正解と比べる(しきい値の調整用)。

    python swing_check.py --session S                                   検出したスイングの一覧
    python swing_check.py --session S --truth-frames truth.txt          正解(録画のフレーム番号)と比べる
    python swing_check.py --session S --truth-times truth.txt           正解(補正した時刻 [秒])と比べる
    python swing_check.py --session S --truth-frames truth.txt --sweep  しきい値の組み合わせごとの見逃し・誤検出
    python swing_check.py --session S --start-dps 500 --min-peak-dps 800   しきい値を変えて試す

正解のファイル:1 行に 1 つ(カンマ・空白区切りも可。# から後はメモ)。
フレーム番号は、自動版の録画(shots/session_<セッション>.mp4)をコマ送りして、振った瞬間(一番速いところ)を選ぶ。
フレームの時刻は shots/session_<セッション>_frames.csv から取り、config.CAMERA_LATENCY_SEC を引く。
振らない動作だけのときは、空の正解ファイルを渡すと、検出したものがすべて誤検出として数えられる。

見逃し = 正解のうち、±SWING_TRUTH_TOLERANCE_SEC 秒以内に検出がなかったもの。誤検出 = 正解に対応しなかった検出。
"""

import argparse
import csv
import itertools
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import List

import config
from camera_latency import read_frame_times
from imu_sync import camera_capture_time
from swing import SwingConfig, SwingDetector, SwingEvent, is_clipped


def read_imu_rows(path: Path):
    """imu.csv → 時刻の順の行(t、ax..gz、gyro_mag、accel_mag)。"""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(SimpleNamespace(
                t=float(r["補正した時刻"]), ax=float(r["ax"]), ay=float(r["ay"]), az=float(r["az"]),
                gx=float(r["gx"]), gy=float(r["gy"]), gz=float(r["gz"]),
                gyro_mag=float(r["角速度の大きさ"]), accel_mag=float(r["加速度の大きさ"])))
    rows.sort(key=lambda r: r.t)
    return rows


def detect(rows, cfg: SwingConfig) -> List[SwingEvent]:
    det = SwingDetector(cfg)
    out = []
    for r in rows:
        ev = det.feed(r.t, r.gyro_mag, r.accel_mag, is_clipped(r, cfg))
        if ev is not None:
            out.append(ev)
    if rows:
        ev = det.flush(rows[-1].t + 1.0)
        if ev is not None:
            out.append(ev)
    return out


def read_numbers(path: Path) -> List[float]:
    text = Path(path).read_text(encoding="utf-8-sig")
    nums = []
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        nums += [float(x) for x in re.split(r"[,\s]+", line.strip()) if x]
    return nums


def frames_to_times(frames: List[float], frame_times: List[float], latency_sec: float = None) -> List[float]:
    out = []
    for f in frames:
        i = int(f)
        if not 0 <= i < len(frame_times):
            raise ValueError(f"フレーム番号 {i} は録画にありません(0〜{len(frame_times) - 1})")
        out.append(camera_capture_time(frame_times[i], latency_sec))
    return out


@dataclass
class Score:
    truth: int
    detected: int
    hits: int
    misses: List[float]             # 見逃した正解の時刻
    false_alarms: List[float]       # 誤検出のピークの時刻
    errors: List[float]             # 対応した組の(検出 − 正解)秒


def score(truth: List[float], swings: List[SwingEvent], tol: float = config.SWING_TRUTH_TOLERANCE_SEC) -> Score:
    """正解と検出を、近い組から順に 1 対 1 で対応させる。"""
    pairs = sorted((abs(s.peak_t - t), i, j) for i, t in enumerate(truth) for j, s in enumerate(swings)
                   if abs(s.peak_t - t) <= tol)
    used_t, used_s, errors = set(), set(), []
    for _, i, j in pairs:
        if i in used_t or j in used_s:
            continue
        used_t.add(i)
        used_s.add(j)
        errors.append(swings[j].peak_t - truth[i])
    return Score(truth=len(truth), detected=len(swings), hits=len(used_t),
                 misses=[t for i, t in enumerate(truth) if i not in used_t],
                 false_alarms=[s.peak_t for j, s in enumerate(swings) if j not in used_s], errors=errors)


def sweep(rows, truth, base: SwingConfig):
    """しきい値の組み合わせごとの (見逃し, 誤検出, 設定)。良い順。"""
    results = []
    for start, end, peak in itertools.product((300, 400, 500, 600), (150, 200, 300), (500, 600, 800, 1000)):
        if end >= start or peak < start:
            continue
        cfg = replace(base, start_dps=float(start), end_dps=float(end), min_peak_dps=float(peak))
        sc = score(truth, detect(rows, cfg))
        results.append((len(sc.misses), len(sc.false_alarms), cfg))
    results.sort(key=lambda r: (r[0] + r[1], r[0]))
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="保存した IMU でスイングを検出し、正解と比べる")
    p.add_argument("--session", required=True)
    p.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR)
    p.add_argument("--shots-dir", type=Path, default=config.SHOTS_DIR, help="録画のフォルダ(--truth-frames のとき)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--truth-frames", type=Path, help="正解:録画のフレーム番号の一覧")
    g.add_argument("--truth-times", type=Path, help="正解:補正した時刻 [秒] の一覧")
    p.add_argument("--tolerance", type=float, default=config.SWING_TRUTH_TOLERANCE_SEC)
    p.add_argument("--start-dps", type=float, default=None)
    p.add_argument("--end-dps", type=float, default=None)
    p.add_argument("--min-peak-dps", type=float, default=None)
    p.add_argument("--refractory-sec", type=float, default=None)
    p.add_argument("--sweep", action="store_true", help="しきい値の組み合わせを試して表にする(正解が必要)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    imu_csv = args.practice_dir / args.session / "imu.csv"
    if not imu_csv.exists():
        print(f"見つかりません: {imu_csv}")
        return 1
    cfg = SwingConfig()
    for name in ("start_dps", "end_dps", "min_peak_dps", "refractory_sec"):
        v = getattr(args, name)
        if v is not None:
            cfg = replace(cfg, **{name: v})
    rows = read_imu_rows(imu_csv)
    swings = detect(rows, cfg)
    print(f"IMU {len(rows)} 個、スイング {len(swings)} 回(始まり {cfg.start_dps:.0f}、終わり {cfg.end_dps:.0f}、"
          f"ピーク {cfg.min_peak_dps:.0f} deg/s 以上)")
    t0 = rows[0].t if rows else 0.0
    for k, s in enumerate(swings, 1):
        print(f"  {k:3d}. ピーク {s.peak_t:.3f}(記録の始めから {s.peak_t - t0:7.2f} 秒) {s.describe()}")
    truth = None
    if args.truth_frames:
        frames_csv = args.shots_dir / f"session_{args.session}_frames.csv"
        if not frames_csv.exists():
            print(f"見つかりません: {frames_csv}")
            return 1
        truth = frames_to_times(read_numbers(args.truth_frames), read_frame_times(frames_csv))
    elif args.truth_times:
        truth = read_numbers(args.truth_times)
    if truth is None:
        if args.sweep:
            print("--sweep には正解(--truth-frames か --truth-times)が必要です。")
            return 1
        return 0
    sc = score(truth, swings, args.tolerance)
    print(f"正解 {sc.truth} 回、検出 {sc.detected} 回 → 一致 {sc.hits}、見逃し {len(sc.misses)}、"
          f"誤検出 {len(sc.false_alarms)}")
    if sc.errors:
        err = sorted(sc.errors)
        print(f"  ピークの時刻の差(検出 − 正解):中央値 {err[len(err) // 2] * 1000:+.0f} ms、"
              f"最小 {err[0] * 1000:+.0f} ms、最大 {err[-1] * 1000:+.0f} ms")
    for t in sc.misses:
        print(f"  見逃し:正解 {t:.3f}(記録の始めから {t - t0:.2f} 秒)")
    for t in sc.false_alarms:
        print(f"  誤検出:{t:.3f}(記録の始めから {t - t0:.2f} 秒)")
    if args.sweep:
        print("しきい値の組み合わせ(見逃し + 誤検出 が少ない順、上位 10):")
        for miss, fa, c in sweep(rows, truth, cfg)[:10]:
            print(f"  始まり {c.start_dps:4.0f}  終わり {c.end_dps:4.0f}  ピーク {c.min_peak_dps:5.0f}  → "
                  f"見逃し {miss}、誤検出 {fa}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
