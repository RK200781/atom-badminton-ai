#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
これまでの発射に自動判定(受け手が取りに行った位置)をかけて、入力済みの結果と比べる(確認用。何も書き換えない)。

    python integration\\check_auto_labels.py
    python integration\\check_auto_labels.py --shots-dir 別のフォルダ --person-dir 別のフォルダ

発射の記録(shots_*.csv)の時刻と、カメラが記録した立ち位置(person_positions/person_position_*.csv)を
時刻で突き合わせ、自動版と同じ計算(catch_label.estimate_catch)で判定する。
自動判定は「受け手が必ず取りに行く」ことが前提なので、見送った発射は合わなくて当然。
"""

import argparse
import csv
import datetime
import math
import sys
from pathlib import Path

import config
from catch_label import estimate_catch
from shots import Shot, ShotLog


def load_person_rows(person_dir: Path):
    rows = []
    for path in sorted(Path(person_dir).glob("person_position_*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append((float(r["timestamp"]), float(r["X_cm"]), float(r["Z_cm"])))
                except (KeyError, ValueError):
                    continue
    rows.sort()
    return rows


def shot_epoch(shot: Shot) -> float:
    return datetime.datetime.strptime(shot.time, "%Y-%m-%d %H:%M:%S.%f").timestamp()


def human_result(shot: Shot) -> str:
    if shot.actual_distance_cm() is not None and shot.person_distance_cm is not None:
        e = shot.actual_distance_cm() - shot.person_distance_cm
        return f"{abs(e) / 100:.2f}m {'奥' if e >= 0 else '手前'}"
    if shot.quick_label:
        return {"short": "足りない", "ok": "ちょうど", "long": "超えた"}[shot.quick_label]
    return shot.feedback_text or "(なし)"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="自動判定を、これまでの発射で確かめる")
    parser.add_argument("--shots-dir", type=Path, default=config.SHOTS_DIR)
    parser.add_argument("--person-dir", type=Path, default=config.PERSON_CSV_DIR)
    args = parser.parse_args(argv)

    shots = ShotLog(args.shots_dir, "__check__").all()   # 読むだけ(このセッションのファイルは作らない)
    persons = load_person_rows(args.person_dir)
    print(f"発射 {len(shots)} 件、立ち位置 {len(persons)} 件")
    print(f"{'発射':<28} {'人の入力':<20} {'自動判定':<28} 移動量")
    for shot in shots:
        name = f"{shot.session[:15]} #{shot.shot_id}"
        if shot.person_X_cm is None or shot.person_Z_cm is None:
            print(f"{name:<28} {human_result(shot):<20} {'(撃った時に人がいない)':<28}")
            continue
        t_fire = shot_epoch(shot)
        samples = [r for r in persons if t_fire <= r[0] <= t_fire + config.AUTO_LABEL_WINDOW_SEC]
        result = estimate_catch((shot.person_X_cm, shot.person_Z_cm), samples, t_fire)
        if not result.usable:
            print(f"{name:<28} {human_result(shot):<20} {'判定できず: ' + result.note}")
            continue
        forward = result.Z_cm + config.LAUNCHER_MUZZLE_BEHIND_CAMERA_CM
        distance = math.hypot(result.X_cm, forward)
        e = distance - shot.person_distance_cm
        auto = f"{abs(e) / 100:.2f}m {'奥' if e >= 0 else '手前'}"
        print(f"{name:<28} {human_result(shot):<20} {auto:<28} {result.move_cm:.0f}cm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
