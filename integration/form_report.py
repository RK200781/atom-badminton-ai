# -*- coding: utf-8 -*-
"""フォーム(関節の角度)の記録を一覧にする(段階5。何も書き換えない)。

    python form_report.py                       practice_logs/ のすべてのセッション
    python form_report.py --session S1 S2       指定したセッションだけ

practice_logs/<セッション>/form.csv(スイングごとの角度)と rally.csv(打ち返せたか。人の入力を優先)を読み、
    ・セッションごとに、測れたスイングの数と、角度ごとの中央値
    ・全体で、打ち返したとき(hit)と空振り(swing_miss)の角度ごとの中央値と件数、比較(件数が足りるときだけ)
を出す。**角度は 1 台のカメラから出した目安。** 「正しいフォームは何度」という基準とは比べない。
"""

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import config
from form import ANGLES, FormRecord, compare
from practice_log import SOURCE_AUTO, SOURCE_HUMAN, read_form_csv, read_rally_csv
from rally_result import RESULTS


def final_results(rally_rows) -> Dict[int, str]:
    """発射番号 → 結果。人の入力があればそれ、無ければ自動の最後の行。"""
    auto, human = {}, {}
    for r in rally_rows:
        try:
            sid = int(r["発射番号"])
        except (TypeError, ValueError):
            continue
        if r["結果"] not in RESULTS:
            continue
        if r["出どころ"] == SOURCE_HUMAN:
            human[sid] = r["結果"]
        elif r["出どころ"] == SOURCE_AUTO:
            auto[sid] = r["結果"]
    return {**auto, **human}


def records_from_rows(form_rows, results: Dict[int, str]) -> List[FormRecord]:
    """form.csv の行(スイングごと・角度ごと)→ スイングごとの FormRecord。"""
    by_swing = defaultdict(dict)
    shot = {}
    for r in form_rows:
        if not r["ピークに一番近い値"]:
            continue
        key = r["スイングのピーク"]
        by_swing[key][r["角度"]] = float(r["ピークに一番近い値"])
        shot[key] = int(r["発射番号"]) if r["発射番号"] else None
    return [FormRecord(shot[k], results.get(shot[k]) if shot[k] is not None else None, v)
            for k, v in by_swing.items()]


def session_line(name: str, records: List[FormRecord]) -> str:
    parts = []
    for a in ANGLES:
        vals = [r.at_peak[a] for r in records if a in r.at_peak]
        parts.append(f"{a} {statistics.median(vals):.0f}°" if vals else f"{a} -")
    return f"{name}: 測れたスイング {len(records)} 回  " + "  ".join(parts)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="フォーム(関節の角度)の記録を一覧にする")
    p.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR)
    p.add_argument("--session", nargs="*", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.session:
        dirs = [args.practice_dir / s for s in args.session]
    else:
        dirs = sorted(p.parent for p in args.practice_dir.glob("*/form.csv"))
    dirs = [d for d in dirs if (d / "form.csv").exists()]
    if not dirs:
        print(f"form.csv が見つかりません({args.practice_dir})。")
        return 1
    print("角度は 1 台のカメラから出した目安です(奥行き方向は誤差が大きい)。")
    all_records = []
    for d in dirs:
        rally = d / "rally.csv"
        results = final_results(read_rally_csv(rally)) if rally.exists() else {}
        recs = records_from_rows(read_form_csv(d / "form.csv"), results)
        all_records += recs
        print(session_line(d.name, recs))
    print("打ち返したときと空振りのときの比較(中央値と件数):")
    for c in compare(all_records):
        hm = "-" if c.hit_median is None else f"{c.hit_median:.0f}°"
        mm = "-" if c.miss_median is None else f"{c.miss_median:.0f}°"
        print(f"  {c.name}: 打ち返した {hm}({c.hit_n} 回)・空振り {mm}({c.miss_n} 回)")
        print(f"    {c.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
