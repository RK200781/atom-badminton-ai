# -*- coding: utf-8 -*-
"""打ち返せたかの自動判定を、人の入力(J/K/L キー)と比べる(段階3の確認用。何も書き換えない)。

    python rally_check.py                       practice_logs/ のすべてのセッション
    python rally_check.py --session S1 S2       指定したセッションだけ

practice_logs/<セッション>/rally.csv を読み、発射ごとに「自動の判定」と「人の入力」(どちらも最後の行)を比べる。
出すもの:
    ・自動の結果ごとの正解率(自動がそう言ったもののうち、人も同じだった割合)。**一番大事なのは hit の正解率**
      (打てていないのに褒めると信用を失うため)
    ・人の結果ごとの見つけた割合(人がそう言ったもののうち、自動も同じだった割合)
    ・unknown の割合(自動で判定したもののうち)
    ・取り違えの表(行 = 自動、列 = 人)
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import config
from practice_log import SOURCE_AUTO, SOURCE_HUMAN, read_rally_csv
from rally_result import HIT, NO_SWING, RESULT_LABELS, RESULTS, SWING_MISS, UNKNOWN


def latest_by_shot(rows) -> Tuple[Dict[int, str], Dict[int, str]]:
    auto, human = {}, {}
    for r in rows:
        try:
            sid = int(r["発射番号"])
        except (TypeError, ValueError):
            continue
        if r["結果"] not in RESULTS:
            continue
        (auto if r["出どころ"] == SOURCE_AUTO else human if r["出どころ"] == SOURCE_HUMAN else {})[sid] = r["結果"]
    return auto, human


def evaluate(pairs: List[Tuple[str, str]], auto_all: List[str]) -> dict:
    """pairs = [(自動, 人)]、auto_all = 自動の結果すべて(人の入力がないものも)。"""
    out = {"pairs": len(pairs), "auto": len(auto_all),
           "unknown_ratio": (auto_all.count(UNKNOWN) / len(auto_all)) if auto_all else None,
           "precision": {}, "recall": {}, "confusion": {}}
    for a in RESULTS:
        for h in RESULTS:
            out["confusion"][(a, h)] = sum(1 for p in pairs if p == (a, h))
    for c in (HIT, SWING_MISS, NO_SWING):
        said = [h for a, h in pairs if a == c]
        out["precision"][c] = (said.count(c), len(said))
        truth = [a for a, h in pairs if h == c]
        out["recall"][c] = (truth.count(c), len(truth))
    return out


def ratio(n_d) -> str:
    n, d = n_d
    return f"{n}/{d}" + (f"({n / d * 100:.0f}%)" if d else "")


def report(ev: dict) -> str:
    lines = [f"人の入力と比べられた発射 {ev['pairs']} 回(自動で判定した発射 {ev['auto']} 回)"]
    if ev["unknown_ratio"] is not None:
        lines.append(f"判定できない(unknown)の割合:{ev['unknown_ratio'] * 100:.0f}%")
    lines.append(f"**「打ち返した」と出たもののうち、本当に打ち返していた割合**:{ratio(ev['precision'][HIT])}")
    for c in (SWING_MISS, NO_SWING):
        lines.append(f"「{RESULT_LABELS[c]}」と出たもののうち、人も同じだった割合:{ratio(ev['precision'][c])}")
    for c in (HIT, SWING_MISS, NO_SWING):
        lines.append(f"人が「{RESULT_LABELS[c]}」としたもののうち、自動も同じだった割合:{ratio(ev['recall'][c])}")
    lines.append("取り違えの表(行 = 自動、列 = 人):")
    lines.append("            " + "".join(f"{RESULT_LABELS[h]:>8}" for h in RESULTS))
    for a in RESULTS:
        lines.append(f"  {RESULT_LABELS[a]:<8}" + "".join(f"{ev['confusion'][(a, h)]:>10d}" for h in RESULTS))
    return "\n".join(lines).replace("**", "")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="打ち返せたかの自動判定を、人の入力と比べる")
    p.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR)
    p.add_argument("--session", nargs="*", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.session:
        files = [args.practice_dir / s / "rally.csv" for s in args.session]
    else:
        files = sorted(args.practice_dir.glob("*/rally.csv"))
    files = [f for f in files if f.exists()]
    if not files:
        print(f"rally.csv が見つかりません({args.practice_dir})。")
        return 1
    pairs, auto_all = [], []
    for f in files:
        auto, human = latest_by_shot(read_rally_csv(f))
        auto_all += list(auto.values())
        pairs += [(auto[s], human[s]) for s in auto if s in human]
    print(f"セッション {len(files)} 個")
    print(report(evaluate(pairs, auto_all)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
