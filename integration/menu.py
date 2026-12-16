# -*- coding: utf-8 -*-
"""練習メニュー(段階6):形、検査、Gemini なしで作る決まり、セットの進行。

**Gemini は提案するだけ。** 決められた項目と範囲の中から選ばせ、ここで検査し、人が選んで(N キー)、人が始める
(今ある F キー・M キー・声の「スタート」)。このファイルは発射機を動かさない(自動発射を「始める」ことはしない)。
セットの球数に達したら、自動発射をオフにするよう知らせるだけ(MenuRunner.take_stop)。

1 セットの項目(これ以外は受け付けない):
    arc           弾道:"drive"(ドライブ)/ "lob"(ロブ)
    shots         球数:MENU_SHOTS_MIN〜MENU_SHOTS_MAX
    interval_sec  発射の間隔[秒]:config.AUTO_FIRE_INTERVAL_SEC 以上、MENU_INTERVAL_MAX_SEC 以下(今の間隔より短くはできない)
    rest_sec      セット後の休憩[秒]:MENU_REST_MIN_SEC〜MENU_REST_MAX_SEC
    goal          ねらい(表示用の短い文):MENU_GOAL_MAX_CHARS 文字まで
セットは MENU_MAX_SETS まで。強さ・角度・狙う位置は含めない(今の自動の計算に任せる)。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import ballistics
import config

ARC_NAMES = {"drive": ballistics.ARC_LOW, "lob": ballistics.ARC_HIGH}
ARC_WORDS = {"drive": "ドライブ", "lob": "ロブ"}
SET_KEYS = ("arc", "shots", "interval_sec", "rest_sec", "goal")
SOURCE_GEMINI = "Gemini の提案"
SOURCE_RULE = "決まりで作ったメニュー"


@dataclass
class MenuSet:
    arc: str                # "drive" / "lob"
    shots: int
    interval_sec: float
    rest_sec: int
    goal: str = ""

    def describe(self) -> str:
        g = f"「{self.goal}」" if self.goal else ""
        return (f"{ARC_WORDS[self.arc]} {self.shots} 球・間隔 {self.interval_sec:.0f} 秒・"
                f"休憩 {self.rest_sec} 秒 {g}").strip()


@dataclass
class Menu:
    sets: List[MenuSet]
    source: str             # SOURCE_GEMINI / SOURCE_RULE
    note: str = ""          # 決まりで作った理由など

    def describe(self) -> str:
        return " / ".join(f"{i + 1}. {s.describe()}" for i, s in enumerate(self.sets))


def _limits():
    return dict(shots=(config.MENU_SHOTS_MIN, config.MENU_SHOTS_MAX),
                interval=(config.AUTO_FIRE_INTERVAL_SEC, config.MENU_INTERVAL_MAX_SEC),
                rest=(config.MENU_REST_MIN_SEC, config.MENU_REST_MAX_SEC))


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_int(v) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def validate_menu(args, allowed_arcs=tuple(ARC_NAMES)) -> Tuple[Optional[Menu], List[str]]:
    """propose_menu の引数を検査する。(Menu, []) か (None, 理由のリスト)。範囲外・知らない項目・型の間違いは受け付けない。"""
    errors = []
    lim = _limits()
    if not isinstance(args, dict):
        return None, ["引数の形が違います(sets を持つオブジェクト)"]
    extra = sorted(set(args) - {"sets"})
    if extra:
        errors.append(f"知らない項目があります: {', '.join(extra)}")
    sets = args.get("sets")
    if not isinstance(sets, (list, tuple)) or not sets:
        return None, errors + ["sets(セットのリスト)がありません"]
    if len(sets) > config.MENU_MAX_SETS:
        errors.append(f"セットは {config.MENU_MAX_SETS} つまでです({len(sets)} つ)")
    out = []
    for i, s in enumerate(sets[:config.MENU_MAX_SETS + 1], start=1):
        where = f"{i} セット目"
        if not isinstance(s, dict):
            errors.append(f"{where}: 形が違います")
            continue
        extra = sorted(set(s) - set(SET_KEYS))
        if extra:
            errors.append(f"{where}: 知らない項目があります: {', '.join(extra)}(強さ・角度・狙う位置は決められません)")
        missing = [k for k in ("arc", "shots", "interval_sec", "rest_sec") if k not in s]
        if missing:
            errors.append(f"{where}: 項目が足りません: {', '.join(missing)}")
            continue
        arc = s["arc"]
        if arc not in ARC_NAMES:
            errors.append(f"{where}: 弾道は drive か lob です({arc!r})")
        elif arc not in allowed_arcs:
            errors.append(f"{where}: 今は {ARC_WORDS[arc]} は使えません")
        shots = _as_int(s["shots"])
        if shots is None:
            errors.append(f"{where}: 球数は整数です({s['shots']!r})")
        elif not lim["shots"][0] <= shots <= lim["shots"][1]:
            errors.append(f"{where}: 球数は {lim['shots'][0]}〜{lim['shots'][1]} です({shots})")
        interval = s["interval_sec"]
        if not _is_number(interval):
            errors.append(f"{where}: 間隔は数です({interval!r})")
        elif not lim["interval"][0] <= interval <= lim["interval"][1]:
            errors.append(f"{where}: 間隔は {lim['interval'][0]:.0f}〜{lim['interval'][1]:.0f} 秒です({interval})")
        rest = _as_int(s["rest_sec"])
        if rest is None:
            errors.append(f"{where}: 休憩は整数の秒です({s['rest_sec']!r})")
        elif not lim["rest"][0] <= rest <= lim["rest"][1]:
            errors.append(f"{where}: 休憩は {lim['rest'][0]}〜{lim['rest'][1]} 秒です({rest})")
        goal = s.get("goal", "")
        if not isinstance(goal, str):
            errors.append(f"{where}: ねらいは文です")
        elif len(goal) > config.MENU_GOAL_MAX_CHARS:
            errors.append(f"{where}: ねらいは {config.MENU_GOAL_MAX_CHARS} 文字までです")
        if not errors:
            out.append(MenuSet(arc, shots, float(interval), rest, goal.strip()))
    if errors:
        return None, errors
    return Menu(out, SOURCE_GEMINI), []


# ---- Gemini なしで作る決まり ----

def rule_menu(summary=None, allowed_arcs=tuple(ARC_NAMES), why: str = "") -> Menu:
    """集計から、決まりでメニューを作る。判定できた球が少なければ、ふつうのメニュー。

    成功率が高ければ間隔を少し短く・球数を多く、低ければ間隔を長く・球数を少なく。成功率の低い弾道を先に。
    """
    base = config.AUTO_FIRE_INTERVAL_SEC
    arcs = [a for a in ("drive", "lob") if a in allowed_arcs] or ["drive"]
    rate = summary.success_rate() if summary is not None else None
    if rate is None:
        shots, interval, level = 10, base + 3, "ふつう"
    elif rate >= config.MENU_RULE_HIGH_RATE:
        shots, interval, level = 15, base + 1, "成功率が高いので、間隔を短めに"
    elif rate < config.MENU_RULE_LOW_RATE:
        shots, interval, level = 8, base + 5, "成功率が低めなので、間隔を長めに・球数を少なめに"
    else:
        shots, interval, level = 10, base + 3, "ふつう"
    interval = min(max(interval, base), config.MENU_INTERVAL_MAX_SEC)
    if summary is not None and len(arcs) > 1:
        rates = {a: summary.arc_rate(a) for a in arcs}
        known = {a: r for a, r in rates.items() if r is not None}
        if len(known) == 2:
            arcs.sort(key=lambda a: known[a])            # 成功率の低い弾道を先に
    sets = [MenuSet(a, shots, float(interval), 60, f"{ARC_WORDS[a]}をていねいに") for a in arcs]
    note = level if not why else f"{why}。{level}"
    return Menu(sets, SOURCE_RULE, note)


# ---- セットの進行 ----

READY, RUNNING, RESTING, DONE = "ready", "running", "resting", "done"
STATE_WORDS = {READY: "始める準備", RUNNING: "セット中", RESTING: "休憩", DONE: "終わり"}


@dataclass
class MenuProgress:
    index: int = 0          # 今のセット(0 から)
    fired: int = 0          # 今のセットで撃った数
    state: str = READY
    rest_until: Optional[float] = None
    log: List[str] = field(default_factory=list)


class MenuRunner:
    """選んだメニューを進める。撃った数を数え、球数に達したら「自動発射をオフに」を出す(take_stop)。

    自動発射を始めることはしない。次のセットも、人が F キー・M キー・声の「スタート」で始める。
    """

    def __init__(self, menu: Menu):
        self.menu = menu
        self.p = MenuProgress()
        self._stop_reason: Optional[str] = None

    @property
    def current(self) -> Optional[MenuSet]:
        return self.menu.sets[self.p.index] if self.p.state != DONE else None

    @property
    def finished(self) -> bool:
        return self.p.state == DONE

    def on_fire(self, now: float) -> None:
        if self.p.state == DONE:
            return
        self.p.state = RUNNING
        self.p.fired += 1
        s = self.menu.sets[self.p.index]
        if self.p.fired >= s.shots:
            done = self.p.index + 1
            self._stop_reason = f"メニューの {done} セット目の球数({s.shots} 球)に達しました"
            self.p.log.append(self._stop_reason)
            if done >= len(self.menu.sets):
                self.p.state = DONE
            else:
                self.p.index += 1
                self.p.fired = 0
                self.p.state = RESTING
                self.p.rest_until = now + s.rest_sec

    def take_stop(self) -> Optional[str]:
        """球数に達したら、自動発射をオフにする理由を 1 回だけ返す。"""
        r, self._stop_reason = self._stop_reason, None
        return r

    def interval_sec(self) -> Optional[float]:
        """今のセットの発射の間隔(今の AUTO_FIRE_INTERVAL_SEC より短くはならない)。終わっていれば None。"""
        s = self.current
        return None if s is None else max(s.interval_sec, config.AUTO_FIRE_INTERVAL_SEC)

    def arc(self) -> Optional[str]:
        s = self.current
        return None if s is None else ARC_NAMES[s.arc]

    def describe(self, now: float) -> str:
        if self.p.state == DONE:
            return "メニュー: 終わりました"
        s = self.current
        head = f"メニュー {self.p.index + 1}/{len(self.menu.sets)} セット目 {s.describe()}"
        if self.p.state == RESTING and self.p.rest_until is not None and now < self.p.rest_until:
            return f"{head}  休憩 あと {self.p.rest_until - now:.0f} 秒(始めるのは F キーか「スタート」)"
        if self.p.state == RUNNING:
            return f"{head}  {self.p.fired}/{s.shots} 球"
        return f"{head}  始めるのは F キーか「スタート」"


def menu_arcs_allowed(speed_learn: bool) -> Tuple[str, ...]:
    return ("drive",) if speed_learn else tuple(ARC_NAMES)


def menu_to_dict(menu: Menu) -> Dict:
    return {"sets": [{"arc": s.arc, "shots": s.shots, "interval_sec": s.interval_sec, "rest_sec": s.rest_sec,
                      "goal": s.goal} for s in menu.sets]}
