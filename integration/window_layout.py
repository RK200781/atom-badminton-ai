# -*- coding: utf-8 -*-
"""
画面(OpenCV のウィンドウ)の大きさと位置:マウスで大きさを変えられ、別のディスプレイへも動かせる。
終了するときの位置と大きさを覚えておき、次に起動したときに同じ所に開く(デュアルモニター用)。

- ウィンドウは WINDOW_NORMAL | WINDOW_KEEPRATIO で開く。大きさを変えると、中の絵(文字も)が縦横比のまま拡大・縮小する。
- 覚えた位置は PC ごとに logs/window_layout.json(Git の管理外)。プログラム(main / auto_main)ごとに分けて覚える。
- 覚えた位置が、今つながっているどのディスプレイにも入っていなければ(モニターを外したときなど)、最初の位置に開く。
- --reset-windows で、覚えた位置を使わずに最初の位置に開く(終わるときには、また覚える)。
- 覚える・読む・測るのに失敗しても、発射機の操作は止めない(ログに出して、最初の位置を使う)。

OpenCV の moveWindow は「ウィンドウの枠」の位置、getWindowImageRect は「絵の部分」の位置を扱うので、
開いた直後に一度その差を測り、覚えるときは moveWindow / resizeWindow に渡す値に直して保存する(起動のたびにずれていかないように)。
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2

import config

log = logging.getLogger("launcher.windows")

WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
MIN_SIZE = 120          # これより小さい大きさは覚えない(最小化・閉じかけ)
TRACK_INTERVAL_SEC = 0.5


def point_on_screen(x: int, y: int) -> bool:
    """画面の座標 (x, y) が、つながっているどれかのディスプレイの中か。Windows 以外は分からないので True。"""
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.MonitorFromPoint.restype = wintypes.HMONITOR
        user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        return bool(user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), 0))   # 0 = MONITOR_DEFAULTTONULL
    except Exception:
        return True


def load_layout(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as e:
        log.warning("画面の位置の記録(%s)を読めませんでした: %s(最初の位置に開きます)", path, e)
        return {}


def _valid_rect(r) -> bool:
    return (isinstance(r, (list, tuple)) and len(r) == 4 and all(isinstance(v, (int, float)) for v in r)
            and r[2] >= MIN_SIZE and r[3] >= MIN_SIZE)


class WindowLayout:
    """program:"main" / "auto_main"(同じ名前のウィンドウでも、プログラムごとに覚える)。"""

    def __init__(self, program: str, path: Path = None, use_saved: bool = True, gui=cv2,
                 on_screen=point_on_screen, clock=time.monotonic):
        self.program = program
        self.path = Path(path) if path is not None else Path(config.WINDOW_LAYOUT_FILE)
        self.gui = gui
        self.on_screen = on_screen
        self._clock = clock
        self._all = load_layout(self.path)
        saved = self._all.get(program, {}) if use_saved else {}
        self.saved = {k: v for k, v in saved.items() if _valid_rect(v)} if isinstance(saved, dict) else {}
        self.current = {}       # 名前 → [x, y, 幅, 高さ](moveWindow / resizeWindow に渡す値)
        self._opened = {}       # 名前 → (開いた位置, 大きさ)
        self._offset = {}       # 名前 → 絵の部分と、渡した値の差 (dx, dy, dw, dh)
        self._next_track = 0.0

    def open(self, name: str, position, size) -> None:
        """ウィンドウを開く(大きさを変えられる)。覚えた位置があり、ディスプレイの中ならそこに開く。"""
        pos, sz = (int(position[0]), int(position[1])), (int(size[0]), int(size[1]))
        rect = self.saved.get(name)
        if rect is not None:
            x, y, w, h = (int(v) for v in rect)
            if self.on_screen(x + 40, y + 20):
                pos, sz = (x, y), (w, h)
            else:
                log.info("「%s」の覚えた位置 (%d, %d) は、今つながっているディスプレイの外なので、最初の位置に開きます。",
                         name, x, y)
        self.gui.namedWindow(name, WINDOW_FLAGS)
        self.gui.resizeWindow(name, *sz)
        self.gui.moveWindow(name, *pos)
        self._opened[name] = (pos, sz)
        self.current[name] = [pos[0], pos[1], sz[0], sz[1]]
        self._next_track = max(self._next_track, self._clock() + 1.0)   # 置き終わってから測る

    def track(self, force: bool = False) -> None:
        """今の位置と大きさを読んでおく(UI の周期ごとに呼んでよい。0.5 秒ごとにだけ読む)。閉じたウィンドウは前の値のまま。"""
        now = self._clock()
        if not force and now < self._next_track:
            return
        self._next_track = now + TRACK_INTERVAL_SEC
        for name, (pos, sz) in self._opened.items():
            try:
                if self.gui.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                    continue
                x, y, w, h = (int(v) for v in self.gui.getWindowImageRect(name))
            except Exception:
                continue
            if w < MIN_SIZE or h < MIN_SIZE or x < -10000 or y < -10000:   # 最小化している
                continue
            off = self._offset.get(name)
            if off is None:     # 開いた直後:渡した値と、絵の部分の差を測る
                off = self._offset[name] = (x - pos[0], y - pos[1], w - sz[0], h - sz[1])
            self.current[name] = [x - off[0], y - off[1], w - off[2], h - off[3]]

    def save(self) -> None:
        """今の位置と大きさを記録する(終了するとき)。失敗してもログに出すだけ。画面を開く前に終わったときは書かない。"""
        if not self._opened:
            return
        try:
            self.track(force=True)
            mine = dict(self.saved)
            mine.update({k: v for k, v in self.current.items() if _valid_rect(v)})
            self._all[self.program] = mine
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._all, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning("画面の位置を記録できませんでした: %s(次は最初の位置に開きます)", e)
