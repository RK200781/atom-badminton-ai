# -*- coding: utf-8 -*-
"""window_layout.py(画面の大きさを変えられる・別のディスプレイへ動かせる・位置を覚える)のテスト。本物の画面は使わない。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
from window_layout import WINDOW_FLAGS, WindowLayout  # noqa: E402

FRAME = (8, 31)     # 枠の分:絵の部分は、moveWindow に渡した位置より右下にずれる(Windows のタイトルバーなど)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeGui:
    """moveWindow / resizeWindow を覚え、getWindowImageRect は枠の分ずらして返す。人がマウスで動かすのは drag()。"""

    def __init__(self):
        self.flags, self.rects, self.visible, self.calls = {}, {}, {}, []

    def namedWindow(self, name, flags):
        self.flags[name] = flags
        self.rects.setdefault(name, [0, 0, 100, 100])
        self.visible[name] = 1.0

    def moveWindow(self, name, x, y):
        self.calls.append(("move", name, x, y))
        self.rects[name][0:2] = [x, y]

    def resizeWindow(self, name, w, h):
        self.calls.append(("resize", name, w, h))
        self.rects[name][2:4] = [w, h]

    def drag(self, name, x, y, w=None, h=None):
        r = self.rects[name]
        self.rects[name] = [x, y, w or r[2], h or r[3]]

    def getWindowImageRect(self, name):
        x, y, w, h = self.rects[name]
        return (x + FRAME[0], y + FRAME[1], w, h)

    def getWindowProperty(self, name, prop):
        return self.visible.get(name, -1.0)


class WindowLayoutTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "logs" / "window_layout.json"

    def layout(self, gui, **kw):
        clock = Clock()
        lay = WindowLayout("auto_main", path=self.path, gui=gui, clock=clock, **kw)
        lay.test_clock = clock
        return lay

    def run_and_save(self, lay, gui, moves):
        lay.open("Launcher Control", (0, 0), (960, 1060))
        lay.open("Camera", (970, 0), (854, 480))
        lay.test_clock.t += 2.0
        lay.track()                                   # 開いた直後:枠の分を測る
        for name, rect in moves.items():
            gui.drag(name, *rect)
        lay.test_clock.t += 1.0
        lay.track()
        lay.save()

    def test_windows_are_resizable(self):
        gui = FakeGui()
        lay = self.layout(gui)
        lay.open("Camera", (970, 0), (854, 480))
        self.assertEqual(gui.flags["Camera"], WINDOW_FLAGS)
        self.assertFalse(WINDOW_FLAGS & cv2.WINDOW_AUTOSIZE)    # AUTOSIZE ではない(マウスで大きさを変えられる)
        self.assertIn(("resize", "Camera", 854, 480), gui.calls)
        self.assertIn(("move", "Camera", 970, 0), gui.calls)

    def test_remembers_moved_window_on_other_display_without_drift(self):
        gui = FakeGui()
        self.run_and_save(self.layout(gui), gui, {"Camera": (2100, 50, 1280, 720)})   # 右のディスプレイへ・大きく
        for _ in range(3):                            # 何度起動し直しても同じ所(枠の分ずれていかない)
            gui2 = FakeGui()
            lay2 = self.layout(gui2)
            self.run_and_save(lay2, gui2, {})
            self.assertIn(("move", "Camera", 2100, 50), gui2.calls)
            self.assertIn(("resize", "Camera", 1280, 720), gui2.calls)
            self.assertIn(("move", "Launcher Control", 0, 0), gui2.calls)

    def test_off_screen_or_reset_uses_default(self):
        gui = FakeGui()
        self.run_and_save(self.layout(gui), gui, {"Camera": (2100, 50, 1280, 720)})
        gui2 = FakeGui()
        self.layout(gui2, on_screen=lambda x, y: x < 1920).open("Camera", (970, 0), (854, 480))  # 右のディスプレイを外した
        self.assertIn(("move", "Camera", 970, 0), gui2.calls)
        gui3 = FakeGui()
        self.layout(gui3, use_saved=False).open("Camera", (970, 0), (854, 480))   # --reset-windows
        self.assertIn(("move", "Camera", 970, 0), gui3.calls)

    def test_programs_are_separate_and_bad_file_is_ignored(self):
        gui = FakeGui()
        self.run_and_save(self.layout(gui), gui, {"Launcher Control": (100, 100, 700, 800)})
        gui2 = FakeGui()
        WindowLayout("main", path=self.path, gui=gui2).open("Launcher Control", (0, 0), (960, 760))
        self.assertIn(("move", "Launcher Control", 0, 0), gui2.calls)          # 手動版は手動版の位置
        self.assertIn("auto_main", json.loads(self.path.read_text(encoding="utf-8")))
        self.path.write_text("{壊れた", encoding="utf-8")
        gui3 = FakeGui()
        self.layout(gui3).open("Camera", (970, 0), (854, 480))
        self.assertIn(("move", "Camera", 970, 0), gui3.calls)

    def test_minimized_or_closed_keeps_last_place(self):
        gui = FakeGui()
        lay = self.layout(gui)
        self.run_and_save(lay, gui, {"Camera": (300, 200, 640, 360)})
        gui.drag("Camera", -32000, -32000, 160, 28)    # 最小化(Windows)
        gui.visible["Launcher Control"] = -1.0          # 閉じた
        lay.track(force=True)
        lay.save()
        saved = json.loads(self.path.read_text(encoding="utf-8"))["auto_main"]
        self.assertEqual(saved["Camera"], [300, 200, 640, 360])
        self.assertEqual(saved["Launcher Control"], [0, 0, 960, 1060])

    def test_errors_do_not_raise(self):
        class Broken(FakeGui):
            def getWindowImageRect(self, name):
                raise cv2.error("no window")
        gui = Broken()
        lay = WindowLayout("auto_main", path=Path("/proc/forbidden/x.json"), gui=gui)
        lay.open("Camera", (970, 0), (854, 480))
        lay.track(force=True)
        lay.save()                                     # 書けなくても例外を出さない

    def test_gemini_window_opens_through_layout(self):
        import gemini_window as gw
        gui = FakeGui()
        lay = self.layout(gui)
        win = gw.GeminiLiveWindow(gui=gui, layout=lay)
        gui.imshow = lambda name, img: None
        win.update(gw.live_view(None))
        self.assertTrue(win.enabled, win.stop_reason)
        self.assertEqual(gui.flags["Gemini Live"], WINDOW_FLAGS)
        self.assertIn("Gemini Live", lay.current)


if __name__ == "__main__":
    unittest.main()
