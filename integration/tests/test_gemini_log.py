# -*- coding: utf-8 -*-
"""Gemini Live の状態ウィンドウに出す会話のログ(voice/assistant.py の recent_log、gemini_window.py)のテスト。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gemini_window as gw  # noqa: E402
import test_voice_ptt as ptt  # noqa: E402   (クラスを名前で読み込むと、そのテストがここでも走ってしまう)
from voice.assistant import LOG_HEARD, LOG_REPLY  # noqa: E402
from voice.live import HEARD, REPLY, TURN_DONE, LiveEvent  # noqa: E402


class GeminiLogTest(unittest.TestCase):
    make = ptt.AssistantPttTest.make
    hear = ptt.AssistantPttTest.hear

    def conversation(self):
        a = self.make()
        self.now = 2.0
        self.hear(a, ptt.said("どうぞ", end=1.0))
        self.now = 4.0
        self.hear(a, ptt.said("メニューを作って", end=3.0))
        talking = a.status()
        self.now = 6.0
        self.hear(a, ptt.said("どうぞ", end=5.0))
        for kind, text in ((HEARD, "メニューを作って"), (REPLY, ""), (REPLY, "はい、作りますね"), (TURN_DONE, "")):
            self.live.queue.append(LiveEvent(kind=kind, time=self.now, text=text))
        a.poll()
        return a, talking

    def test_log_has_what_player_needs(self):
        a, talking = self.conversation()
        self.assertTrue(talking.ptt_open)
        self.assertIn("メニュー", talking.ptt_heard)          # 話しかけ中に、PC が聞き取った文
        self.assertNotIn("どうぞ", talking.ptt_heard)
        kinds = [k for _, k, _ in a.status().recent_log]
        self.assertIn("接続", kinds)
        self.assertIn("合図", kinds)                          # 話しかけ始め・終わり
        log = [(k, x) for _, k, x in a.status().recent_log]
        self.assertIn((LOG_HEARD, "メニューを作って"), log)
        self.assertIn((LOG_REPLY, "はい、作りますね"), log)
        self.assertNotIn("会話", kinds)                       # 会話は「あなた」「Gemini」の 2 行に分ける

    def test_internal_notices_are_hidden(self):
        a, _ = self.conversation()
        a.send_notice("[装置] 打ち返し 3・空振り 1", self.now)
        kinds = [k for _, k, _ in a.status().recent_log]
        self.assertNotIn("知らせ", kinds)
        self.assertNotIn("返事まで", kinds)
        self.assertFalse(any("打ち返し 3" in x for _, _, x in a.status().recent_log))

    def test_log_is_bounded(self):
        a = self.make()
        for i in range(200):
            a._log("接続", f"{i}")
        self.assertLessEqual(len(a.status().recent_log), 40)
        self.assertEqual(a.status().recent_log[-1][2], "199")

    def test_window_view_and_render(self):
        a, talking = self.conversation()
        v = gw.live_view(talking)
        self.assertTrue(v.talking)
        self.assertEqual((v.title, v.color), ("話してください", gw.BLUE))   # 「どうぞ」の後は大きく「話してください」
        self.assertIn("話し終わったら「どうぞ」", v.detail)
        self.assertIn("秒で自動で終わり", v.detail)
        self.assertIn("メニュー", v.detail2)                  # 聞こえた文
        img = gw.GeminiLiveWindow(gui=None).render(v)
        self.assertEqual(tuple(int(c) for c in img[60, 550]), gw.PAINT[gw.BLUE][0])
        v = gw.live_view(a.status())
        self.assertFalse(v.talking)
        self.assertEqual((v.title, v.color), ("接続済み", gw.GREEN))      # 閉じたら元に戻る
        self.assertIn("「どうぞ」→ 話す →「どうぞ」", v.detail)        # つながっていれば話しかけ方を出す
        texts = [gw.log_line(e)[0] for e in v.log]
        self.assertTrue(any("あなた「メニューを作って」" in t for t in texts))
        self.assertTrue(any("Gemini「はい、作りますね」" in t for t in texts))
        win = gw.GeminiLiveWindow(gui=None)
        img = win.render(v)
        self.assertEqual(img.shape, (win.height, win.width, 3))
        self.assertEqual(tuple(int(c) for c in img[win.height - 3, win.width - 3]), gw.LOG_BG)   # 下はログの欄
        long = gw.LiveView("接続済み", "", gw.GREEN, [(0.0, LOG_HEARD, "長い" * 200)] * 50)
        win.render(long)                                      # 長い・多いログでも止まらない

    def test_api_key_hidden_in_log(self):
        key = "AIzaSyA1234567890abcdefghijklmnopqrstu"
        st = type("S", (), {})()
        st.live = type("L", (), {"state": "停止", "error": ""})()
        st.reason, st.recent_log = "", [(0.0, "切断", f"認証エラー {key}")]
        v = gw.live_view(st)
        self.assertNotIn(key, gw.log_line(v.log[0])[0])


if __name__ == "__main__":
    unittest.main()
