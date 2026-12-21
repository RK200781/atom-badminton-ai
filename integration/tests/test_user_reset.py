# -*- coding: utf-8 -*-
"""利用者の切り替え(U キー・ボタン)のテスト。"""

import collections
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

import auto_main  # noqa: E402
import ballistics  # noqa: E402
import config  # noqa: E402
from coach import Coach  # noqa: E402
from form import FormFrame, FormTracker  # noqa: E402
from practice_plan import MenuPlanner  # noqa: E402
from rally_result import HIT, UNKNOWN, RallyJudge  # noqa: E402
from swing import SwingMatch  # noqa: E402
from test_voice_live import FakeLive, FakePlayer  # noqa: E402
from user_reset import UserReset  # noqa: E402
from voice.assistant import VoiceAssistant  # noqa: E402

U = ord(config.USER_KEY)


class FakeController:
    def __init__(self, n):
        self.shots = [SimpleNamespace(shot_id=i, arc=ballistics.ARC_LOW) for i in range(1, n + 1)]
        self.shot_log = SimpleNamespace(session_shots=lambda: list(self.shots))
        self.menu_interval_sec = 8.0
        self.disabled = []

    def disable(self, why):
        self.disabled.append(why)


def swing(t):
    return SimpleNamespace(peak_t=t, peak_gyro_dps=1500.0)


class KeyTest(unittest.TestCase):
    def test_needs_two_presses(self):
        u = UserReset()
        self.assertFalse(auto_main.handle_user_key(u, U, False, 10.0))
        self.assertTrue(u.armed(11.0))
        self.assertFalse(auto_main.handle_user_key(u, ord("j"), False, 11.0))
        self.assertTrue(auto_main.handle_user_key(u, -1, True, 12.0))
        self.assertFalse(u.armed(12.1))

    def test_late_second_press_only_arms_again(self):
        u = UserReset()
        auto_main.handle_user_key(u, U, False, 10.0)
        self.assertFalse(auto_main.handle_user_key(u, U, False, 10.1 + config.USER_RESET_CONFIRM_SEC))

    def test_button(self):
        s = auto_main.AutoScreen()
        x0, y0, _, _ = s.USER_BUTTON
        s.on_mouse(cv2.EVENT_LBUTTONDOWN, x0 + 5, y0 + 5)
        self.assertTrue(s.user_clicked)
        self.assertFalse(s.racket_clicked)


class SwitchTest(unittest.TestCase):
    def test_clears_previous_user_and_ignores_late_results(self):
        c = FakeController(2)
        rally = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
        coach, form = Coach(), FormTracker(lambda a, b: [FormFrame(a + k * .01, {"肘": 90.0}) for k in range(20)])
        dps = collections.deque([1500.0])
        user = UserReset()
        build = auto_main.make_summary_fn(c, lambda: rally, dps, lambda: form, user.is_current)
        planner = MenuPlanner(None, build)
        planner.request(1.0)
        planner.accept()
        planner.advice = ("決まり", "前の人")
        for sid, t in ((1, 10.0), (2, 20.0)):
            rally.on_event("発射", sid, "", t)
        rally.set_human(1, HIT)
        coach.on_rally(HIT, 11.0)
        form.add_swing(swing(22.0))                 # 前の人の最後のスイング(まとめ待ち)
        rally.add_match(SwingMatch(2, 20.0, swing(22.0), 1, ""), 22.1)
        self.assertEqual((build().shots, build().counts[HIT]), (2, 1))

        auto_main.switch_user(user, c, 22.2, rally, coach, form, planner, None, dps)
        self.assertEqual(len(c.disabled), 1)
        self.assertIsNone(c.menu_interval_sec)
        self.assertEqual((user.number, user.after_shot), (2, 2))
        self.assertIsNone(planner.runner)
        self.assertIsNone(planner.advice)
        self.assertEqual((coach.streak, coach.best_streak, coach._pending), (0, 0, []))
        self.assertEqual([r.shot_id for r in rally.poll(30.0)], [2])    # 記録のために判定は出すが、数えない
        self.assertEqual(len(form.poll(30.0)), 1)
        self.assertEqual((form.records, form.last), ([], None))
        self.assertEqual(sum(rally.counts().values()), 0)
        self.assertIsNone(rally.latest_shot())      # J/K/L で前の人の球を直さない
        s = build()
        self.assertEqual((s.shots, s.swing_dps_median, s.best_streak), (0, None, 0))

        c.shots.append(SimpleNamespace(shot_id=3, arc=ballistics.ARC_LOW))
        rally.on_event("発射", 3, "", 40.0)
        rally.add_match(SwingMatch(3, 40.0, swing(42.0), 1, ""), 42.1)
        rally.poll(50.0)
        self.assertEqual(rally.final(3), UNKNOWN)
        self.assertEqual((build().shots, build().counts[UNKNOWN]), (1, 1))

    def test_one_failure_does_not_stop_the_rest(self):
        c, coach = FakeController(0), Coach()
        coach.streak = 3
        auto_main.switch_user(UserReset(), c, 1.0, rally=SimpleNamespace(), coach=coach)
        self.assertEqual(coach.streak, 0)


class ConversationTest(unittest.TestCase):
    def test_switch_announces_after_clearing(self):
        done = []
        voice = SimpleNamespace(new_conversation=lambda why: done.append("消す"), announce=done.append)
        auto_main.switch_user(UserReset(), FakeController(0), 1.0, voice=voice)
        self.assertEqual(done, ["消す", "次のかたに切り替えました。"])

    def test_announce_uses_announcer_and_is_optional(self):
        said = []
        VoiceAssistant(SimpleNamespace(), announcer=SimpleNamespace(say=said.append)).announce("あ")
        VoiceAssistant(SimpleNamespace()).announce("い")
        self.assertEqual(said, ["あ"])

    def test_assistant_forgets(self):
        live, player = FakeLive(), FakePlayer()
        called = []
        live.new_conversation = called.append
        a = VoiceAssistant(SimpleNamespace(), live=live, player=player)
        a.last_heard = a.last_reply = "前の人"
        a._notice_replies = [("アドバイス", "前の人")]
        a.recent_log.append((0, "返事", "前の人"))
        a.new_conversation("切り替え")
        self.assertEqual(called, ["切り替え"])
        self.assertEqual((a.last_heard, a.last_reply, a.take_notice_replies()), ("", "", []))
        self.assertFalse(any("前の人" in x for _, _, x in a.recent_log))
        self.assertEqual(player.cleared, 1)


if __name__ == "__main__":
    unittest.main()
