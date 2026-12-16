# -*- coding: utf-8 -*-
"""声かけ(coach.py)と、auto_main の step_coach のテスト。通信・時計は使わない。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coach import HIT, KIND_REFILL, KIND_RESULT, NO_SWING, SWING_MISS, UNKNOWN, Coach  # noqa: E402
from voice import settings  # noqa: E402
from voice.commands import NONE, classify  # noqa: E402


def make(**kw):
    base = dict(min_interval_sec=4.0, max_age_sec=2.0, streaks=(3, 5, 10), batch_shots=1,
                refill_after_sec=4.0, refill_repeat_sec=60.0)
    base.update(kw)
    return Coach(**base)


class CoachTest(unittest.TestCase):
    def test_hit_and_miss_are_notified(self):
        c = make()
        c.on_rally(HIT, 10.0)
        n = c.next_notice(10.1, True)
        self.assertEqual((n.kind, n.text), (KIND_RESULT, "[システム通知] 結果=打ち返し成功"))
        c.on_rally(SWING_MISS, 20.0)
        self.assertEqual(c.next_notice(20.1, True).text, "[システム通知] 結果=空振り")

    def test_no_swing_and_unknown_are_silent(self):
        c = make()
        c.on_rally(NO_SWING, 10.0)
        c.on_rally(UNKNOWN, 11.0)
        self.assertIsNone(c.next_notice(11.1, True))

    def test_streak_milestones(self):
        c = make(min_interval_sec=0.0)
        texts = []
        for i in range(12):
            c.on_rally(HIT, float(i))
            texts.append(c.next_notice(i + 0.1, True).text)
        self.assertTrue(texts[2].endswith("連続=3"))
        self.assertTrue(texts[4].endswith("連続=5"))
        self.assertTrue(texts[9].endswith("連続=10"))
        self.assertNotIn("連続", texts[3])
        self.assertEqual(c.best_streak, 12)
        c.on_rally(UNKNOWN, 20.0)                   # unknown は連続を変えない
        self.assertEqual(c.streak, 12)
        c.on_rally(NO_SWING, 21.0)                  # 振らなかったら連続は切れる
        self.assertEqual(c.streak, 0)

    def test_min_interval(self):
        c = make()
        c.on_rally(HIT, 10.0)
        self.assertIsNotNone(c.next_notice(10.0, True))
        c.on_rally(HIT, 11.0)
        self.assertIsNone(c.next_notice(11.0, True))        # 4 秒空いていない
        self.assertIsNone(c.next_notice(13.5, True))        # 待っている間に古くなった → 捨てる
        self.assertEqual(c.dropped, 1)

    def test_old_results_not_sent_later(self):
        """切断中(送れない間)の出来事を、後からまとめて送らない。"""
        c = make()
        c.on_rally(HIT, 10.0)
        c.on_rally(SWING_MISS, 10.5)
        self.assertIsNone(c.next_notice(11.0, False))
        self.assertIsNone(c.next_notice(13.0, True))
        self.assertEqual(c.sent, 0)

    def test_only_latest_result_kept(self):
        c = make()
        c.on_rally(HIT, 10.0)
        c.on_rally(SWING_MISS, 10.5)
        self.assertEqual(c.next_notice(10.6, True).text, "[システム通知] 結果=空振り")
        self.assertIsNone(c.next_notice(20.0, True))

    def test_sent_failed(self):
        c = make()
        c.on_rally(HIT, 10.0)
        n = c.next_notice(10.0, True)
        c.sent_failed(n)
        self.assertEqual((c.sent, c.dropped), (0, 1))

    def test_refill(self):
        c = make()
        c.on_feeder(False, True, 5.0)                       # まだ発射していない
        self.assertIsNone(c.next_notice(5.0, True))
        c.on_fire(10.0)
        c.on_feeder(False, True, 10.5)
        c.on_feeder(False, True, 13.0)
        self.assertIsNone(c.next_notice(13.0, True))        # 4 秒たっていない
        c.on_feeder(False, True, 14.6)
        n = c.next_notice(14.6, True)
        self.assertEqual((n.kind, n.text), (KIND_REFILL, "[システム通知] シャトル切れ=補充が必要"))
        c.on_feeder(False, True, 30.0)
        self.assertIsNone(c.next_notice(30.0, True))        # 補充されるまで長めに空ける
        c.on_feeder(False, True, 75.0)
        self.assertEqual(c.next_notice(75.0, True).kind, KIND_REFILL)
        c.on_feeder(True, True, 80.0)                       # 補充された
        c.on_fire(90.0)
        c.on_feeder(False, True, 91.0)
        c.on_feeder(False, True, 95.5)
        self.assertEqual(c.next_notice(95.5, True).kind, KIND_REFILL)

    def test_refill_waits_and_goes_first(self):
        """補充の知らせは、話している間は待つ(捨てない)。結果より先に送る。"""
        c = make()
        c.on_fire(10.0)
        c.on_feeder(False, True, 10.1)
        c.on_feeder(False, True, 14.5)
        self.assertIsNone(c.next_notice(14.5, False))
        c.on_rally(HIT, 20.0)
        self.assertEqual(c.next_notice(20.0, True).kind, KIND_REFILL)

    def test_refill_only_while_auto_firing(self):
        c = make()
        c.on_fire(10.0)
        c.on_feeder(False, False, 10.1)
        c.on_feeder(False, False, 20.0)
        self.assertIsNone(c.next_notice(20.0, True))
        c.on_feeder(None, True, 30.0)                       # 検知の情報が来ない
        self.assertIsNone(c.next_notice(30.0, True))

    def test_batch(self):
        c = make(batch_shots=3, min_interval_sec=0.0)
        c.on_rally(HIT, 10.0)
        c.on_rally(NO_SWING, 11.0)                          # まとめにも入れない
        c.on_rally(SWING_MISS, 12.0)
        self.assertIsNone(c.next_notice(12.0, True))
        c.on_rally(HIT, 13.0)
        self.assertEqual(c.next_notice(13.0, True).text, "[システム通知] 直近3球 打ち返し成功=2 空振り=1")

    def test_notices_never_classified_as_commands(self):
        """知らせの文を Whisper が拾っても、命令にならない。"""
        c = make(min_interval_sec=0.0)
        texts = []
        for r in (HIT, SWING_MISS):
            c.on_rally(r, 1.0)
            texts.append(c.next_notice(1.0, True).text)
        c.on_fire(2.0)
        c.on_feeder(False, True, 2.0)
        c.on_feeder(False, True, 9.0)
        texts.append(c.next_notice(9.0, True).text)
        for t in texts:
            self.assertTrue(t.startswith(settings.NOTICE_PREFIX))
            self.assertEqual(classify(t).kind, NONE, t)

    def test_system_prompt_rules(self):
        p = settings.GEMINI_LIVE_SYSTEM_PROMPT
        self.assertIn(settings.NOTICE_PREFIX, p)
        self.assertIn("start_launcher を呼ばないでください", p)
        self.assertIn("子ども扱いせず", p)


class FakeAssistant:
    def __init__(self, ok=True, allowed=True):
        self.ok, self.allowed = ok, allowed
        self.sent = []

    def can_notify(self, now, quiet):
        return self.allowed

    def send_notice(self, text, now):
        if self.ok:
            self.sent.append(text)
        return self.ok


class StepCoachTest(unittest.TestCase):
    def setUp(self):
        import auto_main
        self.am = auto_main

    def status(self, shuttle=True):
        return SimpleNamespace(shuttle=shuttle)

    def test_sends_only_while_auto_firing(self):
        c, a = make(), FakeAssistant()
        c.on_rally(HIT, 10.0)
        self.am.step_coach(c, a, SimpleNamespace(fire_enabled=False), self.status(), 10.1)
        self.assertEqual(a.sent, [])                      # 停止中は送らない
        c.on_rally(HIT, 20.0)
        self.am.step_coach(c, a, SimpleNamespace(fire_enabled=True), self.status(), 20.1)
        self.assertEqual(len(a.sent), 1)

    def test_failed_send_counted_as_dropped(self):
        c, a = make(), FakeAssistant(ok=False)
        c.on_rally(HIT, 10.0)
        self.am.step_coach(c, a, SimpleNamespace(fire_enabled=True), self.status(), 10.1)
        self.assertEqual((c.sent, c.dropped), (0, 1))

    def test_screen_line_and_flag(self):
        self.assertIn("使っていません", self.am.coach_screen_line(None)[0])
        self.assertIn("送った 0", self.am.coach_screen_line(make())[0])
        self.assertTrue(self.am.parse_args(["--no-coach"]).no_coach)


if __name__ == "__main__":
    unittest.main()
