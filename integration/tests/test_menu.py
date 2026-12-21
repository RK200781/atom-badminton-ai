# -*- coding: utf-8 -*-
"""練習メニュー・集計・アドバイス(段階6)のテスト。Gemini は偽物、時刻は引数で渡す。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ballistics  # noqa: E402
import config  # noqa: E402
from menu import (DONE, RESTING, SOURCE_GEMINI, SOURCE_RULE, MenuRunner, menu_arcs_allowed,  # noqa: E402
                  rule_menu, validate_menu)
from practice_plan import TAG_ADVICE, MenuPlanner  # noqa: E402
from form import FormOverview  # noqa: E402
from summary import PracticeSummary, rule_advice, summarize  # noqa: E402
from voice.commands import NONE, classify  # noqa: E402
from voice.live import TOOL_MENU, TOOL_MENU_ACCEPT, TOOL_MENU_CANCEL, TOOL_SUMMARY, ToolCall  # noqa: E402

BASE = config.AUTO_FIRE_INTERVAL_SEC


def good_set(**kw):
    s = {"arc": "drive", "shots": 10, "interval_sec": BASE + 2, "rest_sec": 60, "goal": "前で取る"}
    s.update(kw)
    return s


class ValidateTest(unittest.TestCase):
    def test_good_menu(self):
        m, err = validate_menu({"sets": [good_set(), good_set(arc="lob", shots=5.0, goal="")]})
        self.assertEqual(err, [])
        self.assertEqual(m.source, SOURCE_GEMINI)
        self.assertEqual((m.sets[1].arc, m.sets[1].shots), ("lob", 5))
        self.assertIn("ドライブ 10 球", m.describe())

    def test_out_of_range(self):
        for bad, word in ((good_set(shots=4), "球数"), (good_set(shots=21), "球数"),
                          (good_set(interval_sec=BASE - 1), "間隔"), (good_set(interval_sec=15.5), "間隔"),
                          (good_set(rest_sec=29), "休憩"), (good_set(rest_sec=181), "休憩"),
                          (good_set(goal="あ" * 31), "ねらい"), (good_set(arc="smash"), "弾道")):
            with self.subTest(bad=bad):
                m, err = validate_menu({"sets": [bad]})
                self.assertIsNone(m)
                self.assertTrue(any(word in e for e in err), err)

    def test_extra_items_rejected(self):
        m, err = validate_menu({"sets": [good_set(speed=5)]})
        self.assertIsNone(m)
        self.assertIn("強さ・角度・狙う位置は決められません", err[0])
        m, err = validate_menu({"sets": [good_set()], "pitch": 10})
        self.assertIsNone(m)
        self.assertIn("pitch", err[0])

    def test_wrong_types(self):
        for bad in (good_set(shots="10"), good_set(shots=10.5), good_set(shots=True),
                    good_set(interval_sec="7"), good_set(rest_sec=None), good_set(goal=5)):
            with self.subTest(bad=bad):
                self.assertIsNone(validate_menu({"sets": [bad]})[0])
        for args in (None, [], "x", {"sets": []}, {"sets": "x"}, {"sets": [1]}, {"sets": [{"arc": "drive"}]}):
            with self.subTest(args=args):
                m, err = validate_menu(args)
                self.assertIsNone(m)
                self.assertTrue(err)

    def test_too_many_sets(self):
        m, err = validate_menu({"sets": [good_set()] * (config.MENU_MAX_SETS + 1)})
        self.assertIsNone(m)
        self.assertIn(f"{config.MENU_MAX_SETS} つまで", err[0])

    def test_speed_learn_allows_drive_only(self):
        arcs = menu_arcs_allowed(True)
        self.assertEqual(arcs, ("drive",))
        self.assertIsNone(validate_menu({"sets": [good_set(arc="lob")]}, arcs)[0])
        self.assertEqual([s.arc for s in rule_menu(None, arcs).sets], ["drive"])


def make_summary(hits=0, misses=0, arcs=None):
    shots, results = [], {}
    arcs = arcs or {}
    sid = 0
    for r, n in (("hit", hits), ("swing_miss", misses)):
        for _ in range(n):
            sid += 1
            shots.append((sid, arcs.get(r, ballistics.ARC_LOW)))
            results[sid] = r
    return summarize(shots, results)


class SummaryTest(unittest.TestCase):
    def test_counts_and_rates(self):
        shots = [(1, ballistics.ARC_LOW), (2, ballistics.ARC_LOW), (3, ballistics.ARC_HIGH), (4, ballistics.ARC_HIGH),
                 (5, ballistics.ARC_LOW), (6, ballistics.ARC_LOW)]
        results = {1: "hit", 2: "hit", 3: "swing_miss", 4: "unknown", 5: "no_swing", 6: "hit"}
        s = summarize(shots, results, [1200.0, 1400.0, 1300.0], ["肘: …(目安)"])
        self.assertEqual(s.shots, 6)
        self.assertEqual(s.counts, {"hit": 3, "swing_miss": 1, "no_swing": 1, "unknown": 1})
        self.assertEqual(s.by_arc, {"drive": (3, 4), "lob": (0, 1)})
        self.assertEqual(s.best_streak, 2)
        self.assertEqual(s.swing_dps_median, 1300.0)
        self.assertAlmostEqual(s.success_rate(), 3 / 5)
        body = s.notice_body()
        self.assertIn("発射=6 打ち返し=3 空振り=1 振らず=1 判定できず=1", body)
        self.assertIn("ドライブ成功率=75%(4球)", body)
        self.assertIn("スイング角速度の中央値=1300deg/s", body)
        self.assertEqual(classify(body).kind, NONE)

    def test_zero_and_all_unknown(self):
        s = summarize([], {})
        self.assertEqual((s.shots, s.success_rate()), (0, None))
        self.assertIn("発射=0", s.notice_body())
        self.assertEqual(rule_advice(s), "まだ発射していません。")
        s = summarize([(i, ballistics.ARC_LOW) for i in range(1, 9)], {})
        self.assertEqual(s.counts["unknown"], 8)
        self.assertIsNone(s.success_rate())
        self.assertIn("判定できた球が少ない", rule_advice(s))
        self.assertEqual(rule_menu(s).note, "ふつう")

    def test_advice_does_not_read_unknown_as_no_miss(self):
        """2026-12-21:11 球すべて判定できずなのに「空振りがなく、しっかり振れていますね」と言われた。"""
        shots = [(i, ballistics.ARC_LOW) for i in range(1, 12)]
        s = summarize(shots, {}, form=FormOverview(11, ["肘=120度(110〜130)"], [("肘が違う", "同じ構えに戻る")]))
        text = s.advice_request()
        self.assertNotIn("空振り=", text)
        self.assertIn("打ち返せたかどうか=不明", text)
        self.assertIn("話題にしない", text)
        self.assertIn("肘が違う", text)                    # 打てたかが分からなくても、フォームは話せる
        self.assertIn("気づきを 1 つ選び", text)
        self.assertIn("同じ構えに戻る", rule_advice(s))
        self.assertEqual(classify(text).kind, NONE)
        s = summarize(shots, {i: "hit" for i in range(1, 9)})
        self.assertIn("結果の分かった球=8", s.advice_request())
        self.assertNotIn("話題にしない", s.advice_request())
        self.assertIn("材料がない", s.advice_request())     # フォームを測っていない

    def test_rule_advice(self):
        s = summarize([(i, ballistics.ARC_LOW if i <= 5 else ballistics.ARC_HIGH) for i in range(1, 11)],
                      {i: "hit" if i <= 5 else "swing_miss" for i in range(1, 11)})
        self.assertIn("次はロブを多めに", rule_advice(s))


class RuleMenuTest(unittest.TestCase):
    def test_by_success_rate(self):
        default = rule_menu(None)
        self.assertEqual([s.arc for s in default.sets], ["drive", "lob"])
        high, low = rule_menu(make_summary(9, 1)), rule_menu(make_summary(2, 8))
        self.assertLess(high.sets[0].interval_sec, default.sets[0].interval_sec)
        self.assertGreater(low.sets[0].interval_sec, default.sets[0].interval_sec)
        self.assertLess(low.sets[0].shots, default.sets[0].shots)
        for m in (default, high, low):
            self.assertEqual(m.source, SOURCE_RULE)
            for s in m.sets:          # 決まりで作ったメニューも、検査に通る範囲
                self.assertIsNotNone(validate_menu({"sets": [{"arc": s.arc, "shots": s.shots,
                                                              "interval_sec": s.interval_sec,
                                                              "rest_sec": s.rest_sec, "goal": s.goal}]})[0])

    def test_weaker_arc_first(self):
        s = make_summary(6, 6, {"hit": ballistics.ARC_LOW, "swing_miss": ballistics.ARC_HIGH})
        self.assertEqual([x.arc for x in rule_menu(s).sets], ["lob", "drive"])


class RunnerTest(unittest.TestCase):
    def menu(self):
        return validate_menu({"sets": [good_set(shots=5, rest_sec=30), good_set(arc="lob", shots=5)]})[0]

    def test_stops_at_shot_count_then_next_set(self):
        r = MenuRunner(self.menu())
        self.assertEqual(r.arc(), ballistics.ARC_LOW)
        self.assertGreaterEqual(r.interval_sec(), BASE)
        for i in range(4):
            r.on_fire(float(i))
            self.assertIsNone(r.take_stop())
        r.on_fire(4.0)
        self.assertIn("1 セット目の球数(5 球)に達しました", r.take_stop())
        self.assertIsNone(r.take_stop())                     # 1 回だけ
        self.assertEqual(r.p.state, RESTING)
        self.assertEqual(r.arc(), ballistics.ARC_HIGH)        # 次のセットの設定(始めるのは人)
        self.assertIn("休憩 あと 30 秒", r.describe(4.0))
        for i in range(5):
            r.on_fire(40.0 + i)
        self.assertIn("2 セット目", r.take_stop())
        self.assertEqual(r.p.state, DONE)
        self.assertIsNone(r.interval_sec())
        r.on_fire(60.0)
        self.assertIsNone(r.take_stop())


class FakeLive:
    def __init__(self):
        self.connected = True


class FakeAssistant:
    def __init__(self, ok=True):
        self.uses_gemini = True
        self.ok = ok
        self.live = FakeLive()
        self.notices = []
        self.answers = []
        self.answer_tags = []
        self.replies = []

    def can_notify(self, now, quiet):
        return self.ok and self.live.connected

    def send_notice(self, text, now, tag="", reply=True):
        self.notices.append((text, tag, reply))
        return self.ok

    def answer_tool(self, call, accepted, detail, tag=""):
        self.answers.append((accepted, detail))
        self.answer_tags.append(tag)
        return True

    def take_notice_replies(self):
        items, self.replies = self.replies, []
        return items


def call(args):
    return ToolCall("c1", TOOL_MENU, "menu", 0.0, 1, args)


class PlannerTest(unittest.TestCase):
    def make(self, assistant=None, summary=None):
        self.records = []
        return MenuPlanner(assistant, (lambda: summary or make_summary(3, 1)),
                           record=lambda k, t: self.records.append((k, t)), timeout_sec=20.0, retries=1)

    def test_without_gemini_uses_rule(self):
        p = self.make()
        p.request(0.0)
        self.assertEqual(p.proposal.source, SOURCE_RULE)
        self.assertIn("決まり", p.note)
        p.request_advice(0.0)
        self.assertEqual(p.advice[0], "決まり")

    def test_request_sends_numbers_then_asks(self):
        a = FakeAssistant()
        p = self.make(a)
        p.request(0.0)
        (material, _, r1), (ask, tag, r2) = a.notices
        self.assertFalse(r1)                                  # 集計は材料として(返事をさせない)
        self.assertIn("練習の集計 発射=4", material)
        self.assertTrue(r2)
        self.assertIn("propose_menu", ask)
        for t in (material, ask):
            self.assertTrue(t.startswith("[システム通知]"))
            self.assertEqual(classify(t).kind, NONE)
        self.assertIsNone(p.proposal)

    def test_valid_proposal_shown_not_started(self):
        a = FakeAssistant()
        p = self.make(a)
        p.request(0.0)
        p.on_menu_call(call({"sets": [good_set()]}), 3.0)
        self.assertEqual(p.proposal.source, SOURCE_GEMINI)
        self.assertTrue(a.answers[-1][0])
        self.assertIn("発射は始まりません", a.answers[-1][1])
        p.poll(100.0)                                          # 来たので、決まりには変わらない
        self.assertEqual(p.proposal.source, SOURCE_GEMINI)
        runner = p.accept()
        self.assertIsNotNone(runner)
        self.assertIsNone(p.proposal)
        self.assertIn("始めるのは F キーか「スタート」", p.note)

    def test_invalid_twice_falls_back(self):
        a = FakeAssistant()
        p = self.make(a)
        p.request(0.0)
        p.on_menu_call(call({"sets": [good_set(shots=50)]}), 1.0)
        self.assertFalse(a.answers[-1][0])
        self.assertIn("もう一度", a.answers[-1][1])
        self.assertIsNone(p.proposal)
        p.on_menu_call(call({"sets": [good_set(speed=3)]}), 2.0)
        self.assertFalse(a.answers[-1][0])
        self.assertEqual(p.proposal.source, SOURCE_RULE)
        self.assertIn("検査に通らなかった", p.note)
        self.assertTrue(any("受け付けなかった" in t for _, t in self.records))

    def test_no_reply_and_disconnect(self):
        a = FakeAssistant()
        p = self.make(a)
        p.request(0.0)
        p.poll(19.0)
        self.assertIsNone(p.proposal)
        p.poll(21.0)
        self.assertEqual(p.proposal.source, SOURCE_RULE)
        self.assertIn("提案が来なかった", p.note)
        a2 = FakeAssistant()
        p2 = self.make(a2)
        p2.request(0.0)
        a2.live.connected = False
        p2.poll(1.0)
        self.assertEqual(p2.proposal.source, SOURCE_RULE)
        self.assertIn("切れた", p2.note)

    def test_send_failure_uses_rule(self):
        p = self.make(FakeAssistant(ok=False))
        p.request(0.0)
        self.assertEqual(p.proposal.source, SOURCE_RULE)

    def test_spontaneous_call_accepted(self):
        """選手が声で頼み、P キーなしで propose_menu が来ても検査して出す。"""
        a = FakeAssistant()
        p = self.make(a)
        p.on_menu_call(call({"sets": [good_set()]}), 1.0)
        self.assertEqual(p.proposal.source, SOURCE_GEMINI)

    def test_advice(self):
        a = FakeAssistant()
        p = self.make(a)
        p.request_advice(0.0)
        text, tag, reply = a.notices[-1]
        self.assertEqual(tag, TAG_ADVICE)
        self.assertIn("3 文以内", text)
        self.assertIn("練習の集計", text)
        a.replies = [(TAG_ADVICE, "よく振れていました。次はロブも試しましょう。")]
        out = p.poll(5.0)
        self.assertEqual(out, [("アドバイス", "よく振れていました。次はロブも試しましょう。")])
        self.assertEqual(p.advice, ("Gemini", "よく振れていました。次はロブも試しましょう。"))
        self.assertTrue(any(k == "アドバイス" for k, _ in self.records))
        lines = p.screen_lines(5.0)
        self.assertTrue(any("アドバイス(Gemini)" in x for x in lines))

    def test_advice_asked_by_voice_gets_numbers(self):
        """選手が声でアドバイスを頼み、Gemini が get_practice_summary を呼んだら、E キーと同じ数字を返す。"""
        a = FakeAssistant()
        p = self.make(a)
        p.on_summary_call(ToolCall("s1", TOOL_SUMMARY, "summary", 0.0, 1), 1.0)
        accepted, detail = a.answers[-1]
        self.assertTrue(accepted)
        self.assertIn("練習の集計 発射=4", detail)
        self.assertIn("3 文以内", detail)
        self.assertEqual(a.answer_tags[-1], TAG_ADVICE)          # 返事をアドバイスとして画面に出す
        self.assertEqual(a.notices, [])                          # 知らせは送らない(関数の結果で返す)
        a.replies = [(TAG_ADVICE, "振らない球が多いので、まず振ってみましょう。")]
        p.poll(5.0)
        self.assertEqual(p.advice, ("Gemini", "振らない球が多いので、まず振ってみましょう。"))
        self.assertTrue(any("声で頼まれた" in t for k, t in self.records if k == "アドバイス"))

    def test_advice_asked_by_voice_with_zero_shots(self):
        a = FakeAssistant()
        p = self.make(a, PracticeSummary())
        p.on_summary_call(ToolCall("s1", TOOL_SUMMARY, "summary", 0.0, 1), 1.0)
        accepted, detail = a.answers[-1]
        self.assertTrue(accepted)
        self.assertIn("まだ発射していない", detail)
        self.assertNotIn("練習の集計", detail)

    def test_menu_asked_by_voice_gets_numbers_without_advice_tag(self):
        a = FakeAssistant()
        p = self.make(a)
        p.on_summary_call(ToolCall("s1", TOOL_SUMMARY, "summary", 0.0, 1, {"purpose": "menu"}), 1.0)
        accepted, detail = a.answers[-1]
        self.assertTrue(accepted)
        self.assertIn("練習の集計 発射=4", detail)
        self.assertIn("propose_menu", detail)
        self.assertEqual(a.answer_tags[-1], "")                  # メニューの相談はアドバイスとして残さない

    def test_proposal_answer_has_menu_for_reading_aloud(self):
        a = FakeAssistant()
        p = self.make(a)
        p.on_menu_call(call({"sets": [good_set()]}), 1.0)
        self.assertIn(p.proposal.describe(), a.answers[-1][1])  # Gemini が読み上げられるよう、内容を返す
        self.assertIn("accept_menu", a.answers[-1][1])
        self.assertTrue(any("それでお願い" in x for x in p.screen_lines(1.0)))   # つながっていれば声での選び方
        a.live.connected = False
        self.assertTrue(any("N キー" in x for x in p.screen_lines(1.0)))        # 切れていればキー(予備)

    def test_advice_with_zero_shots_uses_rule(self):
        a = FakeAssistant()
        p = self.make(a, PracticeSummary())
        p.request_advice(0.0)
        self.assertEqual(p.advice, ("決まり", "まだ発射していません。"))
        self.assertEqual(a.notices, [])

    def test_cancel(self):
        p = self.make()
        p.request(0.0)
        p.accept()
        p.cancel()
        self.assertIsNone(p.runner)
        self.assertIsNone(p.accept())


class FakeShotLog:
    def __init__(self):
        self.shots = []

    def session_shots(self):
        return list(self.shots)


class FakeController:
    def __init__(self):
        self.shot_log = FakeShotLog()
        self.menu_interval_sec = None
        self.arc = ballistics.ARC_LOW
        self.disabled = []
        self.enabled = 0

    def disable(self, why):
        self.disabled.append(why)

    def set_arc(self, arc):
        self.arc = arc
        return True

    def enable_auto(self, *a, **k):         # メニューから呼ばれてはいけない
        self.enabled += 1

    def fire(self):
        self.shot_log.shots.append(SimpleNamespace(shot_id=len(self.shot_log.shots) + 1, arc=self.arc))


class StepMenuTest(unittest.TestCase):
    def setUp(self):
        import auto_main
        self.am = auto_main

    def planner(self, sets):
        p = MenuPlanner(None, lambda: make_summary(1, 0))
        p.proposal = validate_menu({"sets": sets})[0]
        return p

    def test_auto_fire_off_at_shot_count_and_never_restarts(self):
        p, c = self.planner([good_set(shots=5), good_set(arc="lob", shots=5)]), FakeController()
        c.fire()                                              # メニューを選ぶ前の発射は数えない
        self.assertTrue(self.am.handle_menu_key(p, c, ord("n"), 0.0))
        self.assertEqual(c.menu_interval_sec, BASE + 2)
        for i in range(4):
            c.fire()
            self.am.step_menu(p, c, float(i))
        self.assertEqual(c.disabled, [])
        c.fire()
        self.am.step_menu(p, c, 5.0)
        self.assertEqual(len(c.disabled), 1)                  # 球数に達したら必ずオフ
        self.assertEqual(c.arc, ballistics.ARC_HIGH)          # 次のセットの弾道を入れる(始めない)
        for i in range(10):
            self.am.step_menu(p, c, 6.0 + i)
        self.assertEqual(len(c.disabled), 1)
        self.assertEqual(c.enabled, 0)                        # メニューは自動発射を始めない
        for i in range(5):
            c.fire()
            self.am.step_menu(p, c, 50.0 + i)
        self.assertEqual(len(c.disabled), 2)
        self.assertIsNone(p.runner)                           # 終わり
        self.assertIsNone(c.menu_interval_sec)
        self.assertEqual(p.advice[0], "決まり")                # 終わったらアドバイス(Gemini なし)

    def test_two_shots_between_steps_counted(self):
        p, c = self.planner([good_set(shots=5)]), FakeController()
        self.am.handle_menu_key(p, c, ord("n"), 0.0)
        for _ in range(6):
            c.fire()
        self.am.step_menu(p, c, 1.0)
        self.assertEqual(len(c.disabled), 1)

    def test_cancel_clears_interval(self):
        p, c = self.planner([good_set()]), FakeController()
        self.am.handle_menu_key(p, c, ord("n"), 0.0)
        self.am.handle_menu_key(p, c, ord("b"), 1.0)
        self.assertIsNone(c.menu_interval_sec)
        self.assertIsNone(p.runner)

    def test_voice_accept_and_cancel(self):
        """声:accept_menu は N キー、cancel_menu は B キーと同じ。どちらも発射は始めない。"""
        p, c = self.planner([good_set(shots=5)]), FakeController()
        a = FakeAssistant()
        p.assistant = a
        c.fire()
        self.am.handle_menu_call(p, c, a, ToolCall("a1", TOOL_MENU_ACCEPT, "menu_accept", 0.0, 1), 0.0)
        accepted, detail = a.answers[-1]
        self.assertTrue(accepted)
        self.assertIn("スタート", detail)
        self.assertIsNotNone(p.runner)
        self.assertEqual(c.menu_interval_sec, BASE + 2)
        self.assertEqual(c.enabled, 0)
        for _ in range(5):                                    # 選ぶ前の発射は数えない
            c.fire()
        self.am.step_menu(p, c, 1.0)
        self.assertEqual(len(c.disabled), 1)
        self.am.handle_menu_call(p, c, a, ToolCall("a2", TOOL_MENU_ACCEPT, "menu_accept", 0.0, 1), 2.0)
        self.assertFalse(a.answers[-1][0])                    # もう提案がない
        self.am.handle_menu_call(p, c, a, ToolCall("c1", TOOL_MENU_CANCEL, "menu_cancel", 0.0, 1), 3.0)
        self.assertTrue(a.answers[-1][0])
        self.assertIsNone(p.runner)
        self.assertIsNone(c.menu_interval_sec)
        self.am.handle_menu_call(None, c, a, ToolCall("c2", TOOL_MENU_CANCEL, "menu_cancel", 0.0, 1), 4.0)
        self.assertFalse(a.answers[-1][0])                    # --no-menu

    def test_keys_and_flag(self):
        p, c = self.planner([good_set()]), FakeController()
        self.assertFalse(self.am.handle_menu_key(p, c, ord("m"), 0.0))
        self.assertFalse(self.am.handle_menu_key(None, c, ord("p"), 0.0))
        self.assertTrue(self.am.handle_menu_key(p, c, ord("E"), 0.0))
        self.assertTrue(self.am.parse_args(["--no-menu"]).no_menu)


if __name__ == "__main__":
    unittest.main()
