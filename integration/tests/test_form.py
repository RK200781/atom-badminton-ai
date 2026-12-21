# -*- coding: utf-8 -*-
"""フォームの評価(form.py、form_report.py)のテスト。合成した骨格だけを使う。"""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import form_report as fr  # noqa: E402
from form import (ELBOW, LEFT_KNEE, RIGHT_KNEE, SHOULDER, FormFrame, FormRecord, FormTracker, overview,  # noqa: E402
                  angle_at, compare, joint_angles, summarize_swing)
from practice_log import SOURCE_AUTO, SOURCE_HUMAN, PracticeLog, read_form_csv  # noqa: E402
from swing import SwingEvent, SwingMatch  # noqa: E402


def P(x, y, z=0.0, vis=0.9):
    return SimpleNamespace(x=x, y=y, z=z, visibility=vis)


def body(elbow_deg=90.0, hand="right", vis=0.9, knee_deg=180.0):
    """肩(0,0) から上腕を下に、前腕を elbow_deg になるよう曲げた骨格(メートル、y は下が正)。"""
    lm = [P(0.0, 0.0, 0.0, 0.1) for _ in range(33)]
    side = (12, 14, 16, 24) if hand == "right" else (11, 13, 15, 23)
    sh, el, wr, hip = side
    lm[sh] = P(0.0, 0.0, vis=vis)
    lm[el] = P(0.0, 0.3, vis=vis)                       # 上腕は真下
    a = math.radians(180.0 - elbow_deg)
    lm[wr] = P(0.25 * math.sin(a), 0.3 + 0.25 * math.cos(a), vis=vis)
    lm[hip] = P(0.0, 0.5, vis=vis)                      # 肩の真下 → 肩の角度(腰-肩-肘)は 0°
    for h, k, an in ((23, 25, 27), (24, 26, 28)):
        lm[h] = P(0.1 if h == 24 else -0.1, 0.5) if lm[h].visibility < 0.5 else lm[h]
        lm[k] = P(lm[h].x, 0.9)
        b = math.radians(180.0 - knee_deg)
        lm[an] = P(lm[h].x + 0.4 * math.sin(b), 0.9 + 0.4 * math.cos(b))
    return lm


class AngleTest(unittest.TestCase):
    def test_angle_at(self):
        self.assertAlmostEqual(angle_at((1, 0, 0), (0, 0, 0), (0, 1, 0)), 90.0)
        self.assertAlmostEqual(angle_at((1, 0, 0), (0, 0, 0), (-1, 0, 0)), 180.0)
        self.assertIsNone(angle_at((0, 0, 0), (0, 0, 0), (1, 0, 0)))

    def test_joint_angles(self):
        for deg in (90.0, 150.0, 180.0):
            a = joint_angles(body(deg), "right")
            self.assertAlmostEqual(a[ELBOW], deg, places=3)
            self.assertAlmostEqual(a[SHOULDER], 0.0, places=3)
            self.assertAlmostEqual(a[LEFT_KNEE], 180.0, places=3)
            self.assertAlmostEqual(a[RIGHT_KNEE], 180.0, places=3)
        self.assertAlmostEqual(joint_angles(body(120.0, knee_deg=140.0))[RIGHT_KNEE], 140.0, places=3)

    def test_dominant_arm(self):
        lm = body(100.0, hand="left")
        self.assertAlmostEqual(joint_angles(lm, "left")[ELBOW], 100.0, places=3)
        self.assertNotIn(ELBOW, joint_angles(lm, "right"))        # 右腕の点は見えにくい

    def test_low_visibility_angle_not_given(self):
        a = joint_angles(body(90.0, vis=0.3), "right")
        self.assertNotIn(ELBOW, a)
        self.assertIn(LEFT_KNEE, a)
        self.assertEqual(joint_angles(None), {})
        self.assertEqual(joint_angles([P(0, 0)] * 5), {})


class SummaryTest(unittest.TestCase):
    def frames(self, n=10, step=0.066, start=9.7):
        return [FormFrame(start + i * step, {ELBOW: 100.0 + i * 5, LEFT_KNEE: 160.0}) for i in range(n)]

    def test_summarize(self):
        s = summarize_swing(10.0, self.frames(), 0.3, 0.3, 3)
        e = s.angles[ELBOW]
        self.assertEqual(e.frames, 10)                               # 9.7〜10.294 のフレーム
        self.assertAlmostEqual(e.at_peak, 125.0)                     # 10.03 が一番近い
        self.assertEqual((e.min, e.max), (100.0, 145.0))
        self.assertEqual(summarize_swing(10.0, self.frames(n=12), 0.3, 0.3, 3).angles[ELBOW].frames, 10)
        self.assertIn(RIGHT_KNEE, s.missing)
        self.assertIn("肘 125°", s.describe())
        self.assertIn("右膝 測れない", s.describe())

    def test_not_enough_frames(self):
        s = summarize_swing(10.0, self.frames(n=2, start=9.95), 0.3, 0.3, 3)
        self.assertEqual(s.angles, {})
        self.assertIn("骨格が足りない(2/3", s.missing[ELBOW])
        self.assertEqual(summarize_swing(10.0, [], 0.3, 0.3, 3).describe(), "肘 測れない、肩 測れない、左膝 測れない、右膝 測れない")


class CompareTest(unittest.TestCase):
    def test_needs_enough_counts(self):
        recs = [FormRecord(i, "hit", {ELBOW: 160.0}) for i in range(9)] + \
               [FormRecord(100 + i, "swing_miss", {ELBOW: 130.0}) for i in range(12)]
        c = {x.name: x for x in compare(recs, 10, 5.0)}
        self.assertFalse(c[ELBOW].ready)
        self.assertIn("まだ比べられません(打ち返した 9 回・空振り 12 回", c[ELBOW].text)
        recs.append(FormRecord(50, "hit", {ELBOW: 160.0}))
        c = {x.name: x for x in compare(recs, 10, 5.0)}
        self.assertTrue(c[ELBOW].ready)
        self.assertEqual((c[ELBOW].hit_median, c[ELBOW].miss_median), (160.0, 130.0))
        self.assertEqual(c[ELBOW].text, "肘: 打ち返したときは、空振りのときより 30° 伸びている(目安)")

    def test_small_difference_and_other_results(self):
        recs = [FormRecord(i, "hit", {ELBOW: 150.0}) for i in range(10)] + \
               [FormRecord(i, "swing_miss", {ELBOW: 148.0}) for i in range(10)] + \
               [FormRecord(i, r, {ELBOW: 10.0}) for i, r in enumerate(["no_swing", "unknown", None] * 5)]
        c = {x.name: x for x in compare(recs, 10, 5.0)}
        self.assertIn("大きな差はありません", c[ELBOW].text)
        self.assertEqual((c[ELBOW].hit_n, c[ELBOW].miss_n), (10, 10))

    def test_no_reference_values(self):
        """「正しい角度」との比較はしない:文は本人の打ち返した・空振りの比較だけ。"""
        recs = [FormRecord(i, "hit", {SHOULDER: 80.0}) for i in range(10)] + \
               [FormRecord(i, "swing_miss", {SHOULDER: 100.0}) for i in range(10)]
        text = {x.name: x for x in compare(recs, 10, 5.0)}[SHOULDER].text
        self.assertEqual(text, "肩: 打ち返したときは、空振りのときより 20° 下がっている(目安)")
        for word in ("正しい", "理想", "けが"):
            self.assertNotIn(word, text)


class TrackerTest(unittest.TestCase):
    def test_waits_then_summarizes_and_links_shot(self):
        frames = [FormFrame(9.7 + i * 0.066, {ELBOW: 120.0}) for i in range(10)]
        t = FormTracker(lambda a, b: [f for f in frames if a <= f.t <= b], 0.3, 0.3, 0.3, 3)
        swing = SwingEvent(9.95, 10.0, 10.05, 1500.0, 6.0, False, 0, 10)
        t.add_swing(swing)
        self.assertEqual(t.poll(10.5), [])                       # ピーク + 0.3 + 0.3 秒まで待つ
        [s] = t.poll(10.61)
        self.assertIsNone(t.shot_of(s))
        t.add_match(SwingMatch(7, 9.0, swing, 1, "範囲のスイングは 1 回"))    # 結び付きは後から来ることもある
        self.assertEqual(t.shot_of(s), 7)
        self.assertEqual([r.shot_id for r in t.records], [7])
        self.assertIs(t.last, s)
        c = {x.name: x for x in t.compare(lambda sid: "hit" if sid == 7 else None)}
        self.assertEqual(c[ELBOW].hit_n, 1)

    def test_no_frames_records_nothing(self):
        t = FormTracker(lambda a, b: [], 0.3, 0.3, 0.3, 3)
        t.add_swing(SwingEvent(9.95, 10.0, 10.05, 1500.0, 6.0, False, 0, 10))
        [s] = t.poll(11.0)
        self.assertEqual(s.angles, {})
        self.assertEqual(t.records, [])


class RecordAndReportTest(unittest.TestCase):
    def test_form_csv_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            plog = PracticeLog(d, "s1", flush_sec=0.05)
            frames = [FormFrame(9.7 + i * 0.066, {ELBOW: 150.0, LEFT_KNEE: 160.0}) for i in range(10)]
            for sid in range(1, 4):
                plog.form(sid, summarize_swing(10.0 + sid, [FormFrame(f.t + sid, f.angles) for f in frames]))
            plog.rally(1, "hit", SOURCE_AUTO, "x")
            plog.rally(2, "hit", SOURCE_AUTO, "x")
            plog.rally(2, "swing_miss", SOURCE_HUMAN, "キーで入力")     # 人の入力を優先
            plog.close()
            rows = read_form_csv(plog.form_path)
            elbow = [r for r in rows if r["角度"] == ELBOW]
            self.assertEqual(len(elbow), 3)
            self.assertEqual(elbow[0]["ピークに一番近い値"], "150.0")
            self.assertTrue(any(r["測れない理由"] for r in rows if r["角度"] == RIGHT_KNEE))
            from practice_log import read_rally_csv
            results = fr.final_results(read_rally_csv(plog.rally_path))
            self.assertEqual(results, {1: "hit", 2: "swing_miss"})
            recs = fr.records_from_rows(rows, results)
            self.assertEqual(sorted((r.shot_id, r.result) for r in recs), [(1, "hit"), (2, "swing_miss"), (3, None)])
            self.assertIn("測れたスイング 3 回", fr.session_line("s1", recs))
            self.assertEqual(fr.main(["--practice-dir", str(d)]), 0)
            self.assertEqual(fr.main(["--practice-dir", str(d / "none")]), 1)


class OverviewTest(unittest.TestCase):
    """アドバイスの材料:打てたかどうかを使わず、本人の中での変化と、振るたびの違いを出す。"""

    def swings(self, elbows, t0=0.0, step=7.0):
        return [(t0 + i * step, {ELBOW: float(e)}) for i, e in enumerate(elbows)]

    def test_too_few(self):
        o = overview(self.swings([120, 121, 122, 123]))
        self.assertFalse(o.ready)
        self.assertEqual((o.swings, o.findings), (4, []))

    def test_steady_has_no_findings(self):
        o = overview(self.swings([120, 122, 121, 119, 120, 121, 120, 122, 121, 120]))
        self.assertTrue(o.ready)
        self.assertEqual(o.findings, [])

    def test_change_from_previous_bout(self):
        o = overview(self.swings([140, 142, 141, 139, 140]) + self.swings([120, 121, 119, 120, 122], t0=100.0))
        [(what, hint)] = o.findings
        self.assertIn("前の練習のときより曲がっている", what)
        self.assertIn("前でとらえて", hint)
        self.assertIn("肘=120度", o.facts[0])           # 数字は最後の練習のもの

    def test_change_within_one_bout(self):
        o = overview(self.swings([120, 121, 119, 120, 122, 140, 142, 141, 139, 140]))
        self.assertIn("始めのころより伸びている", o.findings[0][0])

    def test_spread(self):
        o = overview(self.swings([90, 150, 100, 145, 95, 140]))
        self.assertIn("振るたびに違う", o.findings[0][0])

    def test_both_knees_are_one_finding(self):
        a = [(i * 7.0, {LEFT_KNEE: v, RIGHT_KNEE: v}) for i, v in enumerate([130.0, 165.0] * 4)]
        self.assertEqual(len(overview(a).findings), 1)

    def test_angles_missing_is_not_steady(self):
        a = [(i * 7.0, {ELBOW: 120.0} if i % 2 else {LEFT_KNEE: 150.0}) for i in range(6)]
        self.assertFalse(overview(a).ready)

    def test_tracker_uses_only_swings_of_shots_without_results(self):
        t = FormTracker(lambda a, b: [FormFrame((a + b) / 2, {ELBOW: 120.0})] * 3, 0.3, 0.3, 0.3, 3)
        for i in range(8):
            sw = SwingEvent(i * 7.0, i * 7.0 + 0.1, i * 7.0 + 0.2, 1500.0, 6.0, False, 0, 10)
            t.add_swing(sw)
            t.poll(i * 7.0 + 2.0)
            if i < 6:                                   # 残りの 2 回は素振り
                t.add_match(SimpleNamespace(shot_id=i + 1, swing=sw))
        self.assertEqual(t.overview().swings, 6)
        self.assertTrue(t.overview().ready)


class ScreenTest(unittest.TestCase):
    def test_screen_line_and_flags(self):
        import auto_main
        self.assertIn("使っていません", auto_main.form_screen_line(None)[0])
        t = FormTracker(lambda a, b: [FormFrame(10.0, {ELBOW: 140.0})] * 3, 0.3, 0.3, 0.3, 3)
        self.assertIn("まだスイングがありません", auto_main.form_screen_line(t)[0])
        t.add_swing(SwingEvent(9.95, 10.0, 10.05, 1500.0, 6.0, False, 0, 10))
        t.poll(11.0)
        line = auto_main.form_screen_line(t)[0]
        self.assertIn("目安", line)
        self.assertIn("肘 140°", line)
        a = auto_main.parse_args(["--no-form", "--hand", "left"])
        self.assertTrue(a.no_form)
        self.assertEqual(a.hand, "left")


if __name__ == "__main__":
    unittest.main()
