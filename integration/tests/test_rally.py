# -*- coding: utf-8 -*-
"""打ち返せたかの自動判定(rally_result.py)と rally_check.py のテスト。合成したデータだけを使う。"""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rally_check as rc  # noqa: E402
from practice_log import SOURCE_AUTO, SOURCE_HUMAN, PracticeLog, read_rally_csv  # noqa: E402
from rally_result import (HIT, NO_SWING, SWING_MISS, UNKNOWN, PersonPoint, RallyConfig, RallyJudge,  # noqa: E402
                          ShuttlePoint, clean_track, judge, theil_sen)
from swing import SwingEvent, SwingMatch  # noqa: E402

WIDTH = 1280.0
FIRE = 100.0
PEAK = 101.0
PERSON = (640.0, 300.0)


def swing_match(shot_id=1, peak=PEAK, reason="範囲のスイングは 1 回"):
    s = SwingEvent(peak - 0.05, peak, peak + 0.05, 1500.0, 6.0, False, 0, 10)
    return SwingMatch(shot_id, FIRE, s, 1, reason)


def track(after, fps=60.0, start=FIRE, end=PEAK + 0.6, drop=lambda t: False):
    """シャトルの枠の点。発射からピークまでは遠ざかって(小さくなって)人に近づき、ピークの後は after で決まる。

    after: "back"(戻ってくる・人から離れる)、"away"(遠ざかり続ける・人の後ろへ)、"stop"(止まる)
    """
    pts = []
    n = int((end - start) * fps)
    for i in range(n):
        t = start + i / fps
        if drop(t):
            continue
        if t <= PEAK:
            k = (t - start) / (PEAK - start)
            w = 60.0 * math.exp(-1.2 * (t - start))        # d(ln w)/dt = -1.2
            u = 900.0 + (PERSON[0] + 30 - 900.0) * k       # 人の近くへ
            v = 200.0 + (PERSON[1] - 200.0) * k
        else:
            d = t - PEAK
            w0 = 60.0 * math.exp(-1.2 * (PEAK - start))
            if after == "back":
                w, u, v = w0 * math.exp(1.5 * d), PERSON[0] + 30 + 400 * d, PERSON[1] - 200 * d
            elif after == "away":
                w, u, v = w0 * math.exp(-1.2 * d), PERSON[0] + 30 - 50 * d, PERSON[1] + 20 * d
            else:
                w, u, v = w0, PERSON[0] + 30, PERSON[1]
        pts.append(ShuttlePoint(t, u, v, w, w, 0.8))
    return pts


def people(start=FIRE, end=PEAK + 0.6):
    return [PersonPoint(start + i * 0.033, *PERSON) for i in range(int((end - start) / 0.033))]


class JudgeTest(unittest.TestCase):
    def test_hit(self):
        r = judge(1, FIRE, swing_match(), track("back"), people(), WIDTH)
        self.assertEqual(r.result, HIT, r.reason)
        self.assertLess(r.evidence.size_slope_before, -0.5)
        self.assertGreater(r.evidence.size_slope_after, 0.5)
        self.assertGreater(r.evidence.person_slope_after, 0.1)
        self.assertIn("戻ってきた", r.reason)

    def test_hit_without_person(self):
        r = judge(1, FIRE, swing_match(), track("back"), [], WIDTH)
        self.assertEqual(r.result, HIT)
        self.assertIn("人は映っていない", r.reason)

    def test_swing_miss(self):
        r = judge(1, FIRE, swing_match(), track("away"), people(), WIDTH)
        self.assertEqual(r.result, SWING_MISS, r.reason)

    def test_no_swing(self):
        m = SwingMatch(1, FIRE, None, 0, "範囲にスイングがない")
        r = judge(1, FIRE, m, track("away"), people(), WIDTH)
        self.assertEqual(r.result, NO_SWING)

    def test_unknown_when_imu_missing(self):
        m = SwingMatch(1, FIRE, None, 0, "IMU のデータが足りない(3/180 個)")
        self.assertEqual(judge(1, FIRE, m, track("back"), people(), WIDTH).result, UNKNOWN)
        self.assertEqual(judge(1, FIRE, None, track("back"), people(), WIDTH).result, UNKNOWN)

    def test_shuttle_disappears_is_unknown_not_miss(self):
        """シャトルが映らなかったことだけを理由に、空振りにしない。"""
        r = judge(1, FIRE, swing_match(), track("back", drop=lambda t: t > PEAK + 0.05), people(), WIDTH)
        self.assertEqual(r.result, UNKNOWN)
        self.assertIn("点が足りない", r.reason)
        r = judge(1, FIRE, swing_match(), [], people(), WIDTH)          # カメラなし
        self.assertEqual(r.result, UNKNOWN)

    def test_unclear_direction_is_unknown(self):
        r = judge(1, FIRE, swing_match(), track("stop"), people(), WIDTH)
        self.assertEqual(r.result, UNKNOWN)

    def test_single_false_detection_is_removed(self):
        for after, expected in (("back", HIT), ("away", SWING_MISS)):
            with self.subTest(after=after):
                pts = track(after)
                k = next(i for i, p in enumerate(pts) if p.t > PEAK + 0.2)
                bad = pts[k]
                pts[k] = ShuttlePoint(bad.t, 100.0, 650.0, 200.0, 200.0, 0.9)   # 全く別の所の誤検出が 1 点
                r = judge(1, FIRE, swing_match(), pts, people(), WIDTH)
                self.assertEqual(r.result, expected, r.reason)
                self.assertGreaterEqual(r.evidence.dropped_points, 1)

    def test_low_confidence_ignored(self):
        pts = [ShuttlePoint(p.t, p.u, p.v, p.w, p.h, 0.1) for p in track("back")]
        self.assertEqual(judge(1, FIRE, swing_match(), pts, people(), WIDTH).result, UNKNOWN)

    def test_next_fire_during_judgement(self):
        """判定の途中で次の発射が来た:次の発射の後の点は使わない(足りなければ unknown)。"""
        r = judge(1, FIRE, swing_match(), track("back"), people(), WIDTH, next_fire_t=PEAK + 0.04)
        self.assertEqual(r.result, UNKNOWN)
        r = judge(1, FIRE, swing_match(), track("back"), people(), WIDTH, next_fire_t=PEAK + 0.5)
        self.assertEqual(r.result, HIT)

    def test_not_seen_approaching_is_unknown(self):
        pts = [ShuttlePoint(p.t, p.u, p.v, 30.0, 30.0, 0.8) if p.t <= PEAK else p for p in track("back")]
        r = judge(1, FIRE, swing_match(), pts, people(), WIDTH)
        self.assertEqual(r.result, UNKNOWN)

    def test_theil_sen_and_clean(self):
        a, b = theil_sen([0, 1, 2, 3, 4], [0, 2, 4, 100, 8])
        self.assertAlmostEqual(a, 2.0)
        pts = [ShuttlePoint(i * 0.02, 600 + i, 300, 40, 40, 0.9) for i in range(10)]
        pts[4] = ShuttlePoint(0.08, 100, 600, 40, 40, 0.9)
        kept, dropped = clean_track(pts, WIDTH, RallyConfig())
        self.assertEqual(dropped, 1)


class RallyJudgeTest(unittest.TestCase):
    def make(self, pts=None, ppl=None):
        pts = track("back") if pts is None else pts
        ppl = people() if ppl is None else ppl
        return RallyJudge(lambda a, b: [p for p in pts if a <= p.t <= b],
                          lambda a, b: [p for p in ppl if a <= p.t <= b], WIDTH)

    def test_waits_for_points_then_judges(self):
        j = self.make()
        j.on_event("発射", 1, "", FIRE)
        self.assertEqual(j.latest_shot(), 1)
        self.assertIsNone(j.final(1))
        j.add_match(swing_match(), now=PEAK + 0.5)
        self.assertEqual(j.poll(PEAK + 0.7), [])             # ピークの 0.6 秒後 + 0.2 秒を待つ
        [r] = j.poll(PEAK + 0.8)
        self.assertEqual((r.shot_id, r.result), (1, HIT))
        self.assertEqual(j.final(1), HIT)
        self.assertIs(j.last, r)

    def test_human_overrides_auto(self):
        j = self.make()
        j.on_event("発射", 1, "", FIRE)
        j.set_human(1, SWING_MISS)                          # 自動より先に入力しても
        j.add_match(swing_match(), now=PEAK)
        j.poll(PEAK + 1.0)
        self.assertEqual(j.final(1), SWING_MISS)
        self.assertEqual(j.counts()[SWING_MISS], 1)
        self.assertEqual(j.counts()[HIT], 0)
        with self.assertRaises(ValueError):
            j.set_human(1, "great")

    def test_next_fire_known_from_events(self):
        j = self.make()
        j.on_event("発射", 1, "", FIRE)
        j.on_event("発射", 2, "", PEAK + 0.04)
        j.add_match(swing_match(), now=PEAK)
        [r] = j.poll(PEAK + 1.0)
        self.assertEqual(r.result, UNKNOWN)

    def test_no_swing_needs_no_camera(self):
        j = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
        j.on_event("発射", 3, "", FIRE)
        j.add_match(SwingMatch(3, FIRE, None, 0, "範囲にスイングがない"), now=FIRE + 2.5)
        [r] = j.poll(FIRE + 3.5)
        self.assertEqual(r.result, NO_SWING)


class RecordAndCheckTest(unittest.TestCase):
    def test_rally_csv_and_check(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            plog = PracticeLog(d, "s1", flush_sec=0.05)
            r = judge(1, FIRE, swing_match(), track("back"), people(), WIDTH)
            plog.rally(1, r.result, SOURCE_AUTO, r.reason, r.evidence)
            plog.rally(1, HIT, SOURCE_HUMAN, "キーで入力")
            plog.rally(2, HIT, SOURCE_AUTO, "x")
            plog.rally(2, SWING_MISS, SOURCE_HUMAN, "キーで入力")
            plog.rally(3, UNKNOWN, SOURCE_AUTO, "x")
            plog.rally(4, NO_SWING, SOURCE_AUTO, "x")
            plog.rally(4, NO_SWING, SOURCE_HUMAN, "キーで入力")
            plog.close()
            rows = read_rally_csv(plog.rally_path)
            self.assertEqual(rows[0]["点_前"], str(r.evidence.points_before))
            self.assertEqual(rows[1]["スイングのピーク"], "")
            auto, human = rc.latest_by_shot(rows)
            self.assertEqual(auto, {1: HIT, 2: HIT, 3: UNKNOWN, 4: NO_SWING})
            self.assertEqual(human, {1: HIT, 2: SWING_MISS, 4: NO_SWING})
            ev = rc.evaluate([(auto[s], human[s]) for s in auto if s in human], list(auto.values()))
            self.assertEqual(ev["precision"][HIT], (1, 2))       # hit と出た 2 回のうち 1 回が本当
            self.assertEqual(ev["recall"][SWING_MISS], (0, 1))
            self.assertAlmostEqual(ev["unknown_ratio"], 0.25)
            self.assertEqual(ev["confusion"][(HIT, SWING_MISS)], 1)
            text = rc.report(ev)
            self.assertIn("本当に打ち返していた割合:1/2(50%)", text)
            self.assertEqual(rc.main(["--practice-dir", str(d)]), 0)
            self.assertEqual(rc.main(["--practice-dir", str(d / "none")]), 1)


class ScreenAndKeysTest(unittest.TestCase):
    def test_screen_line_and_keys(self):
        import auto_main
        self.assertIn("使っていません", auto_main.rally_screen_line(None)[0])
        j = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
        self.assertIn("まだ発射していません", auto_main.rally_screen_line(j)[0])
        self.assertFalse(auto_main.handle_rally_key(j, ord("m")))
        with self.assertLogs("launcher", level="WARNING"):
            self.assertTrue(auto_main.handle_rally_key(j, ord("j")))     # 発射前
        j.on_event("発射", 5, "", FIRE)
        self.assertIn("#5 判定中", auto_main.rally_screen_line(j)[0])
        with tempfile.TemporaryDirectory() as d:
            plog = PracticeLog(Path(d), "s", flush_sec=0.05)
            self.assertTrue(auto_main.handle_rally_key(j, ord("K"), plog))
            plog.close()
            rows = read_rally_csv(plog.rally_path)
        self.assertEqual((rows[0]["発射番号"], rows[0]["出どころ"], rows[0]["結果"]), ("5", SOURCE_HUMAN, SWING_MISS))
        self.assertEqual(j.final(5), SWING_MISS)
        self.assertIn("#5 空振り(人)", auto_main.rally_screen_line(j)[0])
        self.assertTrue(auto_main.parse_args(["--no-rally"]).no_rally)


if __name__ == "__main__":
    unittest.main()
