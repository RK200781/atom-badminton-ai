# -*- coding: utf-8 -*-
"""IMU によるスイング検出(swing.py)と swing_check.py のテスト。合成したデータだけを使う。"""

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import swing_check as sc  # noqa: E402
from imu_sync import ImuSync  # noqa: E402
from swing import (SwingConfig, SwingDetector, SwingEvent, SwingLinker, SwingMonitor, match_swing,  # noqa: E402
                   peak_time)
from voice.udp_protocol import ImuSample  # noqa: E402

RATE = 100.0


def pulse(t, center, peak, width=0.03):
    """ガウス形の角速度の山(スイング 1 回。width は標準偏差 [秒])。"""
    return peak * math.exp(-0.5 * ((t - center) / width) ** 2)


def signal(seconds, swings=(), base=lambda t: 20.0, start=0.0):
    """[(t, gyro_mag)]。swings は (中心の時刻, ピーク [deg/s])。"""
    out = []
    for i in range(int(seconds * RATE)):
        t = start + i / RATE
        g = base(t) + sum(pulse(t, c, p) for c, p in swings)
        out.append((t, g))
    return out


def run(points, cfg=None, clip_limit=None, drop=()):
    det = SwingDetector(cfg or SwingConfig())
    found = []
    for k, (t, g) in enumerate(points):
        if k in drop:
            continue
        clipped = False
        if clip_limit is not None and g >= clip_limit:
            g, clipped = clip_limit, True
        ev = det.feed(t, g, 1.0 + g / 200, clipped)
        if ev:
            found.append(ev)
    ev = det.flush(points[-1][0] + 1.0)
    if ev:
        found.append(ev)
    return found


def ev(peak_t, peak=1000.0):
    return SwingEvent(peak_t - 0.05, peak_t, peak_t + 0.05, peak, 5.0, False, 0, 10)


class DetectorTest(unittest.TestCase):
    def test_single_swing_and_peak_time(self):
        for center in (1.0, 1.003, 1.005, 1.007):     # 点と点の間にピークがあっても
            with self.subTest(center=center):
                [s] = run(signal(2.0, [(center, 1500)]))
                self.assertLess(abs(s.peak_t - center), 0.003)
                self.assertAlmostEqual(s.peak_gyro_dps, 1500, delta=30)
                self.assertFalse(s.clipped)
                self.assertEqual(s.missing_samples, 0)
                self.assertTrue(0.03 < s.duration_sec < 0.2)
                self.assertGreater(s.peak_accel_g, 5.0)

    def test_small_movements_ignored(self):
        """歩く・構える・持ち替える程度(〜350deg/s の揺れ)は数えない。"""
        walking = signal(120.0, base=lambda t: 150 + 150 * math.sin(2 * math.pi * 1.8 * t))
        self.assertEqual(run(walking), [])
        regrip = signal(5.0, [(1.0, 500), (3.0, 450)])           # 持ち替え:ピークが 600 未満
        self.assertEqual(run(regrip), [])

    def test_beginner_small_swing(self):
        """初心者モード:回転が弱くても、加速度が強ければスイング。持ち替え(加速度が弱い)は数えない。"""
        def feed(beginner, peak, accel):
            det = SwingDetector()
            det.beginner = beginner
            out = []
            for t, g in signal(3.0, [(1.0, peak)]):
                e = det.feed(t, g, 1.0 + (accel - 1.0) * g / peak)
                out += [e] if e else []
            return out
        self.assertEqual(feed(False, 404, 6.9), [])             # 通常モードでは数えない
        [s] = feed(True, 404, 6.9)                               # 2026-12-22 の初心者のスイング
        self.assertAlmostEqual(s.peak_t, 1.0, delta=0.01)
        self.assertEqual(feed(True, 430, 2.3), [])              # 持ち替え・向きを変えるだけ
        self.assertEqual(feed(True, 300, 6.0), [])              # 回転が弱すぎる
        self.assertEqual(len(feed(True, 1500, 10.0)), 1)

    def test_consecutive_swings_and_rebound(self):
        found = run(signal(4.0, [(1.0, 1500), (1.5, 1400), (2.0, 1300)]))     # 0.5 秒おき
        self.assertEqual(len(found), 3)
        found = run(signal(3.0, [(1.0, 1500), (1.2, 900)]))                    # 0.2 秒後の振り戻し
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].peak_t, 1.0, delta=0.01)

    def test_clipped(self):
        [s] = run(signal(2.0, [(1.0, 3500)]), clip_limit=2000.0)
        self.assertTrue(s.clipped)
        self.assertEqual(s.peak_gyro_dps, 2000.0)
        self.assertLess(abs(s.peak_t - 1.0), 0.006)         # 平らな所の真ん中
        self.assertIn("頭打ち", s.describe())

    def test_missing_samples_counted(self):
        pts = signal(2.0, [(1.0, 1500)])
        [s] = run(pts, drop={99, 100, 101})                 # ピークの前後 3 点が抜ける
        self.assertEqual(s.missing_samples, 3)
        self.assertLess(abs(s.peak_t - 1.0), 0.02)
        self.assertIn("抜け 3", s.describe())

    def test_imu_stops_mid_swing(self):
        pts = [p for p in signal(2.0, [(1.0, 1500)]) if p[0] < 1.0]       # 途中で IMU が止まった
        found = run(pts)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].forced_end)

    def test_long_motion_cut(self):
        pts = signal(3.0, base=lambda t: 800.0 if 0.5 <= t < 2.5 else 0.0)
        found = run(pts)
        self.assertTrue(found and found[0].forced_end)
        self.assertLessEqual(found[0].duration_sec, 1.01)

    def test_time_going_back_ignored(self):
        det = SwingDetector()
        det.feed(1.0, 10, 1)
        self.assertIsNone(det.feed(0.5, 5000, 1))

    def test_peak_time_parabola(self):
        self.assertAlmostEqual(peak_time([(0.0, 1.0), (0.01, 3.0), (0.02, 1.0)]), 0.01)
        self.assertGreater(peak_time([(0.0, 1.0), (0.01, 3.0), (0.02, 2.0)]), 0.01)
        self.assertEqual(peak_time([(0.0, 5.0), (0.01, 3.0)]), 0.0)


class MatchTest(unittest.TestCase):
    def test_match_rules(self):
        s, n, why = match_swing(10.0, [ev(10.1), ev(12.5)], 12.0)
        self.assertIsNone(s)
        self.assertEqual(n, 0)
        self.assertIn("ない", why)
        s, n, why = match_swing(10.0, [ev(10.5, 900), ev(11.0, 1400), ev(11.5, 800)], 12.0)
        self.assertEqual((s.peak_t, n), (11.0, 3))
        self.assertIn("最大", why)
        s, n, _ = match_swing(10.0, [ev(10.2)], 12.0)
        self.assertEqual(n, 1)

    def test_linker_waits_and_next_fire_cuts_window(self):
        link = SwingLinker(min_sec=0.2, max_sec=2.0, settle_sec=0.5)
        link.on_event("発射", 1, "", 10.0)
        link.on_event("自動オフ", None, "x", 10.1)           # 発射以外は使わない
        link.add_swing(ev(10.8))
        self.assertEqual(link.poll(12.4), [])                # 範囲 + 待ちが終わるまで決めない
        [m] = link.poll(12.5)
        self.assertEqual((m.shot_id, m.swing.peak_t), (1, 10.8))
        self.assertAlmostEqual(m.since_fire_sec, 0.8)
        self.assertIn("発射から 0.80 秒", m.describe())
        # 判定の途中で次の発射が来た:次の発射の直後(0.2 秒以降)のスイングは次の発射のもの
        link.on_fire(2, 20.0)
        link.on_fire(3, 21.0)
        link.add_swing(ev(20.9, 800))
        link.add_swing(ev(21.4, 1500))
        out = link.poll(30.0)
        self.assertEqual([(m.shot_id, m.swing.peak_t) for m in out], [(2, 20.9), (3, 21.4)])

    def test_no_imu_reason(self):
        link = SwingLinker(settle_sec=0.0)
        link.on_fire(1, 10.0)
        [m] = link.poll(20.0, imu_count=lambda a, b: 0)
        self.assertIsNone(m.swing)
        self.assertIn("IMU のデータが足りない", m.reason)
        link.on_fire(2, 30.0)
        [m] = link.poll(40.0, imu_count=lambda a, b: int((b - a) * 100))
        self.assertIn("範囲にスイングがない", m.reason)


class MonitorTest(unittest.TestCase):
    def test_monitor_from_buffer_with_reordering(self):
        sync = ImuSync()
        pts = signal(4.0, [(102.0, 1500)], start=100.0)
        samples = []
        for i, (t, g) in enumerate(pts):
            gz = g      # 1 軸だけ回る
            samples.append(ImuSample("R", i, int((t - 100.0) * 1e6) + 1_000_000, 0.0, 0.0, 1.0, 0.0, 0.0, gz,
                                     pc_time=t + 0.005))
        samples[199], samples[200] = samples[200], samples[199]     # ピークで順番違い
        mon = SwingMonitor(sync.buffer)
        mon.on_event("発射", 7, "", 101.2)
        found, matches = [], []
        for s in samples:
            sync.add(s)
            a, b = mon.update(s.pc_time)
            found += a
            matches += b
        a, b = mon.update(110.0)
        found += a
        matches += b
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].peak_t, 102.0, delta=0.02)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].shot_id, 7)
        self.assertAlmostEqual(matches[0].since_fire_sec, 0.8, delta=0.02)
        self.assertIs(mon.last_match, matches[0])


class SwingCheckTest(unittest.TestCase):
    def test_score(self):
        swings = [ev(1.0), ev(5.05), ev(9.0)]
        s = sc.score([1.02, 5.0, 7.0], swings, tol=0.15)
        self.assertEqual((s.hits, len(s.misses), len(s.false_alarms)), (2, 1, 1))
        self.assertEqual(s.misses, [7.0])
        self.assertEqual(s.false_alarms, [9.0])
        s = sc.score([], swings)                    # 振らない動作だけ:すべて誤検出
        self.assertEqual(len(s.false_alarms), 3)

    def test_files_frames_and_sweep(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            truth = d / "truth.txt"
            truth.write_text("# 正解\n2, 4\n", encoding="utf-8")
            self.assertEqual(sc.read_numbers(truth), [2.0, 4.0])
            self.assertEqual(sc.frames_to_times([1], [10.0, 10.033], latency_sec=0.05), [10.033 - 0.05])
            with self.assertRaises(ValueError):
                sc.frames_to_times([5], [10.0])
            # 練習の記録の形の imu.csv を作る
            sess = d / "practice" / "s"
            sess.mkdir(parents=True)
            pts = signal(6.0, [(2.0, 1500), (4.0, 1200)])
            with open(sess / "imu.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["補正した時刻", "ax", "ay", "az", "gx", "gy", "gz", "加速度の大きさ", "角速度の大きさ"])
                for t, g in pts:
                    w.writerow([t, 0, 0, 1, 0, 0, g, 1.0, g])
            rows = sc.read_imu_rows(sess / "imu.csv")
            self.assertEqual(len(sc.detect(rows, SwingConfig())), 2)
            results = sc.sweep(rows, [2.0, 4.0], SwingConfig())
            self.assertEqual(results[0][:2], (0, 0))
            times = d / "t.txt"
            times.write_text("2.0\n4.0\n", encoding="utf-8")
            self.assertEqual(sc.main(["--session", "s", "--practice-dir", str(d / "practice"),
                                      "--truth-times", str(times), "--sweep"]), 0)
            self.assertEqual(sc.main(["--session", "none", "--practice-dir", str(d / "practice")]), 1)


class ScreenTest(unittest.TestCase):
    def test_swing_screen_line_never_shows_speed(self):
        import auto_main
        self.assertIn("使っていません", auto_main.swing_screen_line(None, 0.0)[0])
        link = SwingLinker(settle_sec=0.0)
        mon = SimpleNamespace(last_swing=None, last_match=None)
        self.assertIn("まだ", auto_main.swing_screen_line(mon, 0.0)[0])
        link.on_fire(12, 10.0)
        link.add_swing(ev(10.85, 1250))
        link.poll(20.0)
        mon = SimpleNamespace(last_swing=link.last_swing, last_match=link.last_match)
        text = auto_main.swing_screen_line(mon, 12.0)[0]
        self.assertIn("1250deg/s", text)
        self.assertIn("#12: 発射から 0.85 秒", text)
        self.assertNotIn("km", text)

    def test_event_fanout_drops_only_broken_listener(self):
        import auto_main
        got = []
        fan = auto_main.EventFanout()

        def broken(*a):
            raise RuntimeError("x")
        fan.add(broken)
        fan.add(lambda *a: got.append(a))
        with self.assertLogs("launcher", level="ERROR"):
            fan("発射", 1, "", 1.0)
        fan("発射", 2, "", 2.0)
        self.assertEqual([g[1] for g in got], [1, 2])
        self.assertEqual(len(fan.listeners), 1)
        self.assertTrue(auto_main.parse_args(["--no-swing"]).no_swing)


if __name__ == "__main__":
    unittest.main()
