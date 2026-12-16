# -*- coding: utf-8 -*-
"""練習の記録(practice_log.py)と、カメラの遅れを測る道具(camera_latency.py)の計算部分のテスト。"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import camera_latency as cl  # noqa: E402
from imu_sync import ImuSync  # noqa: E402
from practice_log import EVENT_COLUMNS, IMU_COLUMNS, PracticeLog, read_events_csv, read_imu_csv  # noqa: E402
from voice.udp_protocol import ImuSample  # noqa: E402


def sample(i, az=1.0, pc=100.0):
    return ImuSample("RACKET2", i, 1_000_000 + i * 10_000, 0.0, 0.0, az, 1.0, 2.0, 3.0, pc_time=pc + i * 0.01)


class PracticeLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_writes_imu_and_events(self):
        plog = PracticeLog(self.dir, "s1", flush_sec=0.05, clock=lambda: 42.0)
        sync = ImuSync()
        for i in range(5):
            plog.imu(sync.add(sample(i, az=1.0 + i)))
        plog.event("発射", 3, "自動 強さ2", t_mono=101.5)
        plog.event("自動オフ", None, "停止したため")
        plog.close()
        self.assertEqual(plog.dir, self.dir / "s1")
        with open(plog.imu_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], IMU_COLUMNS)
        self.assertEqual(len(rows), 6)
        times, accel = read_imu_csv(plog.imu_path)
        self.assertEqual(len(times), 5)
        self.assertAlmostEqual(accel[-1], 5.0)
        ev = read_events_csv(plog.events_path)
        self.assertEqual(list(ev[0].keys()), EVENT_COLUMNS)
        self.assertEqual((ev[0]["種類"], ev[0]["発射番号"], ev[0]["monotonic"]), ("発射", "3", "101.500000"))
        self.assertEqual((ev[1]["発射番号"], ev[1]["monotonic"]), ("", "42.000000"))
        self.assertEqual((plog.imu_count, plog.event_count), (5, 2))

    def test_write_error_stops_only_the_log(self):
        plog = PracticeLog(self.dir, "s2", flush_sec=0.05)
        with self.assertLogs("launcher.practice", level="ERROR"):
            plog.imu(SimpleNamespace(t=1.0, delay=0.0, sample=None))     # 壊れた入力
            plog.close()
        self.assertIn("書けなくなりました", plog.error)
        self.assertFalse(plog.enabled)
        plog.event("発射", 1)                   # 止まった後に呼んでも例外にならない
        plog.close()

    def test_controller_events_recorded(self):
        """AutoController の on_event に渡すと、そのまま出来事として残る。"""
        plog = PracticeLog(self.dir, "s3", flush_sec=0.05)
        plog.event("発射", 7, "1キー 強さ1", 5.0)          # on_event(種類, 発射番号, 内容, monotonic) と同じ並び
        plog.close()
        ev = read_events_csv(plog.events_path)
        self.assertEqual((ev[0]["種類"], ev[0]["発射番号"], ev[0]["内容"]), ("発射", "7", "1キー 強さ1"))


class CameraLatencyTest(unittest.TestCase):
    def test_find_impacts(self):
        times = [i * 0.01 for i in range(500)]
        accel = [1.0] * 500
        for k in (100, 101, 102, 104, 300):          # 100 付近は跳ね返りで何度も超える
            accel[k] = 8.0
        self.assertEqual(cl.find_impacts(times, accel, threshold_g=4.0, min_gap_sec=1.0), [1.0, 3.0])
        self.assertEqual(cl.find_impacts(times, [1.0] * 500, 4.0, 1.0), [])

    def test_nearest_frame(self):
        ft = [10.0, 10.033, 10.067, 10.1]
        self.assertEqual(cl.nearest_frame(ft, 9.0), 0)
        self.assertEqual(cl.nearest_frame(ft, 10.045), 1)
        self.assertEqual(cl.nearest_frame(ft, 10.06), 2)
        self.assertEqual(cl.nearest_frame(ft, 11.0), 3)
        self.assertIsNone(cl.nearest_frame([], 1.0))

    def test_summarize(self):
        self.assertIn("測れません", cl.summarize([]))
        s = cl.summarize([0.040, 0.050, 0.060, 0.045, 0.055])
        self.assertIn("中央値 +50 ms", s)
        self.assertIn("最小 +40 ms", s)
        self.assertIn("0.050", s)
        self.assertIn("もう少し", cl.summarize([0.05]))

    def test_frame_times_and_result_files(self):
        with tempfile.TemporaryDirectory() as d:
            frames = Path(d) / "session_x_frames.csv"
            with open(frames, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "timestamp", "monotonic"])
                w.writerow([1, "1.0", "10.033"])
                w.writerow([0, "1.0", "10.000"])
            self.assertEqual(cl.read_frame_times(frames), [10.0, 10.033])
            out = Path(d) / "camera_latency.csv"
            cl.write_result(out, [(1, 9.95, 0, 10.0)])
            with open(out, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["差_ms"], "50.0")

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cl.main(["--session", "none", "--shots-dir", d, "--practice-dir", d]), 1)


if __name__ == "__main__":
    unittest.main()
