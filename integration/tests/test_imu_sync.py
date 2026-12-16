# -*- coding: utf-8 -*-
"""IMU とカメラの時刻合わせ(imu_sync.py)のテスト。合成したデータだけを使う(StickS3 は使わない)。"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from imu_sync import U32, ImuBuffer, ImuSync, StickClock, camera_capture_time  # noqa: E402
from voice.udp_protocol import ImuSample  # noqa: E402


def stream(n, start_us=0, rate_hz=100, pc_start=1000.0, delay=lambda i: 0.005, ppm=0.0, seq_start=0):
    """StickS3 が n 個送った IMU。戻り値は (ImuSample, 本当の PC の時刻) のリスト(届いた順ではなく、送った順)。

    StickS3 の時計は ppm だけ速い。本当の時刻 = pc_start + i / rate。受け取った時刻 = 本当の時刻 + 遅れ。
    """
    out = []
    for i in range(n):
        true_t = pc_start + i / rate_hz
        stick_us = int(round(start_us + (i / rate_hz) * 1e6 * (1 + ppm * 1e-6))) % U32
        s = ImuSample("RACKET2", (seq_start + i) % U32, stick_us, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                      pc_time=true_t + delay(i))
        out.append((s, true_t))
    return out


def jitter(seed=1, base=0.003, spread=0.08, spike_every=200, spike=0.4):
    """Wi-Fi の遅れ:ふだん 3〜83ms でばらつき、ときどき 0.4 秒の大きな遅れ。"""
    rnd = random.Random(seed)

    def delay(i):
        if spike_every and i % spike_every == spike_every - 1:
            return spike
        return base + rnd.random() * spread
    return delay


class StickClockTest(unittest.TestCase):
    def errors(self, items, clock=None, skip_sec=2.0):
        clock = clock or StickClock(window_sec=20.0)
        errs = []
        t0 = items[0][1]
        for s, true_t in items:
            t = clock.add(s.stick_us, s.pc_time)
            if true_t - t0 >= skip_sec:     # 最初の 2 秒は基準を決めている途中
                errs.append(t - true_t)
        return errs, clock

    def test_jitter_within_10ms(self):
        errs, _ = self.errors(stream(6000, delay=jitter()))
        # 基準は遅れが一番小さいパケット(3ms 前後)なので、補正した時刻は本当の時刻より 3〜4ms 後になる
        self.assertLess(max(abs(e) for e in errs), 0.010)

    def test_clock_drift_100ppm(self):
        errs, _ = self.errors(stream(12000, delay=jitter(seed=2), ppm=100))     # 2 分
        self.assertLess(max(abs(e) for e in errs), 0.010)
        errs, _ = self.errors(stream(12000, delay=jitter(seed=3), ppm=-100))
        self.assertLess(max(abs(e) for e in errs), 0.010)

    def test_wraparound(self):
        start = U32 - 2_000_000                 # 2 秒後に一周する
        items = stream(1000, start_us=start, delay=jitter(seed=4, spike_every=0))
        self.assertLess(items[-1][0].stick_us, start)       # 本当に一周している
        clock = StickClock()
        times = [clock.add(s.stick_us, s.pc_time) for s, _ in items]
        settled = times[200:]                   # 基準が決まった後(最初の 2 秒は基準を決めている途中)
        self.assertTrue(all(b > a for a, b in zip(settled, settled[1:])))     # 一周しても時刻が戻らない
        self.assertAlmostEqual(settled[-1] - settled[0], 7.99, places=2)
        self.assertEqual(clock.restarts, 0)

    def test_late_packet_from_before_wrap(self):
        clock = StickClock()
        clock.add(U32 - 20_000, 100.000)
        clock.add(5_000, 100.026)              # 一周した後
        t = clock.add(U32 - 10_000, 100.020)   # 一周する前の分が遅れて届いた
        self.assertAlmostEqual(t, 100.010, places=3)
        self.assertEqual(clock.restarts, 0)

    def test_reboot_resets(self):
        before = stream(500, start_us=900_000_000, delay=jitter(seed=5, spike_every=0))
        after = stream(500, start_us=3_000_000, pc_start=1010.0, delay=jitter(seed=6, spike_every=0))
        clock = StickClock()
        for s, _ in before:
            clock.add(s.stick_us, s.pc_time)
        errs = []
        for k, (s, true_t) in enumerate(after):
            t = clock.add(s.stick_us, s.pc_time)
            if k >= 200:
                errs.append(t - true_t)
        self.assertEqual(clock.restarts, 1)
        self.assertLess(max(abs(e) for e in errs), 0.010)

    def test_reboot_with_time_ahead(self):
        """再起動の後の時刻が、たまたま前より先だった(戻らない)。基準が大きくずれ続けたら作り直す。"""
        clock = StickClock()
        for s, _ in stream(300, start_us=1_000_000):
            clock.add(s.stick_us, s.pc_time)
        later = stream(500, start_us=1_000_000 + 3_000_000 + 30_000_000, pc_start=1003.0)   # 時刻が 30 秒先へ
        for s, _ in later:
            clock.add(s.stick_us, s.pc_time)
        self.assertEqual(clock.restarts, 1)
        stall = stream(300, start_us=1_000_000)
        clock2 = StickClock()
        for k, (s, _) in enumerate(stall):
            clock2.add(s.stick_us, s.pc_time + (1.5 if k == 250 else 0.0))   # Wi-Fi が一度 1.5 秒止まっただけ
        self.assertEqual(clock2.restarts, 0)

    def test_reordering_and_loss(self):
        items = stream(3000, delay=jitter(seed=7, spike_every=0))
        rnd = random.Random(8)
        kept = [x for x in items if rnd.random() > 0.05]            # 5% 抜ける
        for i in range(0, len(kept) - 1, 37):                        # ときどき入れ替わって届く
            kept[i], kept[i + 1] = kept[i + 1], kept[i]
        errs, clock = self.errors(kept)
        self.assertLess(max(abs(e) for e in errs), 0.010)
        self.assertEqual(clock.restarts, 0)


class ImuSyncTest(unittest.TestCase):
    def test_counts_rate_delay_and_loss(self):
        sync = ImuSync()
        items = stream(500, delay=lambda i: 0.010)
        rnd = random.Random(9)
        kept = [s for s, _ in items if rnd.random() > 0.1]
        kept[10], kept[11] = kept[11], kept[10]
        kept.append(kept[-5])                                     # 重複(少し遅れて届いた)
        for s in kept:
            sync.add(s)
        now = items[-1][0].pc_time
        st = sync.status(now)
        self.assertTrue(st.receiving)
        self.assertGreater(st.rate, 80)
        self.assertLess(st.rate, 101)
        self.assertAlmostEqual(st.delay_ms, 0.0, delta=1.0)     # いつも同じ遅れなら、遅れの推定は 0
        self.assertEqual(st.lost, 500 - len(kept) + 1)
        self.assertEqual(st.out_of_order, 2)
        self.assertTrue(st.settled)
        self.assertFalse(sync.status(now + 5).receiving)

    def test_never_received(self):
        st = ImuSync().status(123.0)
        self.assertFalse(st.receiving)
        self.assertEqual((st.rate, st.count, st.delay_ms, st.settled), (0.0, 0, None, False))

    def test_buffer_between(self):
        sync = ImuSync(buffer=ImuBuffer(seconds=1.0))
        items = stream(300, delay=lambda i: 0.005)
        for s, _ in items:
            sync.add(s)
        buf = sync.buffer
        self.assertLessEqual(len(buf), 102)                       # 1 秒分だけ残る
        newest = buf.latest().t
        got = buf.between(newest - 0.105, newest)
        self.assertEqual(len(got), 11)
        self.assertTrue(all(a.t <= b.t for a, b in zip(got, got[1:])))
        self.assertEqual(buf.between(0.0, 1.0), [])

    def test_buffer_keeps_time_order_when_reordered(self):
        buf = ImuBuffer(seconds=10)
        sync = ImuSync(buffer=buf)
        items = [s for s, _ in stream(50)]
        items[5], items[6] = items[6], items[5]
        for s in items:
            sync.add(s)
        times = [c.t for c in buf.between(0, 1e9)]
        self.assertEqual(times, sorted(times))

    def test_camera_capture_time(self):
        self.assertEqual(camera_capture_time(10.0, 0.05), 9.95)
        self.assertEqual(camera_capture_time(10.0), 10.0 - config.CAMERA_LATENCY_SEC)

    def test_provisional_values(self):
        self.assertEqual(config.CAMERA_LATENCY_SEC, 0.0)        # 仮の値(camera_latency.py で測って入れる)
        self.assertGreater(config.IMU_BUFFER_SEC, 5.0)


class ImuSyncDeviceSwitchTest(unittest.TestCase):
    def test_switching_racket_rebuilds_clock(self):
        """RACKET2 → RACKET1 に切り替わったら、時刻合わせと連番を作り直す(時計が 0.3 秒遅れていても引きずらない)。"""
        sync = ImuSync()
        for s, _ in stream(200, start_us=0, pc_start=1000.0):
            sync.add(s)
        restarts = sync.clock.restarts
        other = stream(200, start_us=1_700_000, pc_start=1002.0, seq_start=5000)   # 別の時計(0.3 秒遅れ)・別の連番
        for s, _ in other:
            s.device_id = "RACKET1"
        items = [sync.add(s) for s, _ in other]
        self.assertEqual(sync.clock.restarts, restarts + 1)
        self.assertEqual(sync.lost, 0)              # 連番が飛んだのを抜けと数えない
        for item, (_, true_t) in zip(items, other):
            self.assertAlmostEqual(item.t, true_t, delta=0.01)

    def test_same_racket_does_not_restart(self):
        sync = ImuSync()
        for s, _ in stream(300):
            sync.add(s)
        self.assertEqual(sync.clock.restarts, 0)


if __name__ == "__main__":
    unittest.main()
