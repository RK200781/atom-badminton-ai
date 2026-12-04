# -*- coding: utf-8 -*-
"""偽物(mock.py)と組み合わせた、実機なしの通しテスト。待ち時間は短く差し替える。"""

import sys
import time
import unittest
from pathlib import Path
from unittest import mock as umock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import mock  # noqa: E402
from feeder import FIRE_CONFIRMED, Feeder  # noqa: E402
from launcher import Launcher  # noqa: E402
from motors import MotorController  # noqa: E402
from test_motors import wait_until  # noqa: E402

FAST = dict(ARDUINO_RESET_WAIT_SEC=0.0, ROLLER_SPINUP_SEC=0.2, FIRE_INTERVAL_SEC=0.5)


class FakeArduinoTest(unittest.TestCase):
    def test_fire_makes_detection_drop(self):
        ser = mock.FakeArduinoSerial()
        self.assertEqual(ser.readline(), b"1\r\n")
        ser.write(b"0,2\r\n")
        self.assertEqual(ser.speed, 2)
        ser.write(b"1\r\n")
        time.sleep(ser.SHOT_DELAY_SEC + 0.05)
        self.assertEqual(ser.readline(), b"0\r\n")

    def test_fire_ignored_when_speed_zero(self):
        ser = mock.FakeArduinoSerial()
        ser.write(b"1\r\n")
        time.sleep(ser.SHOT_DELAY_SEC + 0.05)
        self.assertEqual(ser.readline(), b"1\r\n")


class EndToEndMockTest(unittest.TestCase):
    def setUp(self):
        patcher = umock.patch.multiple(config, **FAST)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ser = mock.FakeArduinoSerial()
        self.port = mock.FakeCanPort()
        self.launcher = Launcher(MotorController(lambda: self.port), Feeder(lambda: self.ser))
        self.launcher.start()
        self.addCleanup(self.launcher.shutdown)

    def test_aim_moves_motors_and_fire_is_confirmed(self):
        self.assertTrue(wait_until(lambda: self.launcher.status().motors.current_yaw is not None))
        self.launcher.aim(0.0, 0.0)
        self.assertTrue(wait_until(lambda: self.launcher.status().shuttle is True))

        self.launcher.set_speed(1)
        sent, reasons = self.launcher.fire()
        self.assertFalse(sent)
        self.assertTrue(any("回転待ち" in r for r in reasons))

        self.assertTrue(wait_until(lambda: self.launcher.status().fire_reasons == []), self.launcher.status())
        sent, reasons = self.launcher.fire()
        self.assertTrue(sent, reasons)
        self.assertTrue(wait_until(lambda: self.launcher.status().feeder.fire_result == FIRE_CONFIRMED))
        self.assertIs(self.launcher.status().shuttle, False)

    def test_shutdown_sends_stop_and_closes_everything(self):
        self.launcher.set_speed(3)
        self.launcher.shutdown()
        self.assertEqual(self.ser.written[-1], b"0,0\r\n")
        self.assertFalse(self.ser.is_open)
        self.assertTrue(self.port.closed)
        self.assertFalse(self.launcher.motors.running)

    def test_can_failure_then_restart(self):
        self.launcher.shutdown()
        ports = [mock.FakeCanPort(fail_after_sec=0.1), mock.FakeCanPort()]
        launcher = Launcher(MotorController(lambda: ports.pop(0)), Feeder(mock.FakeArduinoSerial))
        launcher.start()
        try:
            self.assertTrue(wait_until(lambda: not launcher.status().motors.running))
            self.assertIn("通信エラー", launcher.status().motors.error)
            self.assertTrue(any("保持ループ" in r for r in launcher.status().fire_reasons))
            launcher.restart_motors()
            self.assertTrue(launcher.status().motors.running)
        finally:
            launcher.shutdown()



class FakeMotorControlTest(unittest.TestCase):
    """偽物のモーター(電流に比例した速さで回る)と、電流による制御の組み合わせ。"""

    def run_motors(self, port, seconds, target=None):
        motors = MotorController(lambda: port)
        motors.start()
        try:
            self.assertTrue(wait_until(lambda: len(port.sent) > 0))   # 制御が始まってから
            if target is not None:
                motors.set_target(*target)
            time.sleep(seconds)
            return motors.state(), motors
        finally:
            motors.shutdown()

    def test_start_does_not_move(self):
        port = mock.FakeCanPort(initial_yaw_deg=5.0, initial_pitch_deg=-14.9)
        state, _ = self.run_motors(port, 0.5)
        self.assertAlmostEqual(port.angle(config.PITCH_ID) - config.PITCH_ORIGIN_DEG, -14.9, delta=0.5)
        self.assertAlmostEqual(port.angle(config.YAW_ID) - config.YAW_ORIGIN_DEG, 5.0, delta=0.5)

    def test_aim_reaches_target(self):
        port = mock.FakeCanPort(initial_yaw_deg=0.0, initial_pitch_deg=0.0)
        state, _ = self.run_motors(port, 1.5, target=(10.0, -10.0))   # 15°/s で近づくので 1 秒ほどかかる
        self.assertAlmostEqual(state.current_yaw, 10.0, delta=1.0)
        self.assertAlmostEqual(state.current_pitch, -10.0, delta=1.0)

    def test_one_turn_offset_does_not_spin(self):
        port = mock.FakeCanPort(initial_yaw_deg=3.0, initial_pitch_deg=-5.0, turn_offset_deg=360.0)
        state, _ = self.run_motors(port, 0.5)
        self.assertAlmostEqual(port.angle(config.PITCH_ID) - config.PITCH_ORIGIN_DEG, -5.0, delta=0.5)
        self.assertAlmostEqual(state.current_pitch, -5.0, delta=0.5)

    def test_reversed_motor_is_stopped_by_safety(self):
        # 電流の向きが逆のモーター:目標から離れていくので、安全装置が止めて電流 0 にする
        port = mock.FakeCanPort(initial_yaw_deg=0.0, initial_pitch_deg=0.0, reversed_ids=[config.PITCH_ID])
        motors = MotorController(lambda: port)
        motors.start()
        try:
            self.assertTrue(wait_until(lambda: len(port.sent) > 0))
            motors.set_target(0.0, 5.0)
            self.assertTrue(wait_until(lambda: not motors.running, timeout=5.0))
            self.assertIn("PITCH_CURRENT_SIGN", motors.error)
            self.assertIn("逆向き", motors.error)
            # 範囲の外まで押し続けていない(ソフトリミットと安全装置)
            self.assertGreater(port.angle(config.PITCH_ID) - config.PITCH_ORIGIN_DEG, -40.0)
        finally:
            motors.shutdown()


if __name__ == "__main__":
    unittest.main()
