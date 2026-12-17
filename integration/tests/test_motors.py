# -*- coding: utf-8 -*-
"""motors.py のテスト(電流による制御、範囲、安全装置、CAN フレーム、エラーからの再開)。"""

import struct
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from motors import (  # noqa: E402
    PITCH, YAW, MotorController, TrackingError, clamp_angle, decode_feedback, encode_current, hold_current,
    move_toward, window_velocity, wrap_deg,
)


def feedback_frame(motor_id, motor_angle_deg):
    raw = int(round(motor_angle_deg * 10))
    return (config.CAN_FEEDBACK_FUNCTION_ID << 8) | motor_id, struct.pack(">hhhbb", raw, 0, 0, 25, 0)


class RecordingPort:
    """送ったフレームを記録する。angles を渡すと、その絶対角度のフィードバックを返し続ける。"""

    def __init__(self, fail_on_send=False, angles=None):
        self.sent = []
        self.fail_on_send = fail_on_send
        self.closed = False
        self.angles = angles
        self._order = [config.YAW_ID, config.PITCH_ID]

    def send(self, arbitration_id, data):
        if self.fail_on_send:
            raise IOError("テスト用の通信エラー")
        self.sent.append((arbitration_id, data))

    def recv(self, timeout):
        if self.angles is None:
            time.sleep(timeout)
            return None
        time.sleep(min(timeout, 0.002))
        motor_id = self._order[0]
        self._order.reverse()
        return feedback_frame(motor_id, self.angles[motor_id])

    def shutdown(self):
        self.closed = True


def port_at_origin(**kwargs):
    return RecordingPort(angles={config.YAW_ID: config.YAW_ORIGIN_DEG, config.PITCH_ID: config.PITCH_ORIGIN_DEG},
                         **kwargs)


def sent_amps(port):
    """最後に送った電流 {モーターID: A}。"""
    return {arbitration_id & 0xFF: struct.unpack(">i", data)[0] / 1000.0 for arbitration_id, data in port.sent}


def wait_until(predicate, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class ClampAngleTest(unittest.TestCase):
    def test_inside_range(self):
        self.assertEqual(clamp_angle(YAW, 10.0), (10.0, False))
        self.assertEqual(clamp_angle(YAW, 60.0), (60.0, False))
        self.assertEqual(clamp_angle(PITCH, -50.0), (-50.0, False))

    def test_outside_range(self):
        self.assertEqual(clamp_angle(YAW, 70.0), (60.0, True))
        self.assertEqual(clamp_angle(YAW, -61.0), (-60.0, True))
        self.assertEqual(clamp_angle(PITCH, 31.0), (30.0, True))
        self.assertEqual(clamp_angle(PITCH, -52.0), (-50.0, True))

    def test_names_and_ids(self):
        self.assertEqual((YAW.name, YAW.motor_id, YAW.origin_deg), ("yaw", 105, 180.0))
        self.assertEqual((PITCH.name, PITCH.motor_id, PITCH.origin_deg), ("pitch", 104, 165.0))


class MathTest(unittest.TestCase):
    def test_wrap_deg(self):
        self.assertAlmostEqual(wrap_deg(5.0), 5.0)
        self.assertAlmostEqual(wrap_deg(365.0), 5.0)
        self.assertAlmostEqual(wrap_deg(-355.0), 5.0)
        self.assertAlmostEqual(wrap_deg(190.0), -170.0)

    def test_move_toward(self):
        self.assertEqual(move_toward(0.0, 10.0, 1.5), 1.5)
        self.assertEqual(move_toward(0.0, -10.0, 1.5), -1.5)
        self.assertEqual(move_toward(9.0, 10.0, 1.5), 10.0)
        self.assertEqual(move_toward(3.0, 3.0, 1.5), 3.0)

    def test_hold_current(self):
        # ばね:KP × 2°
        self.assertAlmostEqual(hold_current(PITCH, 0.0, 2.0, 0.0), PITCH.kp * 2.0)
        # ダンパ:動いている向きと逆
        self.assertAlmostEqual(hold_current(PITCH, 0.0, 0.0, 100.0), -PITCH.kd * 100.0)
        # 積分で足す電流
        self.assertAlmostEqual(hold_current(PITCH, 0.0, 0.0, 0.0, 0.25), 0.25)
        # 上限
        self.assertAlmostEqual(hold_current(PITCH, 0.0, 20.0, 0.0), config.PITCH_MAX_CURRENT_A)
        self.assertAlmostEqual(hold_current(YAW, 0.0, -20.0, 0.0), -config.YAW_MAX_CURRENT_A)

    def test_soft_limit(self):
        # 範囲の外にいるときは、さらに外へは押さない(内へ戻す向きは押す)
        self.assertEqual(hold_current(PITCH, -51.0, -60.0, 0.0), 0.0)
        self.assertGreater(hold_current(PITCH, -51.0, -40.0, 0.0), 0.0)
        self.assertEqual(hold_current(YAW, 61.0, 70.0, 0.0), 0.0)
        self.assertLess(hold_current(YAW, 61.0, 50.0, 0.0), 0.0)


class VelocityTest(unittest.TestCase):
    def test_steady_motion(self):
        history = [(i * 0.01, i * 0.2) for i in range(10)]   # 20°/s
        self.assertAlmostEqual(window_velocity(history, 0.04), 20.0)

    def test_burst_does_not_spike(self):
        # 角度がまとめて届く(同じ時刻に 2 つ)ことがあっても、大きな値にならない
        history = [(0.00, 0.0), (0.02, 0.4), (0.04, 0.8), (0.0401, 1.0), (0.0402, 1.2)]
        v = window_velocity(history, 0.04)
        self.assertIsNotNone(v)
        self.assertLess(abs(v), 40.0)

    def test_not_enough(self):
        self.assertIsNone(window_velocity([(0.0, 1.0)], 0.04))
        self.assertIsNone(window_velocity([(0.0, 1.0), (0.0, 1.1)], 0.04))


class FrameTest(unittest.TestCase):
    def test_current_frame_matches_notebook(self):
        # ノートブックの send_current():ID = (1 << 8) | モーターID、データ = A×1000 の int32(ビッグエンディアン)
        arbitration_id, data = encode_current(105, 0.5)
        self.assertEqual(arbitration_id, 0x169)
        self.assertEqual(data.hex(" "), "00 00 01 f4")
        arbitration_id, data = encode_current(104, -1.3)
        self.assertEqual(arbitration_id, 0x168)
        self.assertEqual(data.hex(" "), "ff ff fa ec")

    def test_current_is_limited(self):
        self.assertEqual(encode_current(105, 999.0)[1], struct.pack(">i", 60000))

    def test_decode_feedback(self):
        self.assertEqual(decode_feedback(*feedback_frame(104, 160.5)), (104, 160.5))
        motor_id, angle = decode_feedback(*feedback_frame(105, -3.2))
        self.assertEqual(motor_id, 105)
        self.assertAlmostEqual(angle, -3.2)

    def test_decode_ignores_other_frames(self):
        self.assertIsNone(decode_feedback(*encode_current(105, 0.5)))
        self.assertIsNone(decode_feedback((0x29 << 8) | 105, b"\x00\x01"))


class ControlStepTest(unittest.TestCase):
    """CAN スレッドは動かさず、時計を進めながら _control_step() を呼ぶ。"""

    def setUp(self):
        self.now = [100.0]
        self.port = RecordingPort()
        self.motors = MotorController(lambda: self.port, clock=lambda: self.now[0])
        self.motors._port = self.port

    def feed(self, yaw_motor_deg, pitch_motor_deg):
        self.motors._handle_frame(*feedback_frame(105, yaw_motor_deg))
        self.motors._handle_frame(*feedback_frame(104, pitch_motor_deg))

    def step(self, yaw_motor_deg, pitch_motor_deg, dt=0.01):
        self.now[0] += dt
        self.feed(yaw_motor_deg, pitch_motor_deg)
        self.port.sent.clear()
        self.motors._control_step()
        return sent_amps(self.port)

    def start_at(self, yaw_motor_deg, pitch_motor_deg):
        self.feed(yaw_motor_deg, pitch_motor_deg)
        self.motors._hold_from_current()

    def test_start_holds_current_position(self):
        # 起動しただけでは動かない:目標 = 現在角なので、電流は 0
        self.start_at(185.9, 150.1)
        state = self.motors.state()
        self.assertAlmostEqual(state.target_yaw, 5.9)
        self.assertAlmostEqual(state.target_pitch, -14.9)
        for _ in range(5):
            amps = self.step(185.9, 150.1)
            self.assertAlmostEqual(amps[105], 0.0)
            self.assertAlmostEqual(amps[104], 0.0)

    def test_one_turn_off_reading_does_not_spin(self):
        # モーターが一周ずれた角度(545°、-195°)を返しても、原点からの角度は +5°、0° として扱う
        self.start_at(545.0, 165.0 - 360.0)
        state = self.motors.state()
        self.assertAlmostEqual(state.current_yaw, 5.0)
        self.assertAlmostEqual(state.current_pitch, 0.0)
        amps = self.step(545.0, -195.0)
        self.assertEqual(amps, {105: 0.0, 104: 0.0})
        # 少し目標を変えても、出す電流は小さい(一周ぶんの差で大きな電流を出さない)
        self.motors.set_target(6.0, 1.0)
        amps = self.step(545.0, -195.0, dt=0.1)
        self.assertAlmostEqual(amps[105], YAW.kp * 1.0 + YAW.ki * 1.0 * 0.1)
        self.assertAlmostEqual(amps[104], PITCH.kp * 1.0 + PITCH.ki * 1.0 * 0.1)

    def test_target_is_approached_slowly(self):
        self.start_at(180.0, 165.0)
        self.motors.set_target(30.0, 0.0)
        self.step(180.0, 165.0, dt=0.1)
        ramp = self.motors._ctrl["yaw"].ramp
        self.assertAlmostEqual(ramp, config.TARGET_SLEW_RATE_DEG_S * 0.1)
        # 最終の目標角は、そのまま見える(狙いが合ったかの判定に使う)
        self.assertEqual(self.motors.state().target_yaw, 30.0)

    def test_integral_removes_steady_offset(self):
        # 重さで目標から 2° 下がったまま止まっている → 積分で電流が少しずつ増える(上限まで)
        self.start_at(180.0, 165.0)
        self.motors.set_target(0.0, 2.0)
        first = self.step(180.0, 165.0, dt=1.0)[104]   # 目標へ近づく(ランプ)
        amps = [self.step(180.0, 165.0, dt=0.1)[104] for _ in range(100)]
        self.assertGreater(amps[10], first)
        self.assertAlmostEqual(self.motors._ctrl["pitch"].integral, config.PITCH_KI_MAX_A)
        self.assertLessEqual(amps[-1], config.PITCH_MAX_CURRENT_A)

    def test_out_of_range_target_is_clamped(self):
        self.start_at(180.0, 165.0)
        self.motors.set_target(70.0, -60.0)
        with self.assertLogs("launcher.motors", level="WARNING") as logs:
            self.step(180.0, 165.0)
        self.assertEqual(len(logs.records), 2)
        # 丸めた値が目標角に書き戻され、逆向きのキーですぐ戻れる
        state = self.motors.state()
        self.assertEqual((state.target_yaw, state.target_pitch), (60.0, -50.0))

    def test_current_sign_and_direction(self):
        # 目標が上(+)なら + の電流(向きの補正 +1 のとき)
        self.start_at(180.0, 165.0)
        self.motors.set_target(0.0, 5.0)
        amps = self.step(180.0, 165.0, dt=0.2)
        self.assertGreater(amps[104], 0.0)
        self.assertEqual(amps[105], 0.0)

    def test_tracking_error_stops(self):
        # 目標へ電流を出しているのに、モーターがついてこない(または逆に動く)
        self.start_at(180.0, 165.0)
        self.motors.set_target(0.0, 25.0)
        with self.assertRaises(TrackingError) as cm:
            for _ in range(100):
                self.step(180.0, 165.0, dt=0.1)
        self.assertIn("pitch", str(cm.exception))
        self.assertIn("PITCH_CURRENT_SIGN", str(cm.exception))

    def test_moving_away_while_pushing_stops_quickly(self):
        # 目標(上)へ押しているのに、下へ速く動いていく(電流の向きが逆)→ 0.2 秒ほどで止める
        self.start_at(180.0, 165.0)
        self.motors.set_target(0.0, 10.0)
        pitch = 165.0
        with self.assertRaises(TrackingError) as cm:
            for _ in range(40):
                pitch -= 0.5          # 50°/s で離れていく
                self.step(180.0, pitch, dt=0.01)
        self.assertIn("逆向き", str(cm.exception))
        self.assertGreater(pitch - 165.0, -15.0)   # 端まで回る前に止まる

    def test_moving_toward_target_is_not_stopped(self):
        self.start_at(180.0, 165.0)
        self.motors.set_target(0.0, 10.0)
        pitch = 165.0
        for _ in range(100):
            pitch = min(pitch + 0.15, 175.0)   # 目標へ向かって動いている
            self.step(180.0, pitch, dt=0.01)

    def test_lost_feedback_sends_zero_then_errors(self):
        self.start_at(180.0, 165.0)
        self.motors.set_target(5.0, 5.0)
        self.step(180.0, 165.0, dt=0.2)
        self.port.sent.clear()
        self.now[0] += config.ANGLE_STALE_SEC + 0.1   # 角度が古くなる
        self.motors._control_step()
        self.assertEqual(sent_amps(self.port), {105: 0.0, 104: 0.0})
        self.now[0] += config.FEEDBACK_LOST_SEC + 0.1
        with self.assertRaises(ConnectionError):
            self.motors._control_step()


class MotorControllerTest(unittest.TestCase):
    def test_nudge(self):
        motors = MotorController(RecordingPort)
        motors.nudge(2.0, -2.0)
        motors.nudge(2.0, -2.0)
        state = motors.state()
        self.assertEqual((state.target_yaw, state.target_pitch), (4.0, -4.0))

    def test_current_angle_from_feedback_and_stale(self):
        now = [10.0]
        motors = MotorController(RecordingPort, clock=lambda: now[0])
        motors._handle_frame(*feedback_frame(105, 190.0))
        motors._handle_frame(*feedback_frame(104, 160.0))
        state = motors.state()
        self.assertAlmostEqual(state.current_yaw, 10.0)
        self.assertAlmostEqual(state.current_pitch, -5.0)
        now[0] += config.ANGLE_STALE_SEC + 0.1
        self.assertIsNone(motors.state().current_yaw)

    def test_hold_here(self):
        motors = MotorController(RecordingPort, clock=lambda: 1.0)
        motors.set_target(30.0, 20.0)
        motors._handle_frame(*feedback_frame(105, 185.0))
        motors._handle_frame(*feedback_frame(104, 160.0))
        self.assertTrue(motors.hold_here())
        state = motors.state()
        self.assertAlmostEqual(state.target_yaw, 5.0)
        self.assertAlmostEqual(state.target_pitch, -5.0)
        self.assertAlmostEqual(motors._ctrl["yaw"].ramp, 5.0)   # 近づける途中の目標もその場に

    def test_hold_here_without_feedback_keeps_target(self):
        motors = MotorController(RecordingPort)
        motors.set_target(30.0, 20.0)
        self.assertFalse(motors.hold_here())
        state = motors.state()
        self.assertEqual((state.target_yaw, state.target_pitch), (30.0, 20.0))

    def test_nothing_is_sent_before_feedback(self):
        port = RecordingPort()  # フィードバックが来ない
        motors = MotorController(lambda: port)
        motors.start()
        try:
            time.sleep(0.3)
            self.assertEqual(port.sent, [])
            self.assertTrue(wait_until(lambda: not motors.running, timeout=config.STARTUP_FEEDBACK_TIMEOUT_SEC + 1))
            self.assertIn("角度が届きません", motors.error)
        finally:
            motors.shutdown()
        # 止まるときは電流 0 だけを送る
        self.assertTrue(all(struct.unpack(">i", d)[0] == 0 for _, d in port.sent))

    def test_start_sends_zero_current_at_current_position(self):
        port = RecordingPort(angles={105: 185.9, 104: 150.1})
        motors = MotorController(lambda: port)
        motors.start()
        try:
            self.assertTrue(wait_until(lambda: len(port.sent) >= 10))
            self.assertEqual(sent_amps(port), {105: 0.0, 104: 0.0})
        finally:
            motors.shutdown()

    def test_trace_file(self):
        import csv
        import tempfile
        import motors as motors_module
        with tempfile.TemporaryDirectory() as d:
            old = motors_module.TRACE_DIR
            motors_module.TRACE_DIR = Path(d)
            try:
                port = port_at_origin()
                motors = MotorController(lambda: port, trace=True)
                motors.start()
                self.assertTrue(wait_until(lambda: len(port.sent) >= 10))
                motors.shutdown()
            finally:
                motors_module.TRACE_DIR = old
            with open(motors.trace_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertIn("pitch_amps", rows[0])
        self.assertGreater(len(rows), 3)

    def test_error_stops_loop_and_restart_works(self):
        ports = [port_at_origin(fail_on_send=True), port_at_origin()]
        motors = MotorController(lambda: ports.pop(0))
        motors.start()
        try:
            self.assertTrue(wait_until(lambda: not motors.running))
            self.assertIn("テスト用の通信エラー", motors.error)
            self.assertFalse(motors.state().running)

            motors.restart()
            self.assertTrue(motors.running)
            self.assertIsNone(motors.error)
            good_port = motors._port
            self.assertTrue(wait_until(lambda: len(good_port.sent) >= 4))
        finally:
            motors.shutdown()
        self.assertFalse(motors.running)
        self.assertTrue(good_port.closed)

    def test_loop_runs_and_shutdown_sends_zero(self):
        port = port_at_origin()
        motors = MotorController(lambda: port)
        motors.set_target(10.0, 10.0)
        motors.start()
        self.assertTrue(wait_until(lambda: len(port.sent) >= 2))
        time.sleep(0.30)
        motors.shutdown()
        # 5ms 周期で yaw・pitch の2フレームずつ(PC の時間の精度で遅くなることもあるので、ゆるく見る)
        self.assertGreaterEqual(len(port.sent), 20)
        # 最後は両方に電流 0
        last_two = {a & 0xFF: struct.unpack(">i", d)[0] for a, d in port.sent[-2:]}
        self.assertEqual(last_two, {105: 0, 104: 0})
        self.assertTrue(port.closed)
        self.assertFalse(motors.running)



class CanInterfaceTest(unittest.TestCase):
    """--can-interface(slcan / pcan)。"""

    def test_channel_for(self):
        self.assertEqual(config.can_channel_for("slcan", "COM4@115200"), "COM4@115200")
        self.assertEqual(config.can_channel_for("pcan", "COM4@115200"), "PCAN_USBBUS1")   # 既定のままなら PCAN の 1 台目
        self.assertEqual(config.can_channel_for("pcan", "PCAN_USBBUS2"), "PCAN_USBBUS2")

    def test_args(self):
        import auto_main
        import main as manual
        a = auto_main.parse_args(["--can-interface", "pcan"])
        self.assertEqual((a.can_interface, config.can_channel_for(a.can_interface, a.can_channel)),
                         ("pcan", "PCAN_USBBUS1"))
        self.assertEqual(auto_main.parse_args([]).can_interface, "slcan")
        self.assertEqual(manual.parse_args(["--can-interface", "pcan"]).can_interface, "pcan")
        with self.assertRaises(SystemExit):
            auto_main.parse_args(["--can-interface", "socketcan"])

if __name__ == "__main__":
    unittest.main()
