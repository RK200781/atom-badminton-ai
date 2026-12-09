# -*- coding: utf-8 -*-
"""音声で発射機を操作する部分(voice_control.py、auto_main.py --voice)のテスト。実機・Whisper は使わない。"""

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from voice.commands import CommandResult, NONE, START, STOP, LABELS  # noqa: E402
from voice_control import VoiceControl  # noqa: E402


class FakeLauncher:
    def __init__(self, speed=0, locked=False, running=True):
        self.speed, self.locked, self.running = speed, locked, running
        self.calls = []

    def status(self):
        return SimpleNamespace(feeder=SimpleNamespace(speed=self.speed), locked=self.locked,
                               motors=SimpleNamespace(running=self.running))

    def restart_motors(self):
        self.calls.append("restart")
        self.running = True

    def stop(self):
        self.calls.append("stop")
        self.speed, self.locked = 0, True

    def set_speed(self, speed):
        self.calls.append(f"speed {speed}")
        self.speed = speed
        if speed in (1, 2, 3):
            self.locked = False


class FakeController:
    def __init__(self):
        self.aim_enabled = self.fire_enabled = self.speed_pending = False

    def enable_auto(self, why, pick_speed=False):
        self.aim_enabled = self.fire_enabled = True
        self.speed_pending = pick_speed

    def disable(self, why):
        self.aim_enabled = self.fire_enabled = self.speed_pending = False


def result(kind, text=None, latency=0.9, dropped_reason=""):
    text = text or {START: "スタート", STOP: "ストップ", NONE: "ナイス"}[kind]
    return SimpleNamespace(command=CommandResult(kind, matched=text if kind != NONE else ""), text=text,
                           latency_sec=latency, dropped_reason=dropped_reason, dropped=bool(dropped_reason))


class VoiceControlTest(unittest.TestCase):
    def setUp(self):
        self.launcher = FakeLauncher()
        self.controller = FakeController()
        self.vc = VoiceControl(self.launcher, self.controller)

    def test_stop_then_start_restores_speed(self):
        self.launcher.set_speed(2)
        self.vc.observe(self.launcher.status())
        self.controller.enable_auto("テスト")
        a = self.vc.handle(result(STOP), camera_ok=True)
        self.assertTrue(a.accepted)
        self.assertEqual((self.launcher.speed, self.launcher.locked), (0, True))
        self.assertFalse(self.controller.aim_enabled or self.controller.fire_enabled)
        a = self.vc.handle(result(START), camera_ok=True)
        self.assertTrue(a.accepted, a.detail)
        self.assertEqual((self.launcher.speed, self.launcher.locked), (2, False))
        self.assertTrue(self.controller.aim_enabled and self.controller.fire_enabled)
        self.assertIn("強さ 2", a.detail)

    def test_speed_remembered_when_stopped_by_space_or_key5(self):
        self.launcher.set_speed(3)
        self.vc.observe(self.launcher.status())
        self.launcher.stop()                    # スペースキー
        self.vc.observe(self.launcher.status())
        self.assertTrue(self.vc.handle(result(START), camera_ok=True).accepted)
        self.assertEqual(self.launcher.speed, 3)
        self.launcher.set_speed(0)              # 5 キー(ローラー停止)
        self.vc.observe(self.launcher.status())
        self.assertTrue(self.vc.handle(result(START), camera_ok=True).accepted)
        self.assertEqual(self.launcher.speed, 3)

    def test_start_without_speed_picks_it_automatically(self):
        # 一度も強さを設定していなくても、そのまま始める(強さは人を見つけたら自動で決める)
        a = self.vc.handle(result(START), camera_ok=True)
        self.assertTrue(a.accepted, a.detail)
        self.assertIn("自動で決めます", a.detail)
        self.assertEqual(self.launcher.calls, [])
        self.assertTrue(self.controller.fire_enabled and self.controller.speed_pending)
        # 前に使った強さがあれば、それに戻す(自動では決めない)
        self.vc.handle(result(STOP), camera_ok=True)
        self.launcher.set_speed(3)
        self.vc.observe(self.launcher.status())
        self.launcher.stop()
        a = self.vc.handle(result(START), camera_ok=True)
        self.assertFalse(self.controller.speed_pending)
        self.assertEqual(self.launcher.speed, 3)

    def test_start_restarts_stopped_motors(self):
        # 角度が届かなくなってモーターの制御が止まっていても、R キーと同じく再開してから始める
        self.launcher.set_speed(1)
        self.launcher.running = False
        a = self.vc.handle(result(START), camera_ok=True)
        self.assertTrue(a.accepted, a.detail)
        self.assertIn("再開", a.detail)
        self.assertIn("restart", self.launcher.calls)
        self.assertTrue(self.controller.fire_enabled)

    def test_start_refused_without_camera(self):
        self.launcher.set_speed(1)
        a = self.vc.handle(result(START), camera_ok=False)
        self.assertFalse(a.accepted)
        self.assertIn("カメラ", a.detail)
        self.assertFalse(self.controller.fire_enabled)

    def test_old_start_refused_but_old_stop_accepted(self):
        self.launcher.set_speed(2)
        late = config.VOICE_START_MAX_LATENCY_SEC + 0.5
        a = self.vc.handle(result(START, latency=late), camera_ok=True)
        self.assertFalse(a.accepted)
        self.assertIn("秒たっていた", a.detail)
        self.assertFalse(self.controller.fire_enabled)
        a = self.vc.handle(result(STOP, latency=late), camera_ok=True)
        self.assertTrue(a.accepted)
        self.assertEqual(self.launcher.calls[-1], "stop")

    def test_stop_always_works_even_without_speed(self):
        a = self.vc.handle(result(STOP), camera_ok=False)
        self.assertTrue(a.accepted)
        self.assertEqual(self.launcher.calls, ["stop"])

    def test_non_commands_and_dropped_are_ignored(self):
        self.launcher.set_speed(2)
        self.assertIsNone(self.vc.handle(result(NONE), camera_ok=True))
        self.assertIsNone(self.vc.handle(result(START, dropped_reason="雑音から作られがちな文"), camera_ok=True))
        self.assertEqual(self.launcher.calls, ["speed 2"])
        self.assertEqual(self.vc.history, [])

    def test_history_is_short(self):
        for _ in range(8):
            self.vc.handle(result(STOP), camera_ok=True)
        self.assertEqual(len(self.vc.history), 5)


class RealLauncherTest(unittest.TestCase):
    """偽物のモーター・Arduino(mock.py)の本物の Launcher と AutoController で、声の指示が通るか。"""

    def test_start_picks_speed_when_person_found(self):
        import mock
        import tempfile
        from auto_controller import AutoController
        from feeder import Feeder
        from launcher import Launcher
        from motors import MotorController
        from shots import ShotLog
        launcher = Launcher(MotorController(mock.FakeCanPort), Feeder(mock.FakeArduinoSerial))
        launcher.start()
        self.addCleanup(launcher.shutdown)
        deadline = time.monotonic() + 5
        while not launcher.status().motors.running and time.monotonic() < deadline:
            time.sleep(0.05)
        with tempfile.TemporaryDirectory() as d:
            controller = AutoController(launcher, ShotLog(Path(d), "t"))
            vc = VoiceControl(launcher, controller)
            a = vc.handle(result(START), camera_ok=True)
            self.assertTrue(a.accepted, a.detail)
            self.assertEqual(launcher.status().feeder.speed, 0)
            self.assertTrue(controller.tick(None).speed_pending)        # 人がいないうちは決めない
            person = SimpleNamespace(X=0.0, Z=600.0, timestamp=1.0, method="test")
            st = controller.tick(person)
            self.assertFalse(st.speed_pending)
            expected, _ = controller.model.choose_speed(*st.person, controller.arc)
            self.assertEqual(launcher.status().feeder.speed, expected)
            self.assertIn(expected, (1, 2, 3))
            self.assertFalse(launcher.status().locked)

    def test_stop_then_start_after_motor_error(self):
        """通信エラーでモーターの制御が止まった後でも、ストップ → スタートで R キーなしに再開する。"""
        import mock
        import tempfile
        from auto_controller import AutoController
        from feeder import Feeder
        from launcher import Launcher
        from motors import MotorController
        from shots import ShotLog
        ports = [mock.FakeCanPort(fail_after_sec=0.5), mock.FakeCanPort()]
        launcher = Launcher(MotorController(lambda: ports.pop(0)), Feeder(mock.FakeArduinoSerial))
        launcher.start()
        self.addCleanup(launcher.shutdown)
        deadline = time.monotonic() + 5
        while (launcher.status().motors.error is None or launcher.status().motors.running) \
                and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(launcher.status().motors.running)
        with tempfile.TemporaryDirectory() as d:
            controller = AutoController(launcher, ShotLog(Path(d), "t"))
            vc = VoiceControl(launcher, controller)
            launcher.set_speed(2)
            vc.observe(launcher.status())
            self.assertTrue(vc.handle(result(STOP), camera_ok=True).accepted)
            a = vc.handle(result(START), camera_ok=True)
            self.assertTrue(a.accepted, a.detail)
            deadline = time.monotonic() + 5
            while not launcher.status().motors.running and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(launcher.status().motors.running)
            self.assertEqual(launcher.status().feeder.speed, 2)
            self.assertTrue(controller.aim_enabled and controller.fire_enabled)

    def test_with_mock_launcher(self):
        import mock
        from auto_controller import AutoController
        from feeder import Feeder
        from launcher import Launcher
        from motors import MotorController
        from shots import ShotLog
        import tempfile
        launcher = Launcher(MotorController(mock.FakeCanPort), Feeder(mock.FakeArduinoSerial))
        launcher.start()
        self.addCleanup(launcher.shutdown)
        deadline = time.monotonic() + 5
        while not launcher.status().motors.running and time.monotonic() < deadline:
            time.sleep(0.05)
        with tempfile.TemporaryDirectory() as d:
            controller = AutoController(launcher, ShotLog(Path(d), "t"))
            vc = VoiceControl(launcher, controller)
            launcher.set_speed(2)
            vc.observe(launcher.status())
            self.assertTrue(vc.handle(result(STOP), camera_ok=True).accepted)
            self.assertTrue(launcher.status().locked)
            self.assertEqual(launcher.status().feeder.speed, 0)
            a = vc.handle(result(START), camera_ok=True)
            self.assertTrue(a.accepted, a.detail)
            self.assertFalse(launcher.status().locked)
            self.assertEqual(launcher.status().feeder.speed, 2)
            self.assertTrue(controller.aim_enabled and controller.fire_enabled)


class ChooseSpeedTest(unittest.TestCase):
    def test_weakest_speed_that_reaches(self):
        from aiming import AimModel
        m = AimModel()
        picks = [m.choose_speed(0.0, z)[0] for z in (300.0, 600.0, 900.0, 1200.0, 3000.0)]
        self.assertEqual(picks, sorted(picks))          # 遠いほど強く(弱くはならない)
        self.assertEqual(m.choose_speed(0.0, 100000.0)[0], 3)   # どれでも届かない → 一番強い
        for z in (300.0, 600.0, 900.0):
            speed, why = m.choose_speed(0.0, z)
            sol = m.solve(0.0, z, speed)
            if "届く一番弱い" in why:
                self.assertFalse(any("届きません" in w or "近すぎ" in w for w in sol.warnings))
                weaker = [s for s in (1, 2, 3) if s < speed]
                for s in weaker:                         # それより弱い強さでは届かない
                    ws = m.solve(0.0, z, s)
                    ok = (ws.pitch_deg is not None and not any("届きません" in w or "近すぎ" in w for w in ws.warnings)
                          and abs(ws.predicted_distance_cm - ws.target_distance_cm) <= config.AUTO_SPEED_TOLERANCE_CM)
                    self.assertFalse(ok)


class AutoMainVoiceTest(unittest.TestCase):
    def test_args(self):
        import auto_main
        args = auto_main.parse_args([])
        self.assertFalse(args.voice)
        args = auto_main.parse_args(["--voice", "--voice-model", "small", "--voice-device", "cpu"])
        self.assertEqual((args.voice, args.voice_model, args.voice_device, args.voice_device_id),
                         (True, "small", "cpu", "RACKET2"))

    def test_screen_lines(self):
        import datetime
        import auto_main
        from voice.udp_receiver import UdpReceiverStatus
        from voice.transcriber import TranscriberStatus
        vs = SimpleNamespace(receiver=UdpReceiverStatus(receiving=True, peer="192.168.11.8", audio_rate=50,
                                                        device_id="RACKET2"),
                             whisper=TranscriberStatus("準備完了", "m", "cuda", "", 0, 0, 0), segment_active=False)
        vc = VoiceControl(FakeLauncher(speed=2), FakeController())
        vc.observe(vc.launcher.status())
        r = result(STOP)
        r.wall_time = datetime.datetime.now()
        r.command = CommandResult(STOP, matched="ストップ")
        vc.handle(r, camera_ok=True)
        text = "\n".join(t for t, _ in auto_main.voice_screen_lines(vs, vc, r))
        self.assertIn("受信中 192.168.11.8", text)
        self.assertIn("「ストップ」→ " + LABELS[STOP], text)
        self.assertIn("音声でストップ: 停止しました", text)

    def test_start_voice_reports_busy_port(self):
        import socket
        import auto_main
        busy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        busy.bind(("0.0.0.0", 0))
        self.addCleanup(busy.close)
        args = auto_main.parse_args(["--voice", "--voice-device", "cpu", "--no-gemini-live",
                                     "--voice-audio-port", str(busy.getsockname()[1]), "--voice-imu-port", "0"])
        with self.assertLogs("launcher.auto_main", level="ERROR"):
            assistant, log_, gemini_log = auto_main.start_voice(args, "test")
        self.assertIsNone(assistant)    # 開けなくても例外にしない(発射機はキーで操作できる)
        self.assertIsNone(log_)
        self.assertIsNone(gemini_log)

if __name__ == "__main__":
    unittest.main()
