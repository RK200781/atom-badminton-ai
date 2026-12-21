# -*- coding: utf-8 -*-
"""初心者モード(出力 30%・ドライブだけ)と、Gemini Live の状態ウィンドウのテスト。実機は使わない。

Arduino は本物の Feeder に書き込みを記録するだけのシリアルをつなぎ、時刻は手で進める(feeder の出力を
少しずつ上げる処理もそのまま通る)。モーターは目標角にすぐ着く偽物。
"""

import csv
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ballistics  # noqa: E402
import config  # noqa: E402
from aiming import AimModel, fit_speed_for  # noqa: E402
from auto_controller import AutoController  # noqa: E402
from feeder import Feeder  # noqa: E402
from launcher import Launcher  # noqa: E402
from motors import MotorState  # noqa: E402
from shots import MODE_BEGINNER, MODE_NORMAL, Shot, ShotLog  # noqa: E402
from speed_learn import SpeedLearnPlan  # noqa: E402

PERCENT_OF_MODE = {"0": 0, "1": 20, "2": 50, "3": 100}


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class RecordingSerial:
    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data.decode("ascii").strip())
        return len(data)

    def readline(self):
        return b""

    def close(self):
        pass

    def outputs(self):
        """送ったローラーの出力 [%] の並び("0,N" の N。1〜3 は強さの出力に直す)。"""
        out = []
        for line in self.written:
            if line.startswith("0,"):
                n = line[2:]
                out.append(PERCENT_OF_MODE[n] if n in PERCENT_OF_MODE else int(n))
        return out

    def fires(self):
        return self.written.count("1")


class FakeMotors:
    running = True

    def __init__(self):
        self.target = [0.0, 0.0]

    def set_target(self, yaw, pitch):
        self.target = [yaw, pitch]

    def nudge(self, dy, dp):
        self.target = [self.target[0] + dy, self.target[1] + dp]

    def hold_here(self):
        pass

    def state(self):
        return MotorState(True, None, self.target[0], self.target[1], self.target[0], self.target[1])

    def start(self):
        pass

    def shutdown(self):
        pass

    def restart(self):
        pass


class Person:
    def __init__(self, t, X, Z):
        self.timestamp, self.X, self.Z, self.method = t, X, Z, "ankle"


class Rig:
    """本物の Launcher・Feeder・AutoController と、記録するだけのシリアル・手で進める時刻。"""

    def __init__(self, test, beginner=True, speed_learn=None):
        self.clock = Clock()
        self.ser = RecordingSerial()
        self.feeder = Feeder(lambda: self.ser, clock=self.clock, sleep=lambda _s: None)
        self.feeder.open(start_reader=False)
        self.launcher = Launcher(FakeMotors(), self.feeder)
        d = tempfile.TemporaryDirectory()
        test.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.log = ShotLog(self.dir, "t")
        self.ctl = AutoController(self.launcher, self.log, clock=self.clock, beginner=beginner,
                                  speed_learn=speed_learn)
        self._pt = 0.0

    def run(self, sec, person=(0.0, 500.0), step=0.05, shuttle=True):
        """sec 秒すすめる(Arduino の行を受け、出力を上げ、自動版の周期を回す)。"""
        end = self.clock.t + sec
        st = None
        while self.clock.t < end:
            self.clock.t += step
            self.feeder.handle_line(b"1\r\n" if shuttle else b"0\r\n", self.clock.t)
            self._pt += 1
            p = None if person is None else Person(self._pt, *person)
            st = self.ctl.tick(p)
        return st

    def key(self, ch):
        import auto_main
        return auto_main.handle_auto_key(self.ctl, self.launcher, ord(ch))


# ============================================================
# 起動時のモード
# ============================================================

class StartupModeTest(unittest.TestCase):
    def test_auto_main_starts_in_beginner_drive(self):
        import auto_main
        self.assertTrue(auto_main.start_in_beginner(auto_main.parse_args([])))
        rig = Rig(self, beginner=auto_main.start_in_beginner(auto_main.parse_args([])))
        st = rig.ctl.status()
        self.assertTrue(st.beginner)
        self.assertEqual(st.arc, ballistics.ARC_LOW)
        self.assertEqual(rig.ser.outputs(), [])             # 起動しただけではローラーを回さない

    def test_beginner_pitch_is_its_own_setting(self):
        rig = Rig(self)
        rig.key("m")
        rig.run(1.0)
        self.assertEqual(rig.ctl.status().solution.pitch_deg, config.BEGINNER_PITCH_DEG)
        self.assertIsNone(rig.ctl.status().solution.predicted_distance_cm)   # 未測定なので予想は出さない
        self.assertEqual(rig.launcher.motors.target[1], config.BEGINNER_PITCH_DEG)

    def test_speed_learn_runs_in_normal_mode(self):
        import auto_main
        args = auto_main.parse_args(["--speed-learn"])
        self.assertFalse(auto_main.start_in_beginner(args))
        rig = Rig(self, beginner=True, speed_learn=SpeedLearnPlan(2))   # 頼まれても初心者モードにしない
        self.assertFalse(rig.ctl.beginner)
        self.assertFalse(rig.ctl.toggle_beginner())
        rig.key(config.MODE_KEY)
        self.assertFalse(rig.ctl.beginner)
        self.assertEqual(auto_main.menu_arcs_for(rig.ctl), ("drive",))


# ============================================================
# 出力 30%
# ============================================================

class BeginnerOutputTest(unittest.TestCase):
    def test_ramps_20_to_30_and_never_above(self):
        rig = Rig(self)
        rig.key("m")                                         # 自動狙い:人を見つけたら回し始める
        rig.run(2.0)
        self.assertEqual(rig.ser.outputs(), [20, 30])        # 一度に上げず 20% → 30%
        self.assertEqual(rig.feeder.snapshot().percent, config.BEGINNER_ROLLER_PERCENT)
        # 立ち位置が大きく変わって狙い直しても 30% のまま(強さ 2 に戻らない)
        rig.run(2.0, person=(100.0, 800.0))
        rig.run(2.0, person=(-100.0, 300.0))
        self.assertLessEqual(max(rig.ser.outputs()), 30)
        self.assertEqual(rig.ser.outputs()[-1], 30)

    def test_stop_then_restart_keeps_30(self):
        rig = Rig(self)
        rig.key("m")
        rig.run(2.0)
        rig.key(" ")                                         # スペース:停止
        self.assertEqual(rig.ser.outputs()[-1], 0)
        self.assertTrue(rig.launcher.status().locked)
        rig.run(1.0)
        self.assertEqual(rig.ser.outputs()[-1], 0)           # 停止の後は勝手に回さない
        rig.key("m")                                         # 自動狙いで再開
        rig.run(2.0)
        self.assertEqual(rig.ser.outputs()[-2:], [20, 30])
        self.assertLessEqual(max(rig.ser.outputs()), 30)

    def test_voice_start_after_stop_uses_30(self):
        from voice.commands import CommandResult
        from voice_control import START, STOP, VoiceControl
        rig = Rig(self)
        vc = VoiceControl(rig.launcher, rig.ctl)

        def said(kind, text):
            return SimpleNamespace(command=CommandResult(kind, matched=text), text=text, latency_sec=0.5,
                                   dropped_reason="", dropped=False)
        rig.launcher.set_speed(3)                            # 前に通常の強さ 3 を使っていた
        vc.observe(rig.launcher.status())
        rig.run(1.0)                                         # 初心者モードなので 30% に戻される
        self.assertEqual(rig.feeder.snapshot().percent, 30)
        self.assertTrue(vc.handle(said(STOP, "ストップ"), camera_ok=True).accepted)
        self.assertEqual(rig.ser.outputs()[-1], 0)
        a = vc.handle(said(START, "スタート"), camera_ok=True)
        self.assertTrue(a.accepted, a.detail)
        rig.run(2.0)
        self.assertEqual(rig.feeder.snapshot().percent, 30)
        self.assertFalse(rig.launcher.status().locked)
        self.assertEqual(rig.ser.outputs()[-1], 30)
        self.assertNotIn(100, rig.ser.outputs()[rig.ser.outputs().index(0):])   # 停止の後に強さ 3 に戻らない
        self.assertTrue(rig.ctl.aim_enabled and rig.ctl.fire_enabled)

    def test_keys_234_and_h_in_beginner(self):
        rig = Rig(self)
        for ch in ("2", "3", "4"):
            rig.key(ch)
            rig.run(1.0)
            self.assertEqual(rig.feeder.snapshot().percent, 30, ch)
        self.assertLessEqual(max(rig.ser.outputs()), 30)
        rig.key("h")
        self.assertEqual(rig.ctl.arc, ballistics.ARC_LOW)   # 初心者モードはドライブだけ
        self.assertFalse(rig.ctl.set_arc(ballistics.ARC_HIGH))   # 練習メニューの高い弾道も
        import auto_main
        self.assertEqual(auto_main.menu_arcs_for(rig.ctl), ("drive",))


# ============================================================
# 切り替え
# ============================================================

class SwitchTest(unittest.TestCase):
    def test_switch_alone_does_not_spin_or_fire(self):
        rig = Rig(self)
        rig.ctl.enable_auto("テスト")                        # 自動狙い・自動発射オン、ローラーは止まっている
        rig.run(1.0)
        for _ in range(3):
            rig.key(config.MODE_KEY)
            rig.run(1.0)
        self.assertEqual(rig.ser.outputs(), [])
        self.assertEqual(rig.ser.fires(), 0)
        rig.launcher.set_speed(2)
        rig.key(" ")                                         # 停止の後(ロック中)も同じ
        n = len(rig.ser.written)
        rig.key(config.MODE_KEY)
        rig.key(config.MODE_KEY)
        rig.run(1.0)
        self.assertEqual(rig.ser.written[n:], [])

    def test_switch_while_spinning_waits_for_new_output(self):
        rig = Rig(self, beginner=False)
        rig.launcher.set_speed(2)
        rig.run(3.0)
        self.assertEqual(rig.launcher.status().fire_reasons, [])
        rig.key(config.MODE_KEY)                             # 通常 → 初心者:50% → 30%(下げるのはすぐ)
        self.assertEqual(rig.ser.outputs()[-1], 30)
        self.assertTrue(any("回転待ち" in r for r in rig.launcher.status().fire_reasons))
        self.assertEqual(rig.ser.fires(), 0)
        rig.run(config.ROLLER_SPINUP_SEC + 0.2)
        self.assertEqual(rig.launcher.status().fire_reasons, [])
        rig.key(config.MODE_KEY)                             # 初心者 → 通常:30% → 50% を少しずつ
        self.assertEqual(rig.ser.outputs()[-1], 40)
        self.assertTrue(any("回転待ち" in r for r in rig.launcher.status().fire_reasons))
        rig.run(2.0)
        self.assertEqual(rig.ser.outputs()[-2:], [40, 50])
        self.assertEqual(rig.ser.fires(), 0)

    def test_normal_mode_uses_current_speed_choice(self):
        rig = Rig(self)
        rig.key("m")
        rig.run(2.0)
        rig.key(config.MODE_KEY)                             # 通常モードへ
        self.assertFalse(rig.ctl.beginner)
        rig.run(2.0)
        self.assertEqual(rig.feeder.snapshot().speed, config.DRIVE_SPEED)   # ドライブは今までどおり強さ 2
        self.assertEqual(rig.feeder.snapshot().percent, config.ROLLER_POWER_PERCENT[config.DRIVE_SPEED])
        self.assertEqual(rig.launcher.motors.target[1], config.DRIVE_PITCH_DEG)
        rig.key("h")                                         # 通常モードでは H で高い弾道にできる
        self.assertEqual(rig.ctl.arc, ballistics.ARC_HIGH)
        rig.run(2.0, person=(0.0, 700.0))
        expected, _ = rig.ctl.model.choose_speed(*rig.ctl.status().person, ballistics.ARC_HIGH,
                                                 current=rig.feeder.snapshot().speed)
        self.assertEqual(rig.feeder.snapshot().speed, expected)
        import auto_main
        self.assertEqual(auto_main.menu_arcs_for(rig.ctl), auto_main.menu_arcs_allowed(False))


# ============================================================
# 記録と学習
# ============================================================

def labeled_shot(**kw):
    values = dict(shot_id=1, session="s", time="2026-12-17 10:00:00.000", trigger="auto", speed=2,
                  yaw_deg=0.0, pitch_deg=1.2, auto_aim=True, person_X_cm=0.0, person_Z_cm=450.0,
                  person_distance_cm=475.0, person_yaw_deg=0.0, landing_distance_cm=300.0, feedback_text="飛距離3m")
    values.update(kw)
    return Shot(**values)


class VoiceModeTest(unittest.TestCase):
    def say(self, rig, text, latency=0.9):
        from types import SimpleNamespace
        from voice.commands import classify
        from voice_control import VoiceControl
        return VoiceControl(rig.launcher, rig.ctl).handle(
            SimpleNamespace(command=classify(text), text=text, latency_sec=latency, dropped=False), camera_ok=True)

    def test_switch_while_stopped_does_not_spin(self):
        rig = Rig(self)
        a = self.say(rig, "通常モード")
        self.assertTrue(a.accepted)
        self.assertIn("止まったまま", a.detail)
        self.assertFalse(rig.ctl.beginner or rig.ctl.aim_enabled or rig.ctl.fire_enabled)
        self.assertEqual(rig.ser.outputs(), [])
        self.assertTrue(self.say(rig, "初心者モードにして").accepted)
        self.assertTrue(rig.ctl.beginner)
        self.assertIn("すでに", self.say(rig, "初心者モード").detail)     # 2 回言っても戻らない
        self.assertTrue(rig.ctl.beginner)

    def test_switch_while_running_changes_output(self):
        rig = Rig(self)
        rig.key("2")
        rig.run(4.0)
        self.say(rig, "通常モード")
        rig.run(4.0)
        self.assertEqual(rig.feeder.snapshot().speed, config.DRIVE_SPEED)
        self.assertEqual(rig.ser.outputs()[-1], config.ROLLER_POWER_PERCENT[config.DRIVE_SPEED])
        self.say(rig, "初心者モード", latency=9.0)                        # 遅くする方は、遅れても受け付ける
        rig.run(4.0)
        self.assertEqual(rig.feeder.snapshot().percent, config.BEGINNER_ROLLER_PERCENT)
        self.assertEqual(rig.ser.fires(), 0)

    def test_refused(self):
        rig = Rig(self)
        self.assertFalse(self.say(rig, "通常モード", latency=9.0).accepted)
        self.assertTrue(rig.ctl.beginner)
        rig = Rig(self, speed_learn=SpeedLearnPlan(2))
        self.assertFalse(self.say(rig, "初心者モード").accepted)
        self.assertFalse(rig.ctl.beginner)


class NoCameraTest(unittest.TestCase):
    def test_manual_beginner_drive(self):
        rig = Rig(self)
        rig.ctl.manual_only = True
        rig.launcher.motors.target = [4.0, -10.0]
        rig.key("2")
        rig.run(4.0, person=None)
        self.assertEqual(rig.launcher.motors.target, [4.0, config.BEGINNER_PITCH_DEG])   # 左右はそのまま
        self.assertEqual(rig.feeder.snapshot().percent, config.BEGINNER_ROLLER_PERCENT)
        self.assertEqual(rig.ser.fires(), 0)                 # 勝手には撃たない
        rig.key("d")
        self.assertGreater(rig.launcher.motors.target[0], 4.0)
        rig.key("1")
        self.assertEqual(rig.ser.fires(), 1)
        self.assertEqual(rig.log.get(None).mode, MODE_BEGINNER)

    def test_auto_is_refused(self):
        rig = Rig(self)
        rig.ctl.manual_only = True
        rig.key("m")
        rig.key("f")
        rig.ctl.enable_auto("テスト")
        self.assertFalse(rig.ctl.aim_enabled or rig.ctl.fire_enabled)

    def test_with_camera_pitch_is_not_touched(self):
        rig = Rig(self)
        rig.launcher.motors.target = [4.0, -10.0]
        rig.key("2")
        self.assertEqual(rig.launcher.motors.target, [4.0, -10.0])


class FireIntervalTest(unittest.TestCase):
    def fire_times(self, beginner, menu=None):
        rig = Rig(self, beginner=beginner)
        rig.ctl.menu_interval_sec = menu
        times = []
        rig.ctl.on_event = lambda kind, sid, text, t: times.append(t) if kind == "発射" else None
        rig.key("m")
        rig.key("f")
        rig.run(45.0)
        return [b - a for a, b in zip(times, times[1:])]

    def test_beginner_interval_is_constant(self):
        gaps = self.fire_times(True)
        self.assertGreaterEqual(len(gaps), 4)
        for g in gaps:
            self.assertAlmostEqual(g, config.BEGINNER_FIRE_INTERVAL_SEC, delta=0.2)

    def test_short_menu_does_not_shorten_beginner(self):
        for g in self.fire_times(True, menu=config.AUTO_FIRE_INTERVAL_SEC):
            self.assertAlmostEqual(g, config.BEGINNER_FIRE_INTERVAL_SEC, delta=0.2)

    def test_normal_mode_unchanged(self):
        gaps = self.fire_times(False)
        self.assertTrue(gaps)
        self.assertAlmostEqual(min(gaps), config.AUTO_FIRE_INTERVAL_SEC, delta=0.2)


class RecordTest(unittest.TestCase):
    def test_beginner_shot_is_recorded_with_percent_and_mode(self):
        rig = Rig(self)
        rig.key("m")
        rig.run(4.0)
        shot = rig.ctl.fire("key")
        self.assertIsNotNone(shot, rig.launcher.status().fire_reasons)
        self.assertEqual((shot.speed, shot.power_percent, shot.mode), (0, 30, MODE_BEGINNER))
        self.assertIsNone(shot.predicted_distance_cm)
        self.assertIsNone(shot.launch_speed_ms)
        self.assertIsNone(shot.learn_speed())
        with open(rig.log.path, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row["speed"], row["power_percent"], row["mode"]), ("0", "30", "beginner"))

    def test_normal_shot_records_percent_and_mode(self):
        rig = Rig(self, beginner=False)
        rig.key("m")
        rig.run(4.0)
        shot = rig.ctl.fire("key")
        self.assertIsNotNone(shot, rig.launcher.status().fire_reasons)
        self.assertEqual((shot.speed, shot.power_percent, shot.mode), (2, 50, MODE_NORMAL))
        self.assertEqual(shot.learn_speed(), 2)

    def test_30_percent_shots_are_not_learned(self):
        normal = [labeled_shot(shot_id=i, landing_distance_cm=500.0) for i in range(5)]
        beginner = [labeled_shot(shot_id=10 + i, speed=0, power_percent=30, mode=MODE_BEGINNER) for i in range(5)]
        odd = [labeled_shot(shot_id=20 + i, speed=2, power_percent=30) for i in range(5)]   # 念のため:出力が違う
        for speed in (1, 2, 3):
            self.assertEqual(fit_speed_for(normal + beginner + odd, speed), fit_speed_for(normal, speed))
        self.assertIsNone(fit_speed_for(beginner, 0))
        a, b = AimModel(), AimModel()
        a.learn(normal)
        b.learn(normal + beginner + odd)
        self.assertEqual(a.state.speeds_ms, b.state.speeds_ms)
        self.assertEqual(a.state.speed_counts, b.state.speed_counts)
        import learning_report
        learning_report.evaluate(normal + beginner + odd)    # 強さ 0 の記録が混ざっても止まらない

    def test_old_csv_still_reads(self):
        with tempfile.TemporaryDirectory() as d:
            old_fields = [f.name for f in fields(Shot) if f.name not in ("power_percent", "mode")]
            with open(Path(d) / "shots_old.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(old_fields)
                w.writerow(["1", "old", "2026-12-09 17:56:00.000", "auto", "2", "0", "-0.8", "1", "0", "450", "ankle",
                            "475", "0", "9", "0", "", "", "", "", "", "", "", "low", "", "0", "500", "30", ""])
            log = ShotLog(Path(d), "new")
            shots = log.all()
        self.assertEqual(len(shots), 1)
        s = shots[0]
        self.assertEqual((s.speed, s.power_percent, s.mode), (2, None, ""))
        self.assertEqual(s.learn_speed(), 2)                 # 前の記録は今までどおり学習に使う
        self.assertEqual(s.label_source(), "auto")


# ============================================================
# Gemini Live の状態ウィンドウ
# ============================================================

def assistant_status(state, error="", reason=""):
    return SimpleNamespace(live=SimpleNamespace(state=state, error=error), reason=reason)


class GeminiWindowViewTest(unittest.TestCase):
    def test_states_match_voice_live(self):
        import gemini_window as gw
        from voice import live
        self.assertEqual(
            (gw.LIVE_STOPPED, gw.LIVE_NO_KEY, gw.LIVE_CONNECTING, gw.LIVE_CONNECTED, gw.LIVE_WAITING, gw.LIVE_IDLE),
            (live.STATE_STOPPED, live.STATE_NO_KEY, live.STATE_CONNECTING, live.STATE_CONNECTED, live.STATE_WAITING,
             live.STATE_IDLE))

    def test_text_and_color_for_each_state(self):
        import gemini_window as gw
        cases = [("接続済み", gw.GREEN), ("接続中", gw.YELLOW), ("つなぎ直し待ち", gw.YELLOW), ("音声待ち", gw.YELLOW),
                 ("停止", gw.RED), ("キーなし", gw.RED)]
        for state, color in cases:
            v = gw.live_view(assistant_status(state, error="切断(ConnectionClosed)"))
            self.assertEqual((v.title, v.color), (state, color), state)
        self.assertEqual(gw.live_view(assistant_status("接続済み", error="前の切断")).detail, "")
        self.assertIn("ConnectionClosed", gw.live_view(assistant_status("つなぎ直し待ち", error="ConnectionClosed")).detail)
        self.assertIn("音声", gw.live_view(assistant_status("音声待ち")).detail)
        v = gw.live_view(None, "音声を使っていません(--no-voice)")
        self.assertEqual((v.title, v.color), ("使っていません", gw.GRAY))
        self.assertIn("--no-voice", v.detail)
        v = gw.live_view(None, no_key=True)
        self.assertEqual((v.title, v.color), ("キーなし", gw.RED))

    def test_api_key_is_not_shown(self):
        import gemini_window as gw
        key = "AIzaSyA1234567890abcdefghijklmnopqrstu"
        v = gw.live_view(assistant_status("停止", error=f"認証エラー key={key}"))
        self.assertNotIn(key, v.detail)
        v = gw.live_view(assistant_status("停止", error="エラー secret-xyz"), secret="secret-xyz")
        self.assertNotIn("secret-xyz", v.detail)

    def test_auto_main_reasons(self):
        import auto_main
        import gemini_window as gw
        v = auto_main.gemini_window_view(auto_main.parse_args(["--no-voice"]), None)
        self.assertEqual(v.color, gw.GRAY)
        self.assertIn("--no-voice", v.detail)
        v = auto_main.gemini_window_view(auto_main.parse_args(["--no-gemini-live"]), SimpleNamespace(uses_gemini=False))
        self.assertEqual(v.color, gw.GRAY)
        self.assertIn("--no-gemini-live", v.detail)
        v = auto_main.gemini_window_view(auto_main.parse_args([]), None)       # 音声を始められなかった
        self.assertEqual(v.color, gw.GRAY)
        v = auto_main.gemini_window_view(auto_main.parse_args([]), SimpleNamespace(uses_gemini=False))
        self.assertEqual((v.title, v.color), ("キーなし", gw.RED))
        voice = SimpleNamespace(uses_gemini=True, status=lambda: assistant_status("接続済み"))
        self.assertEqual(auto_main.gemini_window_view(auto_main.parse_args([]), voice).color, gw.GREEN)


class FakeGui:
    def __init__(self, visible=1.0, fail=False):
        self.visible, self.fail = visible, fail
        self.shown = 0

    def namedWindow(self, *a):
        pass

    def moveWindow(self, *a):
        pass

    def resizeWindow(self, *a):
        pass

    def imshow(self, name, img):
        if self.fail:
            raise RuntimeError("描画できません")
        self.shown += 1

    def getWindowProperty(self, *a):
        return self.visible

    def destroyWindow(self, *a):
        pass


class GeminiWindowTest(unittest.TestCase):
    def test_renders_each_color(self):
        import gemini_window as gw
        win = gw.GeminiLiveWindow(gui=FakeGui())
        for color in (gw.GREEN, gw.YELLOW, gw.RED, gw.GRAY):
            img = win.render(gw.LiveView("接続済み", "とても長い理由" * 30, color))
            self.assertEqual(img.shape, (win.height, win.width, 3))
            self.assertEqual(tuple(int(c) for c in img[60, win.width - 2]), gw.PAINT[color][0])   # 上の帯の色

    def test_closing_window_keeps_launcher_usable(self):
        import gemini_window as gw
        gui = FakeGui()
        win = gw.GeminiLiveWindow(gui=gui)
        view = gw.live_view(assistant_status("接続済み"))
        win.update(view)
        self.assertEqual(gui.shown, 1)
        gui.visible = -1.0                                   # 人が閉じた
        win.update(view)
        win.update(view)
        self.assertFalse(win.enabled)
        self.assertEqual(gui.shown, 1)                       # 開き直さない
        rig = Rig(self)
        rig.key("m")
        rig.run(2.0)
        rig.key(" ")                                         # 停止はそのまま効く
        self.assertTrue(rig.launcher.status().locked)
        self.assertEqual(rig.ser.outputs()[-1], 0)

    def test_draw_error_is_contained(self):
        import gemini_window as gw
        win = gw.GeminiLiveWindow(gui=FakeGui(fail=True))
        win.update(gw.live_view(None))                       # 例外を外に出さない
        self.assertFalse(win.enabled)
        self.assertIn("エラー", win.stop_reason)
        win.update(gw.live_view(None))


if __name__ == "__main__":
    unittest.main()
