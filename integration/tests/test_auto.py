# -*- coding: utf-8 -*-
"""自動版(ballistics / feedback / shots / aiming / auto_controller)のテスト。実機・カメラは使わない。"""

import io
import math
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import ballistics  # noqa: E402
import config  # noqa: E402
from aiming import AimModel, person_from_muzzle  # noqa: E402
from catch_label import CatchResult, estimate_catch  # noqa: E402
from auto_controller import (REASON_AIM_OFF, REASON_NOT_SETTLED, REASON_PERSON_LOST,  # noqa: E402
                             REASON_PERSON_MOVING, REASON_SPEED_LEARN_DONE, AutoController)
from speed_learn import SpeedLearnPlan  # noqa: E402
from feedback import parse_command, parse_feedback  # noqa: E402
from motors import MotorState  # noqa: E402
from shots import Shot, ShotLog  # noqa: E402


# ============================================================
# ballistics
# ============================================================

class BallisticsTest(unittest.TestCase):
    def test_vacuum_like_limit(self):
        # 終端速度がとても大きければ、空気抵抗なしの放物線とほぼ同じになる
        v, h0 = 5.0, 135.0
        r = ballistics.ranges_cm([0.0], v, h0_cm=h0, target_height_cm=0.0, terminal_velocity_ms=1e6)[0]
        expected = v * math.sqrt(2 * h0 / 100 / config.GRAVITY_MS2) * 100
        self.assertAlmostEqual(r, expected, delta=1.0)

    def test_drag_shortens_and_angle_increases_range(self):
        no_drag = ballistics.ranges_cm([10.0], 10.0, terminal_velocity_ms=1e6)[0]
        drag = ballistics.range_cm(10.0, 10.0)
        self.assertLess(drag, no_drag)
        self.assertLess(ballistics.range_cm(0.0, 10.0), ballistics.range_cm(15.0, 10.0))
        self.assertLess(ballistics.range_cm(10.0, 8.0), ballistics.range_cm(10.0, 12.0))

    def test_unreachable_target_height_is_nan(self):
        r = ballistics.ranges_cm([0.0], 3.0, h0_cm=100.0, target_height_cm=500.0)[0]
        self.assertTrue(math.isnan(r))

    def test_elevation_for_distance_roundtrip(self):
        for d in (360.0, 400.0, 450.0):
            el, result = ballistics.elevation_for_distance(d, 9.0)
            self.assertEqual(result, ballistics.SOLVE_OK)
            self.assertAlmostEqual(ballistics.range_cm(el, 9.0), d, delta=3.0)

    def test_high_arc_roundtrip_and_is_steeper(self):
        for d in (420.0, 450.0):
            low, r1 = ballistics.elevation_for_distance(d, 9.0, ballistics.ARC_LOW)
            high, r2 = ballistics.elevation_for_distance(d, 9.0, ballistics.ARC_HIGH)
            self.assertEqual((r1, r2), (ballistics.SOLVE_OK, ballistics.SOLVE_OK))
            self.assertGreater(high, low + 10.0)
            self.assertAlmostEqual(ballistics.range_cm(high, 9.0), d, delta=3.0)

    def test_high_arc_out_of_range(self):
        el, result = ballistics.elevation_for_distance(300.0, 9.0, ballistics.ARC_HIGH)   # 一番高くても飛びすぎ
        self.assertEqual(result, ballistics.SOLVE_TOO_NEAR)
        self.assertAlmostEqual(el, config.AIM_ELEVATION_MAX_DEG)
        self.assertEqual(ballistics.elevation_for_distance(5000.0, 9.0, ballistics.ARC_HIGH)[1],
                         ballistics.SOLVE_TOO_FAR)
        with self.assertRaises(ValueError):
            ballistics.elevation_for_distance(400.0, 9.0, "middle")

    def test_elevation_out_of_range(self):
        self.assertEqual(ballistics.elevation_for_distance(5000.0, 9.0)[1], ballistics.SOLVE_TOO_FAR)
        self.assertEqual(ballistics.elevation_for_distance(10.0, 9.0)[1], ballistics.SOLVE_TOO_NEAR)

    def test_fast_ranges_match_simulation(self):
        els = np.arange(-35.0, 55.0, 0.7)
        for v in (3.1, 9.37, 17.42, 33.3):
            diff = np.abs(ballistics.fast_ranges_cm(els, v) - ballistics.ranges_cm(els, v))
            self.assertLess(float(np.nanmax(diff)), 0.5)
        self.assertTrue(np.isnan(ballistics.fast_ranges_cm([70.0], 9.0)[0]))   # 表の範囲外

    def test_relearn_is_fast_after_prepare(self):
        # 学習は撃つ瞬間に走る。長くかかるとモーターの制御が止まって発射機が頭を振る(2026-12-09 の実機)
        import time
        ballistics.prepare_fit_tables([config.CATCH_HEIGHT_CM, config.MANUAL_LABEL_HEIGHT_CM])
        numeric = [(float(e), float(ballistics.range_cm(e, 12.0)), 0.0) for e in (-3.0, 0.0, 4.0, 10.0)] * 10
        t = time.perf_counter()
        v = ballistics.fit_speed_mixed(numeric, [], 9.0)
        self.assertLess(time.perf_counter() - t, 0.05)
        self.assertAlmostEqual(v, 12.0, delta=0.1)

    def test_fit_speed_recovers_true_speed(self):
        true_v = 10.5
        els = [0.0, 10.0, 20.0]
        ds = [ballistics.range_cm(e, true_v) for e in els]
        self.assertAlmostEqual(ballistics.fit_speed(els, ds), true_v, delta=0.05)


class FitSpeedMixedTest(unittest.TestCase):
    def test_numeric_only_matches_fit_speed(self):
        els = [0.0, 10.0, 20.0]
        ds = [ballistics.range_cm(e, 10.5) for e in els]
        v = ballistics.fit_speed_mixed([(e, d, config.AIM_TARGET_HEIGHT_CM) for e, d in zip(els, ds)], [], 9.0)
        self.assertAlmostEqual(v, 10.5, delta=0.05)

    def test_numeric_at_catch_height(self):
        d = float(ballistics.ranges_cm([10.0], 10.5, target_height_cm=100.0)[0])
        v = ballistics.fit_speed_mixed([(10.0, d, 100.0)], [], 9.0)
        self.assertAlmostEqual(v, 10.5, delta=0.05)

    def test_short_moves_just_enough(self):
        prior, el = 9.0, 10.0
        target = ballistics.range_cm(el, prior)      # 初期値なら、ちょうど人のところに落ちるはず
        v = ballistics.fit_speed_mixed([], [(el, target, "short")], prior)
        self.assertLess(v, prior)                    # 足りなかった → 遅いと学習
        r = ballistics.range_cm(el, v)
        self.assertLessEqual(r, target - config.QUICK_LABEL_OK_CM + 3.0)
        self.assertGreater(r, target - config.QUICK_LABEL_OK_CM - 15.0)   # 必要以上には動かさない
        self.assertGreater(ballistics.fit_speed_mixed([], [(el, target, "long")], prior), prior)

    def test_ok_keeps_prior(self):
        el = 10.0
        target = ballistics.range_cm(el, 9.0)
        self.assertAlmostEqual(ballistics.fit_speed_mixed([], [(el, target, "ok")], 9.0), 9.0, delta=0.05)

    def test_numeric_dominates_keys(self):
        el = 10.0
        d = ballistics.range_cm(el, 11.0)
        v = ballistics.fit_speed_mixed([(el, d, config.AIM_TARGET_HEIGHT_CM)] * 3, [(el, d, "ok")], 9.0)
        self.assertAlmostEqual(v, 11.0, delta=0.1)


# ============================================================
# catch_label
# ============================================================

class CatchLabelTest(unittest.TestCase):
    def samples(self, path, t_fire=0.0, dt=0.1):
        return [(t_fire + 0.4 + i * dt, x, z) for i, (x, z) in enumerate(path)]

    def test_farthest_point_after_smoothing(self):
        # 前へ 1m 出て取り、元の位置に戻る。途中に1回だけ検出の飛び(5m)がある
        path = [(0, 300)] * 3 + [(0, 300 + i * 20) for i in range(1, 6)] + [(0, 400)] * 4 \
            + [(0, 800)] + [(0, 400)] * 3 + [(0, 300)] * 6
        r = estimate_catch((0.0, 300.0), self.samples(path), 0.0)
        self.assertTrue(r.usable)
        self.assertAlmostEqual(r.Z_cm, 400.0, delta=1.0)
        self.assertAlmostEqual(r.move_cm, 100.0, delta=1.0)

    def test_standing_still_is_small_move(self):
        r = estimate_catch((10.0, 300.0), self.samples([(10, 300), (11, 302), (9, 299)] * 4), 0.0)
        self.assertTrue(r.usable)
        self.assertLess(r.move_cm, 5.0)

    def test_too_few_samples(self):
        r = estimate_catch((0.0, 300.0), self.samples([(0, 300)] * 2), 0.0)
        self.assertFalse(r.usable)
        self.assertIn("短い", r.note)

    def test_samples_outside_window_are_ignored(self):
        late = [(config.AUTO_LABEL_WINDOW_SEC + 1.0, 0.0, 600.0)] * 10
        r = estimate_catch((0.0, 300.0), self.samples([(0, 300)] * 8) + late, 0.0)
        self.assertLess(r.move_cm, 1.0)

    def test_huge_move_is_rejected(self):
        r = estimate_catch((0.0, 300.0), self.samples([(0, 900)] * 10), 0.0)
        self.assertFalse(r.usable)


# ============================================================
# feedback
# ============================================================

class FeedbackTest(unittest.TestCase):
    def check(self, text, distance=None, landing=None, lateral=None):
        fb = parse_feedback(text)
        self.assertEqual((fb.distance_error_cm, fb.landing_distance_cm, fb.lateral_cm), (distance, landing, lateral),
                         msg=text)

    def test_short_and_long(self):
        self.check("1m足りない", distance=-100.0)
        self.check("50cm手前", distance=-50.0)
        self.check("1m50cm前に落下した。プレイヤーに到達していない", distance=-150.0)
        self.check("80cm届いていない", distance=-80.0)
        self.check("1m到達していない", distance=-100.0)
        self.check("あと1.5メートル", distance=-150.0)
        self.check("2m超えた", distance=200.0)
        self.check("30センチ奥", distance=30.0)
        self.check("1m飛びすぎ", distance=100.0)
        self.check("１ｍ足りない", distance=-100.0)       # 全角
        self.check("1m50足りない", distance=-150.0)
        self.check("1m 50cm足りない", distance=-150.0)
        self.check("70足りない", distance=-70.0)          # 単位なし・20 以上 → cm
        self.check("2足りない", distance=-200.0)          # 単位なし・20 未満 → m

    def test_lateral(self):
        self.check("右に30cm", lateral=30.0)
        self.check("20cm左", lateral=-20.0)

    def test_absolute(self):
        self.check("飛距離4.5m", landing=450.0)
        self.check("4m50地点", landing=450.0)

    def test_combined(self):
        self.check("1m足りなくて右に30cm", distance=-100.0, lateral=30.0)
        self.check("右に30cm、1m足りない", distance=-100.0, lateral=30.0)

    def test_ok(self):
        self.check("ちょうど", distance=0.0, lateral=0.0)
        self.check("OK 右に10cm", lateral=10.0)  # 数字があればそちらを使う(OK だけの文節ではない)

    def test_unparsed(self):
        fb = parse_feedback("少し足りない")
        self.assertFalse(fb.usable)
        self.assertTrue(fb.unparsed)

    def test_commands(self):
        self.assertEqual(parse_command("").kind, "empty")
        self.assertEqual(parse_command("help").kind, "help")
        self.assertEqual(parse_command("取り消し").kind, "undo")
        c = parse_command("#3 1m足りない")
        self.assertEqual((c.kind, c.shot_id, c.feedback.distance_error_cm), ("feedback", 3, -100.0))
        self.assertEqual(parse_command("＃１２ ちょうど").shot_id, 12)


# ============================================================
# shots
# ============================================================

def make_shot(shot_id=1, speed=2, pitch=-10.0, yaw=0.0, person_distance=400.0, person_yaw=0.0, **kw):
    return Shot(shot_id=shot_id, session="s", time="t", trigger="key", speed=speed, yaw_deg=yaw, pitch_deg=pitch,
                auto_aim=True, person_distance_cm=person_distance, person_yaw_deg=person_yaw, **kw)


class ShotLogTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_roundtrip_and_feedback(self):
        log = ShotLog(self.path, "a")
        self.assertEqual(log.next_id(), 1)
        log.add(make_shot(1, person_X_cm=12.5, person_method="ankle", video="v.mp4", video_frame=10))
        log.add(make_shot(2, person_distance=None, person_yaw=None))
        log.apply_feedback(log.get(1), parse_feedback("1m足りない"))
        log.apply_feedback(log.get(1), parse_feedback("右に20cm"))
        self.assertTrue((self.path / "shots_a.csv").exists())
        later = ShotLog(self.path, "b")   # 次のセッション:前のセッションの記録は学習用に読むだけ
        s1, s2 = later.all()
        self.assertEqual(s1.distance_error_cm, -100.0)
        self.assertEqual(s1.lateral_cm, 20.0)
        self.assertEqual(s1.feedback_text, "1m足りない / 右に20cm")
        self.assertEqual((s1.person_X_cm, s1.person_method, s1.video_frame, s1.auto_aim), (12.5, "ankle", 10, True))
        self.assertIsNone(s2.person_distance_cm)
        # 番号はセッションごと。「#1」や「直前」は、このセッションの発射だけを指す
        self.assertEqual(later.next_id(), 1)
        self.assertIsNone(later.get(None))
        self.assertIsNone(later.get(1))
        self.assertEqual(later.session_shots(), [])

    def test_sessions_from_other_pcs_are_combined_and_never_rewritten(self):
        for name in ("x", "y"):
            log = ShotLog(self.path, name)
            log.add(make_shot(1))
            log.apply_feedback(log.get(1), parse_feedback("飛距離4m"))
        before = {p.name: p.read_bytes() for p in self.path.glob("*.csv")}
        now = ShotLog(self.path, "z")
        self.assertEqual(len(now.all()), 2)
        now.add(make_shot(1))
        self.assertEqual(len(now.all()), 3)
        for name, data in before.items():   # 他のセッションのファイルは書き換えない
            self.assertEqual((self.path / name).read_bytes(), data)
        self.assertEqual(sorted(p.name for p in self.path.glob("*.csv")),
                         ["shots_x.csv", "shots_y.csv", "shots_z.csv"])

    def test_no_file_until_first_shot(self):
        ShotLog(self.path, "empty")
        self.assertEqual(list(self.path.glob("*.csv")), [])

    def test_undo(self):
        log = ShotLog(self.path, "a")
        log.add(make_shot(1))
        log.apply_feedback(log.get(1), parse_feedback("1m足りない"))
        log.apply_feedback(log.get(1), parse_feedback("2m超えた"))
        self.assertEqual(log.undo(), 1)
        self.assertEqual(log.get(1).distance_error_cm, -100.0)
        self.assertEqual(log.undo(), 1)
        self.assertIsNone(log.get(1).distance_error_cm)
        self.assertEqual(log.get(1).feedback_text, "")
        self.assertIsNone(log.undo())

    def test_quick_and_auto_roundtrip_and_undo(self):
        log = ShotLog(self.path, "a")
        log.add(make_shot(1))
        log.apply_auto(log.get(1), CatchResult(10.0, 420.0, 50.0, 12, ""))
        log.apply_quick(log.get(1), "short")
        s1 = ShotLog(self.path, "b").all()[0]
        self.assertEqual((s1.quick_label, s1.auto_catch_X_cm, s1.auto_catch_Z_cm, s1.auto_move_cm),
                         ("short", 10.0, 420.0, 50.0))
        self.assertEqual(log.undo(), 1)          # キー入力は取り消せる。自動判定は残る
        self.assertEqual(log.get(1).quick_label, "")
        self.assertEqual(log.get(1).auto_catch_Z_cm, 420.0)
        with self.assertRaises(ValueError):
            log.apply_quick(log.get(1), "maybe")

    def test_old_csv_without_new_columns_loads(self):
        (self.path / "shots_old.csv").write_text(
            "shot_id,session,time,trigger,speed,yaw_deg,pitch_deg,auto_aim,feedback_text,distance_error_cm\n"
            "1,old,t,key,2,0,-10,1,1m足りない,-100\n", encoding="utf-8")
        s = ShotLog(self.path, "new").all()[0]
        self.assertEqual((s.distance_error_cm, s.quick_label, s.auto_catch_X_cm), (-100.0, "", None))

    def test_label_priority(self):
        s = make_shot(person_distance=400.0, person_yaw=0.0)
        self.assertIsNone(s.label_source())
        s.auto_catch_X_cm, s.auto_catch_Z_cm = 0.0, 475.0 - config.LAUNCHER_MUZZLE_BEHIND_CAMERA_CM
        self.assertEqual(s.label_source(), "auto")
        self.assertIn("0.75m 奥", s.result_text())
        self.assertAlmostEqual(s.actual_direction_deg(), 0.0)
        s.quick_label = "ok"
        self.assertEqual(s.label_source(), "key")
        self.assertIsNone(s.actual_direction_deg())   # キーで直した発射では、自動の左右も使わない
        s.distance_error_cm = -50.0
        self.assertEqual(s.label_source(), "manual")
        # 人がいないときのキー入力は使えない
        self.assertIsNone(make_shot(person_distance=None, person_yaw=None, quick_label="ok").label_source())

    def test_actual_distance_and_direction(self):
        s = make_shot(person_distance=400.0, person_yaw=10.0, distance_error_cm=-100.0, lateral_cm=0.0)
        self.assertEqual(s.actual_distance_cm(), 300.0)
        self.assertAlmostEqual(s.actual_direction_deg(), 10.0)
        s.landing_distance_cm = 500.0
        self.assertEqual(s.actual_distance_cm(), 500.0)
        right = make_shot(person_distance=400.0, person_yaw=0.0, distance_error_cm=0.0, lateral_cm=40.0)
        self.assertAlmostEqual(right.actual_direction_deg(), math.degrees(math.atan2(40, 400)))
        no_person = make_shot(person_distance=None, person_yaw=None, yaw=5.0, landing_distance_cm=400.0,
                              lateral_cm=0.0)
        self.assertAlmostEqual(no_person.actual_direction_deg(), 5.0)


# ============================================================
# aiming
# ============================================================

class AimingTest(unittest.TestCase):
    def test_geometry(self):
        yaw, dist = person_from_muzzle(0.0, 375.0)
        self.assertAlmostEqual(yaw, 0.0)
        self.assertAlmostEqual(dist, 375.0 + config.LAUNCHER_MUZZLE_BEHIND_CAMERA_CM)
        yaw, _ = person_from_muzzle(100.0, 75.0)   # 右にいる → yaw はプラス(プラスが右)
        self.assertAlmostEqual(yaw, 45.0)

    def test_drive_is_fixed_angle(self):
        m = AimModel()
        for z in (375.0, 500.0, 650.0):                 # 距離が変わっても角度は同じ
            sol = m.solve(30.0, z, config.DRIVE_SPEED)
            self.assertEqual(sol.warnings, [])
            self.assertEqual(sol.pitch_deg, config.DRIVE_PITCH_DEG)
        for z in (100.0, 300.0, 800.0, 1200.0):        # 近くても遠くても警告なし(距離では撃つ・撃たないを決めない)
            self.assertEqual(m.solve(0.0, z, config.DRIVE_SPEED).warnings, [])
        self.assertEqual(m.solve(0.0, 500.0, 3).pitch_deg, config.DRIVE_PITCH_DEG)   # 強さが違っても角度は同じ
        self.assertEqual(m.choose_speed(0.0, 900.0)[0], config.DRIVE_SPEED)

    def test_solve_high_arc_hits_distance(self):
        m = AimModel()
        sol = m.solve(0.0, 425.0, 2, ballistics.ARC_HIGH)
        self.assertEqual(sol.warnings, [])
        self.assertLess(sol.pitch_deg, 0)   # 上向き = マイナス
        self.assertAlmostEqual(sol.predicted_distance_cm, 450.0, delta=3.0)

    def test_solve_high_arc(self):
        m = AimModel()
        low = m.solve(0.0, 425.0, 2)
        high = m.solve(0.0, 425.0, 2, ballistics.ARC_HIGH)
        self.assertEqual(high.warnings, [])
        self.assertLess(high.pitch_deg, low.pitch_deg - 10.0)   # マイナスが上 → 高い弾道はもっとマイナス
        self.assertAlmostEqual(high.predicted_distance_cm, 450.0, delta=3.0)

    def test_speed_zero_gives_no_pitch(self):
        sol = AimModel().solve(0.0, 375.0, 0)
        self.assertIsNone(sol.pitch_deg)
        self.assertTrue(sol.warnings)

    def test_learning_recovers_speed_and_yaw_bias(self):
        true_v, true_bias = 12.0, 2.0   # 実際は yaw の指令より 2° 左に飛ぶ(指令 − 実際 = +2°)
        shots = []
        for i, pitch in enumerate((-5.0, -12.0, -20.0)):
            # 文章の入力は床に落ちた位置
            actual = float(ballistics.ranges_cm([-pitch], true_v, target_height_cm=config.MANUAL_LABEL_HEIGHT_CM)[0])
            person = 450.0
            lateral = math.tan(math.radians(-true_bias)) * actual   # 人は yaw 0° の正面
            shots.append(make_shot(i + 1, speed=2, pitch=pitch, yaw=0.0, person_distance=person, person_yaw=0.0,
                                   distance_error_cm=actual - person, lateral_cm=lateral))
        m = AimModel()
        st = m.learn(shots)
        self.assertAlmostEqual(st.speeds_ms[2], true_v, delta=0.1)
        self.assertEqual(st.speed_counts[2], 3)
        self.assertAlmostEqual(st.yaw_bias_deg, true_bias, delta=0.05)
        # 記録が無い強さは、同じ倍率で初期値から動かす
        ratio = true_v / config.INITIAL_LAUNCH_SPEED_MS[2]
        self.assertAlmostEqual(st.speeds_ms[1], config.INITIAL_LAUNCH_SPEED_MS[1] * ratio, delta=0.1)
        # yaw のずれを足して狙う
        self.assertAlmostEqual(m.solve(0.0, 400.0, 2).yaw_deg, true_bias, delta=0.05)

    def test_feedback_without_numbers_is_ignored(self):
        m = AimModel()
        st = m.learn([make_shot(1)])
        self.assertEqual(st.speeds_ms, config.INITIAL_LAUNCH_SPEED_MS)
        self.assertEqual(st.yaw_bias_deg, 0.0)


# ============================================================
# auto_controller
# ============================================================

class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeLauncher:
    """Launcher の代わり。aim() すると、すぐにその角度に着いたことにする(settle=False なら着かない)。"""

    def __init__(self, speed=2, settle=True, fire_reasons=None):
        self.speed = speed
        self.settle = settle
        self.fire_reasons = fire_reasons or []
        self.target = [0.0, 0.0]
        self.current = [0.0, 0.0]
        self.aims = []
        self.speeds = []
        self.fires = 0

    def aim(self, yaw, pitch):
        self.aims.append((yaw, pitch))
        self.target = [yaw, pitch]
        if self.settle:
            self.current = [yaw, pitch]

    def set_speed(self, speed):
        self.speeds.append(speed)
        self.speed = speed

    def fire(self):
        if self.fire_reasons:
            return False, list(self.fire_reasons)
        self.fires += 1
        return True, []

    def status(self):
        motors = MotorState(True, None, self.target[0], self.target[1], self.current[0], self.current[1])
        feeder = SimpleNamespace(speed=self.speed)
        return SimpleNamespace(motors=motors, feeder=feeder, fire_reasons=list(self.fire_reasons))


@dataclass
class Person:
    timestamp: float
    X: float
    Z: float
    method: str = "ankle"


class FakeVideo:
    name = "session_x.mp4"
    recording = True
    frame_count = 123


class AutoControllerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.log = ShotLog(Path(self.dir.name), "s1")
        self.clock = FakeClock()
        self.launcher = FakeLauncher()
        self.ctl = AutoController(self.launcher, self.log, video=FakeVideo(), clock=self.clock)
        self.ts = 0

    def tearDown(self):
        self.dir.cleanup()

    def step(self, person_xz=(50.0, 375.0), dt=0.05, n=1):
        status = None
        for _ in range(n):
            self.clock.t += dt
            self.ts += 1
            person = Person(self.ts, *person_xz) if person_xz is not None else None
            status = self.ctl.tick(person)
        return status

    def test_events_notified_for_practice_log(self):
        """練習の記録へ:発射・判定・自動のオン/オフを知らせる(撃つ条件は変わらない)。"""
        events = []
        self.ctl.on_event = lambda kind, shot_id, text, t: events.append((kind, shot_id, text, t))
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        self.step(n=40)
        self.assertEqual(self.launcher.fires, 1)
        fire = next(e for e in events if e[0] == "発射")
        self.assertEqual(fire[1], 1)
        self.assertIn("自動", fire[2])
        self.ctl.quick_label("ok")
        self.ctl.disable("停止したため")
        kinds = [e[0] for e in events]
        for k in ("自動狙い", "自動発射", "発射", "キー判定", "自動オフ"):
            self.assertIn(k, kinds)
        self.assertIn(("自動オフ", None, "停止したため"), [e[:3] for e in events])

    def test_broken_event_listener_does_not_stop_firing(self):
        def broken(*a):
            raise RuntimeError("壊れた")
        self.ctl.on_event = broken
        with self.assertLogs("launcher", level="ERROR"):
            self.ctl.toggle_aim()
        self.assertIsNone(self.ctl.on_event)        # 知らせるのをやめる
        self.ctl.toggle_fire()
        self.step(n=40)
        self.assertEqual(self.launcher.fires, 1)

    def test_aim_off_does_not_move(self):
        st = self.step(n=10)
        self.assertEqual(self.launcher.aims, [])
        self.assertIn(REASON_AIM_OFF, st.auto_fire_reasons)
        self.assertIsNotNone(st.solution)   # 計算はして表示する

    def test_aim_on_moves_toward_person(self):
        self.ctl.toggle_aim()
        st = self.step(n=5)
        yaw, pitch = self.launcher.aims[-1]
        self.assertAlmostEqual(yaw, math.degrees(math.atan2(50.0, 400.0)), delta=0.01)
        # 強さも自動で選ばれ、その強さでの pitch に合わせる
        self.assertEqual(self.launcher.speed, self.ctl.model.choose_speed(50.0, 375.0)[0])
        self.assertAlmostEqual(pitch, self.ctl.model.solve(50.0, 375.0, self.launcher.speed).pitch_deg, delta=0.01)
        self.assertTrue(st.settled)
        # 同じ位置なら送り直さない(不感帯)
        n = len(self.launcher.aims)
        self.step(n=5)
        self.assertEqual(len(self.launcher.aims), n)

    def test_person_lost_holds_position(self):
        self.ctl.toggle_aim()
        self.step(n=5)
        n = len(self.launcher.aims)
        st = self.step(person_xz=None, dt=0.5, n=4)
        self.assertIsNone(st.person)
        self.assertIn(REASON_PERSON_LOST, st.auto_fire_reasons)
        self.assertEqual(len(self.launcher.aims), n)

    def test_auto_fire_needs_stable_person_and_settled_aim(self):
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        st = self.step(n=3)
        self.assertIn(REASON_PERSON_MOVING, st.auto_fire_reasons)   # 見つけた直後は撃たない
        self.assertEqual(self.launcher.fires, 0)
        self.step(n=40)   # 2 秒止まっている
        self.assertEqual(self.launcher.fires, 1)
        shot = self.log.get(None)
        expected_speed = self.ctl.model.choose_speed(50.0, 375.0)[0]   # 強さも自動で選ぶ
        self.assertEqual((shot.trigger, shot.speed, shot.session, shot.video_frame), ("auto", expected_speed, "s1", 123))
        self.assertAlmostEqual(shot.person_distance_cm, math.hypot(50.0, 400.0), delta=0.01)
        # 間隔を空ける
        self.step(n=20)
        self.assertEqual(self.launcher.fires, 1)
        self.step(n=int(config.AUTO_FIRE_INTERVAL_SEC / 0.05) + 2)
        self.assertEqual(self.launcher.fires, 2)

    def test_menu_interval_only_lengthens(self):
        """練習メニュー(段階6)の間隔:長くはできるが、AUTO_FIRE_INTERVAL_SEC より短くはできない。"""
        self.ctl.menu_interval_sec = 1.0
        self.assertEqual(self.ctl.fire_interval_sec(), config.AUTO_FIRE_INTERVAL_SEC)
        self.ctl.menu_interval_sec = config.AUTO_FIRE_INTERVAL_SEC + 3
        self.assertEqual(self.ctl.fire_interval_sec(), config.AUTO_FIRE_INTERVAL_SEC + 3)
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        self.step(n=40)
        self.assertEqual(self.launcher.fires, 1)
        self.step(n=int(config.AUTO_FIRE_INTERVAL_SEC / 0.05) + 2)
        self.assertEqual(self.launcher.fires, 1)                 # ふつうの間隔では、まだ撃たない
        self.step(n=int(3 / 0.05) + 2)
        self.assertEqual(self.launcher.fires, 2)

    def test_set_arc(self):
        self.assertTrue(self.ctl.set_arc(ballistics.ARC_HIGH))
        self.assertEqual(self.ctl.arc, ballistics.ARC_HIGH)
        self.assertFalse(self.ctl.set_arc(ballistics.ARC_HIGH))
        self.assertFalse(self.ctl.set_arc("bad"))
        self.assertFalse(self.ctl.fire_enabled)                  # 弾道を変えても撃ち始めない

    def test_auto_fire_ignores_distance(self):
        """距離では撃つ・撃たないを決めない:近すぎても遠すぎても、止まっていれば撃つ。"""
        for arc in (ballistics.ARC_LOW, ballistics.ARC_HIGH):
            for z in (100.0, 2000.0):
                with self.subTest(arc=arc, z=z):
                    self.tearDown()
                    self.setUp()
                    self.ctl.arc = arc
                    self.ctl.toggle_aim()
                    self.ctl.toggle_fire()
                    self.step(person_xz=(0.0, z), n=40)
                    self.assertEqual(self.launcher.fires, 1)

    def test_auto_fire_waits_for_motors(self):
        self.launcher.settle = False
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        st = self.step(n=40)
        self.assertIn(REASON_NOT_SETTLED, st.auto_fire_reasons)
        self.assertEqual(self.launcher.fires, 0)

    def test_moving_person_blocks_auto_fire(self):
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        for i in range(40):
            self.step(person_xz=(50.0 + i * 5, 375.0))
        self.assertEqual(self.launcher.fires, 0)

    def test_noisy_depth_holds_aim_and_still_fires(self):
        # 止まっている人でも、カメラが低いので奥行きは ±50cm ほど揺れる(2026-12-09 の実機)。
        # 揺れのたびに狙い直さず(発射機が上下に振れない)、自動発射もできること
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        self.step(n=20)
        n = len(self.launcher.aims)
        for i in range(60):
            self.step(person_xz=(50.0 + (i % 3) * 5, 375.0 + (50.0 if i % 2 else -50.0)))
        self.assertEqual(len(self.launcher.aims), n)
        self.assertEqual(self.launcher.fires, 1)

    def test_person_walking_away_reaims(self):
        self.ctl.toggle_aim()
        self.step(n=20)
        first = self.launcher.aims[-1]
        st = self.step(person_xz=(50.0, 600.0), n=20)
        self.assertNotEqual(self.launcher.aims[-1], first)
        self.assertAlmostEqual(st.person[1], 600.0)
        self.assertIn(REASON_PERSON_MOVING, st.auto_fire_reasons)   # 狙い直した直後は撃たない

    def test_auto_speed_follows_person_and_stops_with_roller(self):
        self.ctl.toggle_arc()                                # 高い弾道(ドライブは強さ固定)
        self.ctl.toggle_aim()
        self.step(person_xz=(0.0, 250.0), n=20)
        near = self.launcher.speed
        self.step(person_xz=(0.0, 700.0), n=20)            # 遠くへ動いた → 狙い直して強さも選び直す
        self.assertGreater(self.launcher.speed, near)
        self.assertEqual(self.launcher.speed, self.ctl.model.choose_speed(0.0, 700.0, ballistics.ARC_HIGH)[0])
        n = len(self.launcher.speeds)
        self.step(person_xz=(0.0, 720.0), n=20)            # 揺れの範囲 → 選び直さない
        self.assertEqual(len(self.launcher.speeds), n)
        self.launcher.speed = 0                             # 手でローラーを止めた(自動狙いのまま)
        self.step(person_xz=(0.0, 250.0), n=20)
        self.assertEqual(self.launcher.speed, 0)           # 勝手に回し直さない

    def test_fire_aborts_when_launcher_refuses(self):
        self.launcher.fire_reasons = ["シャトルを検知していません"]
        self.assertIsNone(self.ctl.fire("key"))
        self.assertEqual(self.log.all(), [])

    def test_fire_feedback_and_learning(self):
        self.step(n=20)
        shot = self.ctl.fire("key")
        self.assertIsNotNone(shot)
        self.assertFalse(shot.auto_aim)
        before = self.ctl.model.state.speeds_ms[2]
        self.ctl.handle_line("1m足りない\n")
        self.assertEqual(self.log.get(shot.shot_id).distance_error_cm, -100.0)
        self.assertLess(self.ctl.model.state.speeds_ms[2], before)   # 足りなかった → 遅いと学習
        self.ctl.handle_line("取り消し")
        self.assertAlmostEqual(self.ctl.model.state.speeds_ms[2], before)

    def test_feedback_without_shot(self):
        self.ctl.handle_line("1m足りない")   # 落ちない
        self.assertEqual(self.log.all(), [])

    def test_learning_persists_across_sessions(self):
        self.step(n=20)
        self.ctl.fire("key")
        self.ctl.handle_line("2m超えた")
        learned = self.ctl.model.state.speeds_ms[2]
        other = AutoController(FakeLauncher(), ShotLog(Path(self.dir.name), "s2"), clock=self.clock)
        self.assertAlmostEqual(other.model.state.speeds_ms[2], learned, delta=0.01)

    def fire_and_walk(self, z_after, seconds=None):
        """立ち位置 (50, 375) で撃ち、受け手が z_after まで動いて取ったことにして、判定まで進める。"""
        self.step(n=20)
        shot = self.ctl.fire("key")
        self.step(person_xz=(50.0, z_after), n=int((seconds or config.AUTO_LABEL_WINDOW_SEC) / 0.05) + 2)
        return self.log.get(shot.shot_id)

    def test_auto_judge_learns_from_catch_position(self):
        before = self.ctl.model.state.speeds_ms[2]
        shot = self.fire_and_walk(475.0)   # 1m 奥で取った → 飛びすぎ → 速いと学習
        self.assertEqual(shot.label_source(), "auto")
        self.assertAlmostEqual(shot.auto_catch_Z_cm, 475.0)
        self.assertAlmostEqual(shot.auto_move_cm, 100.0)
        self.assertGreater(self.ctl.model.state.speeds_ms[2], before)
        self.assertEqual(self.ctl.status().judging_ids, [])

    def test_judging_shown_until_window_ends(self):
        self.step(n=20)
        shot = self.ctl.fire("key")
        self.assertEqual(self.ctl.status().judging_ids, [shot.shot_id])
        self.step(n=10)
        self.assertEqual(self.ctl.status().judging_ids, [shot.shot_id])

    def test_next_shot_judges_previous_one(self):
        self.step(n=20)
        first = self.ctl.fire("key")
        self.step(person_xz=(50.0, 300.0), n=20)   # 1 秒で 75cm 手前に出て取った
        self.ctl.fire("key")
        self.assertAlmostEqual(self.log.get(first.shot_id).auto_catch_Z_cm, 300.0)

    def test_no_person_no_auto_judge(self):
        self.step(person_xz=None, n=20)
        shot = self.ctl.fire("key")
        self.step(person_xz=None, n=int(config.AUTO_LABEL_WINDOW_SEC / 0.05) + 2)
        self.assertIsNone(self.log.get(shot.shot_id).auto_catch_Z_cm)
        self.ctl.quick_label("short")                  # 人がいないのでキーも使えない
        self.assertEqual(self.log.get(shot.shot_id).quick_label, "")

    def test_lost_person_cannot_judge(self):
        self.step(n=20)
        shot = self.ctl.fire("key")
        self.step(person_xz=None, n=int(config.AUTO_LABEL_WINDOW_SEC / 0.05) + 2)
        shot = self.log.get(shot.shot_id)
        self.assertIsNone(shot.label_source())
        self.assertIn("短い", shot.auto_note)

    def test_quick_label_overrides_auto(self):
        shot = self.fire_and_walk(375.0)   # 動かなかった(見送った)→ 自動では「ちょうど」
        speed_auto = self.ctl.model.state.speeds_ms[2]
        self.ctl.quick_label("short")       # 人が「足りなかった」と直す
        self.assertEqual(self.log.get(shot.shot_id).label_source(), "key")
        self.assertLess(self.ctl.model.state.speeds_ms[2], speed_auto)
        self.ctl.handle_line("取り消し")
        self.assertAlmostEqual(self.ctl.model.state.speeds_ms[2], speed_auto)

    def test_text_overrides_key_and_auto(self):
        shot = self.fire_and_walk(475.0)
        self.ctl.quick_label("ok")
        self.ctl.handle_line("1m足りない")
        self.assertEqual(self.log.get(shot.shot_id).label_source(), "manual")

    def test_finish_judges_pending(self):
        self.step(n=20)
        shot = self.ctl.fire("key")
        self.step(person_xz=(50.0, 425.0), n=20)
        self.ctl.finish()
        self.assertAlmostEqual(self.log.get(shot.shot_id).auto_catch_Z_cm, 425.0)

    def test_auto_label_disabled(self):
        old = config.AUTO_LABEL_ENABLED
        config.AUTO_LABEL_ENABLED = False
        try:
            shot = self.fire_and_walk(475.0)
        finally:
            config.AUTO_LABEL_ENABLED = old
        self.assertIsNone(shot.auto_catch_Z_cm)

    def test_toggle_arc_reaims_and_is_recorded(self):
        self.ctl.toggle_aim()
        low_pitch = self.step(person_xz=(0.0, 400.0), n=5).solution.pitch_deg
        self.ctl.toggle_arc()
        st = self.step(person_xz=(0.0, 400.0), n=5)
        self.assertEqual(st.arc, ballistics.ARC_HIGH)
        self.assertLess(self.launcher.aims[-1][1], low_pitch - 10.0)
        self.assertEqual(self.launcher.speed, self.ctl.model.choose_speed(0.0, 400.0, ballistics.ARC_HIGH)[0])
        self.step(person_xz=(0.0, 400.0), n=20)
        self.assertEqual(self.ctl.fire("key").arc, ballistics.ARC_HIGH)
        self.ctl.toggle_arc()
        self.assertEqual(self.ctl.arc, ballistics.ARC_LOW)

    def test_toggle_fire_requires_aim(self):
        self.ctl.toggle_fire()
        self.assertFalse(self.ctl.fire_enabled)
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        self.assertTrue(self.ctl.fire_enabled)
        self.ctl.disable("test")
        self.assertFalse(self.ctl.aim_enabled or self.ctl.fire_enabled)


class ConsoleInputTest(unittest.TestCase):
    def test_reads_lines(self):
        import time
        from auto_main import ConsoleInput
        c = ConsoleInput(io.StringIO("1m足りない\n右に30cm\n"))
        c.start()
        deadline = time.time() + 2
        got = []
        while len(got) < 2 and time.time() < deadline:
            got += list(c.lines())
            time.sleep(0.01)
        self.assertEqual(got, ["1m足りない\n", "右に30cm\n"])


class SpeedLearnTest(unittest.TestCase):
    """速度学習版:ドライブの角度のまま、件数の少ない強さから順に N 発ずつ撃って、全部集まったら止める。"""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.log = ShotLog(Path(self.dir.name), "s1")
        self.clock = FakeClock()
        self.launcher = FakeLauncher(speed=2)
        self.ctl = AutoController(self.launcher, self.log, video=FakeVideo(), clock=self.clock,
                                  speed_learn=SpeedLearnPlan(2))
        self.ts = 0

    def tearDown(self):
        self.dir.cleanup()

    def step(self, n=1, person_xz=(30.0, 450.0)):
        st = None
        for _ in range(n):
            self.clock.t += 0.05
            self.ts += 1
            st = self.ctl.tick(Person(self.ts, *person_xz))
        return st

    def test_cycles_speeds_at_drive_pitch_then_stops(self):
        self.ctl.toggle_arc()                       # 弾道は変えられない
        self.assertEqual(self.ctl.arc, ballistics.ARC_LOW)
        self.ctl.toggle_aim()
        self.ctl.toggle_fire()
        st = self.step(n=int(60 / 0.05))
        shots = self.log.session_shots()
        self.assertEqual([s.speed for s in shots], [1, 1, 2, 2, 3, 3])   # 件数が同じなら弱い強さから
        self.assertTrue(all(s.pitch_deg == config.DRIVE_PITCH_DEG for s in shots))
        self.assertTrue(all(s.label_source() == "auto" for s in shots))   # 止まっている受け手 = その場で取った
        self.assertTrue(st.speed_learn.finished)
        self.assertFalse(self.ctl.fire_enabled)
        self.assertIn(REASON_SPEED_LEARN_DONE, st.auto_fire_reasons)
        self.assertEqual([(r.speed, r.done) for r in st.speed_learn.rows], [(1, 2), (2, 2), (3, 2)])
        # 結果から学習した速さが入っている
        self.assertTrue(all(r.learned_count == 2 for r in st.speed_learn.rows))

    def test_order_prefers_speeds_with_few_learned_shots(self):
        plan = SpeedLearnPlan(3)
        plan.start({1: 0, 2: 51, 3: 4})
        self.assertEqual(plan.order, [1, 3, 2])
        self.assertEqual(plan.current_speed({1: 3, 3: 1}), 3)
        self.assertIsNone(plan.current_speed({1: 3, 2: 3, 3: 3}))

    def test_unlabeled_shots_are_not_counted(self):
        unlabeled = make_shot(1, speed=1, pitch=config.DRIVE_PITCH_DEG)
        judging = make_shot(2, speed=1, pitch=config.DRIVE_PITCH_DEG)
        labeled = make_shot(3, speed=1, pitch=config.DRIVE_PITCH_DEG, quick_label="ok")
        other_pitch = make_shot(4, speed=1, pitch=-0.4, quick_label="ok")   # 手で角度を変えても数える
        counts = SpeedLearnPlan.counts([unlabeled, judging, labeled, other_pitch], judging_ids=[2])
        self.assertEqual(counts, {1: 3})

    def test_stopped_roller_is_not_restarted(self):
        self.launcher.speed = 0
        self.ctl.toggle_aim()
        self.ctl.speed_pending = False              # 「5」で止めた後と同じ
        self.step(n=40)
        self.assertEqual(self.launcher.speeds, [])


if __name__ == "__main__":
    unittest.main()
