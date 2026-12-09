# -*- coding: utf-8 -*-
"""学習の効果の確認(learning_report.py)のテスト。実機・カメラは使わない。"""

import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ballistics  # noqa: E402
import config  # noqa: E402
import learning_report  # noqa: E402
from aiming import AimModel  # noqa: E402
from shots import Shot, ShotLog  # noqa: E402

TRUE_SPEED = 7.5           # 「本当の」強さ 2 の速さ(初期値 9.0 とずれている)
ELEVATIONS = [5.0, 10.0, 15.0, 8.0, 12.0, 6.0]


def make_shot(i, elevation, *, landing=None, quick="", person=None, lateral=None, yaw=0.0, speed=2,
              auto_aim=True):
    return Shot(shot_id=i, session="20261201_100000_test", time=f"2026-12-01 10:{i:02d}:00.000",
                trigger="auto", speed=speed, yaw_deg=yaw, pitch_deg=-elevation, auto_aim=auto_aim,
                person_distance_cm=person, person_yaw_deg=0.0 if person is not None else None,
                landing_distance_cm=landing, lateral_cm=lateral, quick_label=quick)


def true_landing(elevation):
    return ballistics.ranges_cm([elevation], TRUE_SPEED, target_height_cm=config.MANUAL_LABEL_HEIGHT_CM)[0]


class LearningReportTest(unittest.TestCase):
    def test_learning_reduces_prediction_error(self):
        shots = [make_shot(i + 1, el, landing=float(true_landing(el)), person=float(true_landing(el)) + 50)
                 for i, el in enumerate(ELEVATIONS)]
        evals = learning_report.evaluate(shots)
        self.assertEqual(len(evals), len(shots))
        # 最初の発射は学習の記録が無いので、学習ありも初期値と同じ
        self.assertEqual(evals[0].learned_count, 0)
        self.assertAlmostEqual(evals[0].speed_learned_ms, config.INITIAL_LAUNCH_SPEED_MS[2])
        # 2発目以降は、前の記録で学習した値なので、本当の速さに近い
        for e in evals[1:]:
            self.assertAlmostEqual(e.speed_learned_ms, TRUE_SPEED, delta=0.3)
        before = learning_report.mean_abs(e.err_initial_cm for e in evals[1:])
        after = learning_report.mean_abs(e.err_learned_cm for e in evals[1:])
        self.assertLess(after, before * 0.3)
        # 実際の外れ方は「落ちた位置 − 人の立ち位置」
        self.assertAlmostEqual(evals[0].aim_miss_cm, -50.0, delta=0.01)

    def test_does_not_use_its_own_result(self):
        # 1発しか無ければ、学習ありも初期値のまま(自分の結果を見てから当てない)
        shot = make_shot(1, 10.0, landing=float(true_landing(10.0)))
        (e,) = learning_report.evaluate([shot])
        self.assertAlmostEqual(e.err_learned_cm, e.err_initial_cm)

    def test_matches_live_learning(self):
        # 最後の発射で使った学習の値は、それより前の記録で AimModel.learn した値と同じ
        shots = [make_shot(i + 1, el, landing=float(true_landing(el))) for i, el in enumerate(ELEVATIONS)]
        shots.append(make_shot(len(shots) + 1, 9.0, speed=1, landing=300.0))
        shots.append(make_shot(len(shots) + 1, 9.0, speed=3, landing=500.0))
        evals = learning_report.evaluate(shots)
        model = AimModel()
        model.learn(shots[:-1])
        self.assertAlmostEqual(evals[-1].speed_learned_ms, model.state.speeds_ms[3], places=6)

    def test_yaw_bias_reduces_lateral_error(self):
        # 発射機がいつも右に 3° ずれて飛ぶ(向けた方向より右に落ちる)
        shots = []
        for i, el in enumerate(ELEVATIONS):
            d = float(true_landing(el))
            lateral = d * 0.0524   # tan(3°)
            shots.append(make_shot(i + 1, el, landing=d, person=d, lateral=lateral))
        evals = learning_report.evaluate(shots)
        before = learning_report.mean_abs(e.lateral_initial_cm for e in evals[1:])
        after = learning_report.mean_abs(e.lateral_learned_cm for e in evals[1:])
        self.assertGreater(before, 10.0)
        self.assertLess(after, 1.0)

    def test_key_labels_match_rate(self):
        # 本当の速さは初期値より遅いので、人の立ち位置を「初期値で計算した位置」にすると、実際は足りない
        shots = []
        for i, el in enumerate(ELEVATIONS):
            person = float(ballistics.range_cm(el, config.INITIAL_LAUNCH_SPEED_MS[2]))
            shots.append(make_shot(i + 1, el, quick="short", person=person))
        evals = learning_report.evaluate(shots)
        self.assertEqual(learning_report.rate(e.key_match_initial for e in evals), 0.0)
        self.assertGreater(learning_report.rate(e.key_match_learned for e in evals[1:]), 0.5)

    def test_unlabeled_shots_are_skipped(self):
        shots = [make_shot(1, 10.0), make_shot(2, 10.0, landing=float(true_landing(10.0)))]
        evals = learning_report.evaluate(shots)
        self.assertEqual([e.shot.shot_id for e in evals], [2])

    def test_report_csv_and_plot_from_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = ShotLog(tmp, "20261201_100000_test")
            for i, el in enumerate(ELEVATIONS):
                log.add(make_shot(i + 1, el, landing=float(true_landing(el)), person=float(true_landing(el)) + 30))
            log.add(make_shot(len(ELEVATIONS) + 1, 10.0, quick="ok", person=float(true_landing(10.0))))
            out = io.StringIO()
            sys_stdout = sys.stdout
            try:
                sys.stdout = out
                learning_report.main(["--shots-dir", str(tmp), "--block", "3",
                                      "--csv", str(tmp / "r.csv"), "--plot", str(tmp / "r.png")])
            finally:
                sys.stdout = sys_stdout
            text = out.getvalue()
            self.assertIn("学習なし", text)
            self.assertIn("学習あり", text)
            self.assertIn("一致率", text)
            rows = (tmp / "r.csv").read_text(encoding="utf-8-sig").splitlines()
            self.assertEqual(len(rows), 1 + len(ELEVATIONS) + 1)
            self.assertEqual(rows[0].split(","), learning_report.CSV_COLUMNS)
            try:
                import matplotlib  # noqa: F401
                self.assertGreater((tmp / "r.png").stat().st_size, 1000)
            except ImportError:
                pass
            # 記録のファイルは増えていない(読むだけ)
            self.assertEqual(sorted(p.name for p in tmp.glob("shots_*.csv")), ["shots_20261201_100000_test.csv"])

    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            sys_stdout = sys.stdout
            try:
                sys.stdout = out
                learning_report.main(["--shots-dir", tmp])
            finally:
                sys.stdout = sys_stdout
            self.assertIn("まだありません", out.getvalue())


if __name__ == "__main__":
    unittest.main()
