# -*- coding: utf-8 -*-
"""
速度学習版(auto_main.py --speed-learn):強さ(1〜3)と発射の速さ [m/s] の対応表を、ドライブの撃ち方で集め直す。

  - 角度はドライブと同じ DRIVE_PITCH_DEG に固定し、左右(yaw)だけ人に向ける(本番と同じ撃ち方)。
  - 強さはプログラムが決める。学習に使った件数が少ない強さから順に、1つの強さで SPEED_LEARN_SHOTS 発
    集まったら次の強さへ進む(受け手は強さごとに1か所に立てばよい)。全部集まったら自動発射を止める。
  - 結果は普段の自動版と同じ(受け手が取った位置の自動判定、見送ったら Z/X/C キーか文章)。
    同じ記録フォルダに書くので、次に普段の自動版を起動すれば、更新された対応表がそのまま使われる。
  - 数えるのは、このセッションで撃った「結果がある」発射と、自動判定の途中の発射。
    結果が付かなかった発射は数えない(その分もう一度撃つ)。
"""

import logging
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import ballistics
import config
from shots import Shot

log = logging.getLogger("launcher.speed_learn")

PITCH_MATCH_DEG = 0.5   # この角度の差までを「ドライブの角度で撃った発射」として数える


@dataclass
class SpeedLearnRow:
    speed: int
    done: int                       # 集まった数(結果あり+判定中)
    target: int
    speed_ms: Optional[float]       # 今の学習した速さ
    learned_count: int              # 学習に使った件数(記録フォルダ全体)
    catch_distance_cm: Optional[float]   # 今の学習の値で、受け手が取る高さを通る距離(立つ位置の目安)


@dataclass
class SpeedLearnStatus:
    rows: List[SpeedLearnRow]
    current: Optional[int]          # 今集めている強さ(全部集まったら None)

    @property
    def finished(self) -> bool:
        return self.current is None


class SpeedLearnPlan:
    def __init__(self, shots_per_speed: int = None, speeds: Sequence[int] = None):
        self.shots_per_speed = int(shots_per_speed or config.SPEED_LEARN_SHOTS)
        self.speeds = list(speeds or config.SPEED_LEARN_SPEEDS)
        self.order: Optional[List[int]] = None    # 最初に status() を呼んだときに決める(途中で変えない)
        self._catch_cache: Dict[float, Optional[float]] = {}

    def start(self, speed_counts: Dict[int, int]) -> None:
        """集める順を決める:学習に使った件数が少ない強さから(同じなら弱い強さから)。"""
        self.order = sorted(self.speeds, key=lambda s: (speed_counts.get(s, 0), s))
        log.info("速度学習:強さ %s の順に %d 発ずつ集めます(角度 %+.1f° 固定)。",
                 " → ".join(str(s) for s in self.order), self.shots_per_speed, config.DRIVE_PITCH_DEG)

    @staticmethod
    def counts(session_shots: Iterable[Shot], judging_ids: Iterable[int]) -> Dict[int, int]:
        judging = set(judging_ids)
        out: Dict[int, int] = {}
        for s in session_shots:
            if s.pitch_deg is None or abs(s.pitch_deg - config.DRIVE_PITCH_DEG) > PITCH_MATCH_DEG:
                continue
            if s.label_source() is None and s.shot_id not in judging:
                continue
            out[s.speed] = out.get(s.speed, 0) + 1
        return out

    def current_speed(self, counts: Dict[int, int]) -> Optional[int]:
        for speed in self.order or []:
            if counts.get(speed, 0) < self.shots_per_speed:
                return speed
        return None

    def catch_distance_cm(self, speed_ms: Optional[float]) -> Optional[float]:
        """ドライブの角度で、受け手が取る高さ(CATCH_HEIGHT_CM)を下りながら通る距離(発射口から)。"""
        if speed_ms is None:
            return None
        key = round(speed_ms, 2)
        if key not in self._catch_cache:
            d = float(ballistics.ranges_cm([-config.DRIVE_PITCH_DEG], key,
                                           target_height_cm=config.CATCH_HEIGHT_CM)[0])
            self._catch_cache[key] = None if math.isnan(d) else d
        return self._catch_cache[key]

    def status(self, session_shots, judging_ids, model_state) -> SpeedLearnStatus:
        if self.order is None:
            self.start(model_state.speed_counts)
        counts = self.counts(session_shots, judging_ids)
        rows = []
        for speed in self.order:
            v = model_state.speeds_ms.get(speed)
            rows.append(SpeedLearnRow(speed, counts.get(speed, 0), self.shots_per_speed, v,
                                      model_state.speed_counts.get(speed, 0), self.catch_distance_cm(v)))
        return SpeedLearnStatus(rows, self.current_speed(counts))
