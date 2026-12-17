# -*- coding: utf-8 -*-
"""
発射ごとの記録(自動版)。

発射するたびに1行を作り、結果をその行に書き足す。結果には3種類あり、学習では次の順に優先する:
  1. ターミナルで入力した文章(feedback.py。「1m足りない」など数字がある)
  2. キー入力(Z:足りない / X:ちょうど / C:超えた。数字は無い)
  3. 自動判定(catch_label.py。受け手が取りに行った位置)
記録はセッション(起動)ごとに shots/shots_<セッション>.csv に分け、学習(aiming.py)はフォルダの中の
すべてのファイルから行う。Git で共有して、どの PC でも同じ学習の状態を再現するため
(ファイルが分かれているので、複数の PC で記録しても衝突しない)。
変更のたびに、このセッションのファイル全体を書き直す(1セッション数百件程度なので十分速い)。
"""

import csv
import logging
import math
import os
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List, Optional, Tuple

import config
from feedback import Feedback

log = logging.getLogger("launcher.shots")


@dataclass
class Shot:
    shot_id: int
    session: str                 # セッション(起動)ごとの日時
    time: str                    # 発射した時刻
    trigger: str                 # "key"(1 キー)/ "auto"(自動発射)
    speed: int                   # 強さ 1〜3。初心者モードの発射は 0(強さの段階ではない出力。実際の出力は power_percent)
    yaw_deg: float               # 発射したときの yaw(現在角。分からなければ目標角)
    pitch_deg: float             # 発射したときの pitch(同上。マイナスが上)
    auto_aim: bool               # 自動で狙っていたか
    person_X_cm: Optional[float] = None    # 人の立ち位置(カメラ基準。人がいなければ空)
    person_Z_cm: Optional[float] = None
    person_method: str = ""
    person_distance_cm: Optional[float] = None  # 発射口から人の立ち位置まで(水平)
    person_yaw_deg: Optional[float] = None      # 発射口から見た人の方向
    launch_speed_ms: Optional[float] = None     # このとき使っていた発射の速さ(学習の値)
    yaw_bias_deg: Optional[float] = None        # このとき使っていた yaw のずれ(学習の値)
    predicted_distance_cm: Optional[float] = None  # 計算で予想した飛距離
    video: str = ""              # セッションの録画ファイル名
    video_frame: Optional[int] = None  # 発射した瞬間のフレーム番号(0 始まり)
    # ---- ターミナルで入力した結果 ----
    feedback_text: str = ""
    distance_error_cm: Optional[float] = None   # 人の立ち位置より 奥 +、手前 −
    landing_distance_cm: Optional[float] = None  # 発射口から落ちた位置まで
    lateral_cm: Optional[float] = None           # 人の立ち位置より 右 +、左 −(発射機から見て)
    arc: str = ""                # 撃った時の弾道の設定("low" / "high"。H キー)
    # ---- キー入力した結果(Z/X/C) ----
    quick_label: str = ""        # "short"(足りない)/ "ok"(ちょうど)/ "long"(超えた)
    # ---- 自動判定(受け手が取りに行った位置) ----
    auto_catch_X_cm: Optional[float] = None   # 取った位置(カメラ基準)。判定できなければ空
    auto_catch_Z_cm: Optional[float] = None
    auto_move_cm: Optional[float] = None      # 撃った時の立ち位置からの移動量
    auto_note: str = ""                       # 判定できなかった理由など
    # ---- モード(2026-12-17 から。前の記録では空 = 通常モード・強さの決まった出力) ----
    power_percent: Optional[int] = None       # 発射したときのローラーの出力 [%]
    mode: str = ""                            # "beginner"(初心者モード)/ "normal"(通常モード)

    def learn_speed(self) -> Optional[int]:
        """強さ 1〜3 の学習(発射の速さ)に使うときの強さ。使わない発射は None。

        初心者モードの発射(出力 BEGINNER_ROLLER_PERCENT。速さは未測定)と、記録した出力が強さの決まった出力と
        違う発射は、強さ 1〜3 の学習に混ぜない。前の記録(power_percent・mode が空)は今までどおり使う。
        """
        if self.speed not in (1, 2, 3) or self.mode == MODE_BEGINNER:
            return None
        if self.power_percent is not None and self.power_percent != config.ROLLER_POWER_PERCENT[self.speed]:
            return None
        return self.speed

    @property
    def elevation_deg(self) -> float:
        return -self.pitch_deg

    def actual_distance_cm(self) -> Optional[float]:
        """実際に落ちた位置までの距離(発射口から)。分からなければ None。"""
        if self.landing_distance_cm is not None:
            return self.landing_distance_cm
        if self.distance_error_cm is not None and self.person_distance_cm is not None:
            return self.person_distance_cm + self.distance_error_cm
        return None

    def auto_catch_from_muzzle(self) -> Optional[Tuple[float, float]]:
        """自動判定で取った位置 → (発射口から見た方向 [deg], 発射口からの水平距離 [cm])。無ければ None。"""
        if self.auto_catch_X_cm is None or self.auto_catch_Z_cm is None:
            return None
        forward = self.auto_catch_Z_cm + config.LAUNCHER_MUZZLE_BEHIND_CAMERA_CM
        return math.degrees(math.atan2(self.auto_catch_X_cm, forward)), math.hypot(self.auto_catch_X_cm, forward)

    def label_source(self) -> Optional[str]:
        """学習に使う結果の種類:"manual"(文章)/ "key" / "auto" / None(使える結果が無い)。"""
        if self.actual_distance_cm() is not None:
            return "manual"
        if self.quick_label and self.person_distance_cm is not None:
            return "key"
        if self.auto_catch_from_muzzle() is not None:
            return "auto"
        return None

    def result_text(self) -> str:
        """画面に出す、この発射の結果の要約。"""
        source = self.label_source()
        if source == "manual" or (self.feedback_text and source is None):
            return f"入力: {self.feedback_text}"
        if source == "key":
            return f"キー: {QUICK_LABEL_TEXT.get(self.quick_label, self.quick_label)}"
        if source == "auto":
            direction, distance = self.auto_catch_from_muzzle()
            parts = []
            if self.person_distance_cm is not None:
                e = distance - self.person_distance_cm
                parts.append(f"{abs(e) / 100:.2f}m {'奥' if e >= 0 else '手前'}")
            if self.person_yaw_deg is not None:
                lateral = math.tan(math.radians(direction - self.person_yaw_deg)) * distance
                parts.append(f"{'右' if lateral >= 0 else '左'} {abs(lateral):.0f}cm")
            return "自動: 取った位置 " + "、".join(parts)
        if self.auto_note:
            return f"自動: 判定できず({self.auto_note})"
        return ""

    def actual_direction_deg(self) -> Optional[float]:
        """実際に落ちた方向(発射口から見た yaw)。分からなければ None。

        左右のずれは、人がいたときは人の立ち位置から、いなかったときは発射機が向いていた方向からのずれとする。
        文章で左右を入力していなければ、自動判定(取った位置の方向)を使う。ただし、距離をキーで
        入力した発射では使わない(キーで直すのは、取りに行かなかったなど自動判定が当てにならないとき)。
        """
        if self.lateral_cm is None:
            if self.label_source() == "auto":
                return self.auto_catch_from_muzzle()[0]
            return None
        reference = self.person_yaw_deg if self.person_yaw_deg is not None else self.yaw_deg
        distance = self.actual_distance_cm() or self.person_distance_cm
        if not distance or distance <= 0:
            return None
        return reference + math.degrees(math.atan2(self.lateral_cm, distance))


MODE_BEGINNER, MODE_NORMAL = "beginner", "normal"
MODE_LABELS = {MODE_BEGINNER: "初心者モード", MODE_NORMAL: "通常モード"}

QUICK_LABELS = ("short", "ok", "long")
QUICK_LABEL_TEXT = {"short": "足りない", "ok": "ちょうど", "long": "超えた"}

# 「取り消し」で元に戻す、人が入力した結果の項目
_HUMAN_FIELDS = ("feedback_text", "distance_error_cm", "landing_distance_cm", "lateral_cm", "quick_label")

FILE_PREFIX = "shots_"
_FIELDS = [f.name for f in fields(Shot)]
_TYPES = {f.name: str(f.type) for f in fields(Shot)}   # 例 "<class 'int'>"、"typing.Optional[float]"


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if math.isfinite(value) else ""
    return str(value)


def _from_text(name: str, text: str):
    t = _TYPES[name]
    if text == "":
        return "" if t == "<class 'str'>" else None
    if "bool" in t:
        return text == "1"
    if "int" in t:
        return int(float(text))
    if "float" in t:
        return float(text)
    return text


class ShotLog:
    """発射の記録。セッション(起動)ごとに shots_<セッション>.csv を1つ作り、そこにだけ書く。

    学習には、フォルダの中のすべての shots_*.csv(他の PC や前のセッションの分も)を使う。
    ファイルをセッションごとに分けているので、複数の PC の記録を Git で共有しても衝突しない。
    発射の番号(shot_id)はセッションの中での通し番号で、「#3」はこのセッションの 3 番を指す。
    """

    def __init__(self, directory: Path, session: str):
        self.directory = Path(directory)
        self.session = session
        self.path = self.directory / f"{FILE_PREFIX}{session}.csv"
        self._lock = threading.Lock()
        self._past: List[Shot] = []   # 他のセッションの記録(読むだけ)
        self._shots: List[Shot] = []  # このセッションの記録
        self._undo_stack = []         # (発射, 入力前の値)
        self._load_past()

    def _load_past(self) -> None:
        files = sorted(p for p in self.directory.glob(f"{FILE_PREFIX}*.csv") if p != self.path)
        for path in files:
            try:
                with open(path, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        try:
                            self._past.append(Shot(**{k: _from_text(k, row.get(k, "")) for k in _FIELDS}))
                        except Exception as e:
                            log.warning("%s の1行を読めませんでした(飛ばします): %s", path.name, e)
            except OSError as e:
                log.warning("%s を読めませんでした(飛ばします): %s", path.name, e)
        log.info("これまでの発射の記録を読み込みました: %d 件(%d ファイル、%s)", len(self._past), len(files), self.directory)

    def _save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(_FIELDS)
            for s in self._shots:
                w.writerow([_to_text(getattr(s, k)) for k in _FIELDS])
        os.replace(tmp, self.path)

    # ---- 操作 ------------------------------------------------------------------

    def next_id(self) -> int:
        with self._lock:
            return max((s.shot_id for s in self._shots), default=0) + 1

    def add(self, shot: Shot) -> None:
        with self._lock:
            self._shots.append(shot)
            self._save()

    def all(self) -> List[Shot]:
        """これまでの全セッション(古い順)+このセッションの記録。学習に使う。"""
        with self._lock:
            return self._past + self._shots

    def session_shots(self) -> List[Shot]:
        with self._lock:
            return list(self._shots)

    def get(self, shot_id: Optional[int]) -> Optional[Shot]:
        """このセッションの番号の発射。None なら一番新しい発射。"""
        with self._lock:
            if not self._shots:
                return None
            if shot_id is None:
                return self._shots[-1]
            return next((s for s in self._shots if s.shot_id == shot_id), None)

    def apply_feedback(self, shot: Shot, fb: Feedback) -> None:
        """入力した結果を書き足す。入力に含まれている項目だけ上書きする(続けて入力して足していける)。"""
        with self._lock:
            before = {k: getattr(shot, k) for k in _HUMAN_FIELDS}
            self._undo_stack.append((shot, before))
            shot.feedback_text = f"{shot.feedback_text} / {fb.text}" if shot.feedback_text else fb.text
            if fb.landing_distance_cm is not None:
                shot.landing_distance_cm = fb.landing_distance_cm
                shot.distance_error_cm = None
            if fb.distance_error_cm is not None:
                shot.distance_error_cm = fb.distance_error_cm
                shot.landing_distance_cm = None
            if fb.lateral_cm is not None:
                shot.lateral_cm = fb.lateral_cm
            self._save()

    def apply_quick(self, shot: Shot, label: str) -> None:
        """キー入力の結果(short / ok / long)を書く。前のキー入力は上書きする。"""
        if label not in QUICK_LABELS:
            raise ValueError(label)
        with self._lock:
            self._undo_stack.append((shot, {k: getattr(shot, k) for k in _HUMAN_FIELDS}))
            shot.quick_label = label
            self._save()

    def apply_auto(self, shot: Shot, result) -> None:
        """自動判定の結果(catch_label.CatchResult)を書く。取り消しの対象にはしない。"""
        with self._lock:
            shot.auto_catch_X_cm = result.X_cm
            shot.auto_catch_Z_cm = result.Z_cm
            shot.auto_move_cm = result.move_cm
            shot.auto_note = result.note
            self._save()

    def undo(self) -> Optional[int]:
        """直前の入力を取り消す。取り消した発射の番号(無ければ None)。"""
        with self._lock:
            if not self._undo_stack:
                return None
            shot, before = self._undo_stack.pop()
            for k, v in before.items():
                setattr(shot, k, v)
            self._save()
            return shot.shot_id
