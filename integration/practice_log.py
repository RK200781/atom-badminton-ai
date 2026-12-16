# -*- coding: utf-8 -*-
"""練習の記録:practice_logs/<セッション>/ に、IMU(補正した時刻付き)と出来事(発射・判定・声の操作など)を CSV で残す。

    plog = PracticeLog(config.PRACTICE_LOG_DIR, session)
    plog.imu(item)                                  # imu_sync.CorrectedImu
    plog.event("発射", shot_id=3, text="自動 強さ2", t_mono=...)
    plog.close()

**Git の管理外**(.gitignore。tests/test_privacy.py で確かめている)。発射の記録 shots_*.csv とは別。
発射の番号は shots.py の shot_id と同じ。

書き込みは別スレッドで行う(メインループを待たせない)。書けなくなったら(ディスクがいっぱい等)記録だけを止め、
ログに理由を出す(発射機の操作は止めない)。
"""

import csv
import datetime
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("launcher.practice")

IMU_COLUMNS = ["補正した時刻", "PCで受け取った時刻", "遅れ_ms", "装置ID", "連番", "時刻_us",
               "ax", "ay", "az", "gx", "gy", "gz", "加速度の大きさ", "角速度の大きさ"]
EVENT_COLUMNS = ["時刻", "monotonic", "種類", "発射番号", "内容"]
# 打ち返せたかの判定(段階3)。同じ発射に自動と人の行がありうる(人の入力を優先する。rally_check.py)
RALLY_COLUMNS = ["時刻", "発射番号", "出どころ", "結果", "理由", "スイングのピーク", "角速度_最大",
                 "点_前", "点_後", "除いた点", "大きさの変化_前", "大きさの変化_後", "人との距離の変化_前", "人との距離の変化_後"]
# フォーム(段階5):スイングごと・角度ごとに 1 行。角度は 3 次元の骨格から出した目安 [度]
FORM_COLUMNS = ["時刻", "発射番号", "スイングのピーク", "角度", "ピークに一番近い値", "最大", "最小", "フレーム数", "測れない理由"]
SOURCE_AUTO = "自動"
SOURCE_HUMAN = "人"

_STOP = object()


class PracticeLog:
    def __init__(self, directory: Path, session: str, flush_sec: float = 1.0, clock=time.monotonic):
        self.dir = Path(directory) / session
        self.imu_path = self.dir / "imu.csv"
        self.events_path = self.dir / "events.csv"
        self.rally_path = self.dir / "rally.csv"
        self.form_path = self.dir / "form.csv"
        self._clock = clock
        self._flush_sec = flush_sec
        self._q: "queue.Queue" = queue.Queue()
        self.error = ""
        self.imu_count = 0
        self.event_count = 0
        self._closed = False
        self.dir.mkdir(parents=True, exist_ok=True)
        self._imu_file = open(self.imu_path, "w", newline="", encoding="utf-8-sig")
        self._events_file = open(self.events_path, "w", newline="", encoding="utf-8-sig")
        self._rally_file = open(self.rally_path, "w", newline="", encoding="utf-8-sig")
        self._rally_csv = csv.writer(self._rally_file)
        self._rally_csv.writerow(RALLY_COLUMNS)
        self._rally_file.flush()
        self._form_file = open(self.form_path, "w", newline="", encoding="utf-8-sig")
        self._form_csv = csv.writer(self._form_file)
        self._form_csv.writerow(FORM_COLUMNS)
        self._form_file.flush()
        self._imu_csv = csv.writer(self._imu_file)
        self._events_csv = csv.writer(self._events_file)
        self._imu_csv.writerow(IMU_COLUMNS)
        self._events_csv.writerow(EVENT_COLUMNS)
        self._imu_file.flush()
        self._events_file.flush()
        self._thread = threading.Thread(target=self._run, name="practice-log", daemon=True)
        self._thread.start()

    @property
    def enabled(self) -> bool:
        return not self._closed and not self.error

    # ---- メインループから(待たない) ----

    def imu(self, item) -> None:
        if self.enabled:
            self._q.put(("imu", item))

    def event(self, kind: str, shot_id: Optional[int] = None, text: str = "", t_mono: float = None) -> None:
        if self.enabled:
            t = self._clock() if t_mono is None else t_mono
            self._q.put(("event", (datetime.datetime.now(), t, kind, shot_id, text)))

    def rally(self, shot_id: int, result: str, source: str = SOURCE_AUTO, reason: str = "", evidence=None) -> None:
        """打ち返せたかの判定を 1 行(自動の判定 RallyResult の中身、または人の入力)。"""
        if self.enabled:
            self._q.put(("rally", (datetime.datetime.now(), shot_id, source, result, reason, evidence)))

    def form(self, shot_id: Optional[int], summary) -> None:
        """スイング 1 回のフォーム(form.FormSummary)。"""
        if self.enabled:
            self._q.put(("form", (datetime.datetime.now(), shot_id, summary)))

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(_STOP)
        self._thread.join(timeout)
        for f in (self._imu_file, self._events_file, self._rally_file, self._form_file):
            try:
                f.close()
            except OSError:
                pass

    # ---- 書き込みのスレッド ----

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=self._flush_sec)
            except queue.Empty:
                item = None
            if item is _STOP:
                self._flush()
                return
            if item is not None and not self.error:
                try:
                    self._write(*item)
                except Exception as e:      # 記録だけを止める
                    self.error = f"練習の記録を書けなくなりました({type(e).__name__}: {e})"
                    log.error("%s。記録だけを止めます(発射機の操作はそのまま)。", self.error)
            if time.monotonic() - last_flush >= self._flush_sec:
                self._flush()
                last_flush = time.monotonic()

    def _write(self, kind, payload) -> None:
        if kind == "imu":
            c, s = payload, payload.sample
            self._imu_csv.writerow([f"{c.t:.6f}", f"{s.pc_time:.6f}", f"{c.delay * 1000:.1f}", s.device_id, s.seq,
                                    s.stick_us, f"{s.ax:.4f}", f"{s.ay:.4f}", f"{s.az:.4f}",
                                    f"{s.gx:.2f}", f"{s.gy:.2f}", f"{s.gz:.2f}",
                                    f"{s.accel_mag:.4f}", f"{s.gyro_mag:.2f}"])
            self.imu_count += 1
        elif kind == "rally":
            wall, shot_id, source, result, reason, e = payload

            def f(x, fmt):
                return "" if x is None else format(x, fmt)
            self._rally_csv.writerow([
                wall.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], shot_id, source, result, reason,
                f(getattr(e, "swing_peak_t", None), ".6f"), f(getattr(e, "swing_dps", None), ".0f"),
                f(getattr(e, "points_before", None), "d"), f(getattr(e, "points_after", None), "d"),
                f(getattr(e, "dropped_points", None), "d"),
                f(getattr(e, "size_slope_before", None), ".3f"), f(getattr(e, "size_slope_after", None), ".3f"),
                f(getattr(e, "person_slope_before", None), ".3f"), f(getattr(e, "person_slope_after", None), ".3f")])
        elif kind == "form":
            wall, shot_id, summary = payload
            stamp = wall.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            sid = "" if shot_id is None else shot_id
            for name, a in summary.angles.items():
                self._form_csv.writerow([stamp, sid, f"{summary.peak_t:.6f}", name, f"{a.at_peak:.1f}",
                                         f"{a.max:.1f}", f"{a.min:.1f}", a.frames, ""])
            for name, why in summary.missing.items():
                self._form_csv.writerow([stamp, sid, f"{summary.peak_t:.6f}", name, "", "", "", "", why])
        else:
            wall, t, ev, shot_id, text = payload
            self._events_csv.writerow([wall.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], f"{t:.6f}", ev,
                                       "" if shot_id is None else shot_id, text])
            self.event_count += 1

    def _flush(self) -> None:
        if self.error:
            return
        try:
            self._imu_file.flush()
            self._events_file.flush()
            self._rally_file.flush()
            self._form_file.flush()
        except Exception as e:
            self.error = f"練習の記録を書けなくなりました({type(e).__name__}: {e})"
            log.error("%s。記録だけを止めます(発射機の操作はそのまま)。", self.error)


def read_imu_csv(path: Path):
    """practice_logs/<セッション>/imu.csv → (補正した時刻のリスト, 加速度の大きさのリスト)。camera_latency.py が使う。"""
    times, accel = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            times.append(float(row["補正した時刻"]))
            accel.append(float(row["加速度の大きさ"]))
    order = sorted(range(len(times)), key=times.__getitem__)
    return [times[i] for i in order], [accel[i] for i in order]


def read_events_csv(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_rally_csv(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_form_csv(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
