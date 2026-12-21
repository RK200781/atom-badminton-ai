# -*- coding: utf-8 -*-
"""
自動版の中心:人の立ち位置に向けて狙い、(オンなら)自動で発射し、発射ごとに記録して、
結果から学習し直す。結果は3通り(学習ではこの順に優先):
  - ターミナルに入力した文章(「1m足りない」など)
  - キー入力(Z:足りない / X:ちょうど / C:超えた)
  - 自動判定:撃った後、受け手が取りに行った位置をカメラで追い、撃った時の立ち位置との差を結果にする
    (catch_label.py。撃ってから AUTO_LABEL_WINDOW_SEC 後、または次の発射のときに判定する)

main ループ(auto_main.py)から UI の周期ごとに tick() を呼ぶ。モーターや Arduino への指令は
手動版と同じ Launcher(aim / fire)を通すので、手動版の安全の仕組み(発射の条件、停止、可動範囲)はそのまま効く。
"""

import collections
import datetime
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import List, Optional

import ballistics
import config
from aiming import AimModel, AimSolution
from catch_label import estimate_catch
from feedback import HELP_TEXT, parse_command
from shots import MODE_BEGINNER, MODE_LABELS, MODE_NORMAL, QUICK_LABEL_TEXT, Shot, ShotLog
from speed_learn import SpeedLearnPlan, SpeedLearnStatus

log = logging.getLogger("launcher.auto")

REASON_AIM_OFF = "自動狙いがオフ(M キー)"
REASON_PERSON_LOST = "人を見失っています"
REASON_PERSON_MOVING = "人が動いています"
REASON_NO_PITCH = "強さが 0 なので pitch が決まっていません"
REASON_NOT_SETTLED = "狙いを合わせている途中です"
REASON_MOTORS_STOPPED = "モーターの保持ループが止まっています"
REASON_SPEED_LEARN_DONE = "速度学習は全部の強さで集まりました"


def custom_output(feeder) -> bool:
    """ローラーが、強さ 1〜3 の決まった出力ではない出力(初心者モードの出力)で回る設定か。"""
    speed, percent = feeder.speed, getattr(feeder, "percent", None)
    return speed in (1, 2, 3) and percent is not None and percent != config.ROLLER_POWER_PERCENT[speed]


@dataclass
class AutoStatus:
    aim_enabled: bool
    fire_enabled: bool
    arc: str                             # 弾道 "low" / "high"
    person: Optional[tuple]              # ならした立ち位置 (X, Z) [cm]。見失っていれば None
    person_age_sec: Optional[float]      # 最後に人を見てからの秒数
    solution: Optional[AimSolution]
    settled: bool
    auto_fire_reasons: List[str]         # 自動発射しない理由(空なら条件がそろっている)
    last_shot: Optional[Shot]
    model_text: str
    video_name: Optional[str]
    recent_shots: List[Shot] = field(default_factory=list)
    judging_ids: List[int] = field(default_factory=list)   # 自動判定の途中の発射の番号
    speed_pending: bool = False          # 人を見つけたら強さを自動で決める(声の「スタート」の後)
    speed_learn: Optional[SpeedLearnStatus] = None   # 速度学習版のときの進み具合
    beginner: bool = False               # 初心者モード(False なら通常モード)


@dataclass
class _PendingCatch:
    """撃った後、受け手の立ち位置を集めている発射(自動判定の途中)。"""
    shot: Shot
    t_fire: float
    baseline: tuple                       # 撃った時の立ち位置 (X, Z)
    samples: list = field(default_factory=list)   # (時刻, X, Z)


class AutoController:
    def __init__(self, launcher, shot_log: ShotLog, model: Optional[AimModel] = None, video=None,
                 clock=time.monotonic, speed_learn: Optional[SpeedLearnPlan] = None, beginner: bool = False):
        self.launcher = launcher
        self.shot_log = shot_log
        self.model = model or AimModel()
        self.session = shot_log.session
        self.video = video
        self._clock = clock
        self.aim_enabled = False
        self.fire_enabled = False
        self.speed_pending = False      # True なら、人を見つけたときに強さを自動で決める
        self.arc = config.AIM_ARC_DEFAULT
        self._history = collections.deque()   # (時刻, X, Z)
        self._last_person_ts = None
        self._last_method = ""
        self._last_seen = None
        self._last_fire = None
        self._solution: Optional[AimSolution] = None
        self._smoothed = None
        self._aim_point = None          # 狙っている立ち位置 (X, Z)。ならした位置が大きく動くまで変えない
        self._aim_since = None          # _aim_point を決めた時刻
        self._speed_for = None          # 強さを選んだときの _aim_since(狙う立ち位置が変わったら選び直す)
        self._pending: List[_PendingCatch] = []
        # 出来事を知らせる先 f(種類, 発射番号, 内容, monotonic)。練習の記録(practice_log.py)が使う。
        # 知らせるだけで、撃つ条件や撃ち方には関わらない。知らせる先でエラーが起きたら、知らせるのをやめる
        self.on_event = None
        # 練習メニュー(段階6)のセットの発射の間隔。AUTO_FIRE_INTERVAL_SEC より長いときだけ効く(短くはできない)
        self.menu_interval_sec: Optional[float] = None
        # 速度学習版:弾道はドライブに固定し、強さは speed_learn が決める
        self.speed_learn = speed_learn
        self._speed_learn_status: Optional[SpeedLearnStatus] = None
        if speed_learn is not None:
            self.arc = ballistics.ARC_LOW
        # 初心者モード:弾道はドライブだけ、ローラーは BEGINNER_ROLLER_PERCENT、pitch は BEGINNER_PITCH_DEG。
        # 速度学習版は通常モードだけ(強さ 1〜3 の速さを集めるため)
        self.beginner = False
        self.manual_only = False    # カメラなし(--no-camera):人が見えないので、自動狙い・自動発射は使わせない
        if beginner and speed_learn is not None:
            log.warning("速度学習版は通常モードで動きます(初心者モードにはしません)。")
        elif beginner:
            self.beginner = True
            self.arc = ballistics.ARC_LOW
        # 学習の計算に使う表を先に作っておく(学習のたびに作ると、その間モーターの制御が止まって発射機が頭を振る)
        made = ballistics.prepare_fit_tables([config.CATCH_HEIGHT_CM, config.MANUAL_LABEL_HEIGHT_CM])
        if made:
            log.info("学習の計算に使う表を作りました(%d 個)。", made)
        self.model.learn(self.shot_log.all())
        log.info("学習した値: %s", self.model.describe())
        if speed_learn is not None:
            self._update_speed_learn()

    # ---- モードの切り替え ----------------------------------------------------------

    def _refuse_auto(self) -> bool:
        if self.manual_only:
            log.warning("カメラなし(--no-camera)なので、自動狙い・自動発射は使えません(A/D で左右、1 で発射)。")
        return self.manual_only

    def toggle_aim(self) -> None:
        if self._refuse_auto():
            return
        self.aim_enabled = not self.aim_enabled
        if self.aim_enabled:
            self.speed_pending = True   # 強さも自動で決める(ローラーが止まっていれば、人を見つけたら回し始める)
            self._speed_for = None
        else:
            self.fire_enabled = False
            self.speed_pending = False
        log.info("自動狙い: %s", "オン" if self.aim_enabled else "オフ")
        self._notify("自動狙い", None, "オン" if self.aim_enabled else "オフ")

    def toggle_fire(self) -> None:
        if self._refuse_auto():
            return
        if not self.fire_enabled and not self.aim_enabled:
            log.warning("自動発射は、自動狙い(M キー)をオンにしてから使えます。")
            return
        self.fire_enabled = not self.fire_enabled
        log.info("自動発射: %s", "オン" if self.fire_enabled else "オフ")
        self._notify("自動発射", None, "オン" if self.fire_enabled else "オフ")

    @property
    def mode(self) -> str:
        return MODE_BEGINNER if self.beginner else MODE_NORMAL

    def toggle_beginner(self) -> bool:
        """初心者モード ⇔ 通常モード(G キー)。切り替えたら True。速度学習版では切り替えない。"""
        if self.speed_learn is not None:
            log.warning("速度学習版は通常モードだけです(初心者モードには切り替えられません)。")
            return False
        self.set_beginner(not self.beginner)
        return True

    def set_beginner(self, on: bool) -> None:
        """モードを切り替える。切り替えただけでは、止まっているローラーを回さず、発射もしない。

        ローラーが回っている(強さ 1〜3 で、停止の後でない)ときだけ、新しいモードの出力にする。出力を上げるときは
        少しずつ上げ、上げ終わって ROLLER_SPINUP_SEC たつまで発射しない(feeder.py の回転待ち)。
          初心者モードへ:BEGINNER_ROLLER_PERCENT
          通常モードへ :ドライブの強さ DRIVE_SPEED(弾道はドライブのまま。自動狙いがオンなら、次の狙いから今までどおり選ぶ)
        """
        if on and self.speed_learn is not None:
            log.warning("速度学習版は通常モードだけです(初心者モードには切り替えられません)。")
            return
        if on == self.beginner:
            return
        self.beginner = on
        if on:
            self.arc = ballistics.ARC_LOW
        self._speed_for = None
        status = self.launcher.status()
        rotating = status.feeder.speed in (1, 2, 3) and not getattr(status, "locked", False)
        label = MODE_LABELS[self.mode]
        if not rotating:
            log.info("%sにしました(ローラーは止まったままです)。", label)
        elif on:
            self.beginner_roller(f"{label}に切り替えたため")
        else:
            self.launcher.set_speed(config.DRIVE_SPEED)
            log.info("%sにしました。ローラーをドライブの強さ %d(%s)にします(回転が落ち着くまで発射しません)。",
                     label, config.DRIVE_SPEED, config.SPEED_LABELS[config.DRIVE_SPEED])
        self._notify("モード", None, label)

    def beginner_roller(self, why: str) -> None:
        """ローラーを初心者モードの出力で回す(止まっていれば 20% から少しずつ上げる)。"""
        self.launcher.set_speed(config.BEGINNER_FEEDER_SPEED, percent=config.BEGINNER_ROLLER_PERCENT)
        log.info("ローラーを初心者モードの出力 %d%% にします(%s)。", config.BEGINNER_ROLLER_PERCENT, why)

    def beginner_pitch(self) -> None:
        """上下だけを初心者モードのドライブの角度にする(左右の目標はそのまま)。カメラなしで手動で撃つとき用。"""
        self.launcher.aim(self.launcher.status().motors.target_yaw, config.BEGINNER_PITCH_DEG)
        log.info("上下の向きを初心者モードのドライブ(%+.1f°)にします。左右は A/D で合わせてください。",
                 config.BEGINNER_PITCH_DEG)

    def toggle_arc(self) -> None:
        """弾道を 低い(ドライブ)⇔ 高い(ロブ)で切り替える。自動狙いがオンなら、すぐに狙い直す。"""
        if self.speed_learn is not None:
            log.warning("速度学習版では、弾道はドライブのままです。")
            return
        if self.beginner:
            log.warning("初心者モードでは、弾道はドライブだけです(高い弾道は G キーで通常モードにしてから H キー)。")
            return
        self.arc = ballistics.ARC_HIGH if self.arc == ballistics.ARC_LOW else ballistics.ARC_LOW
        log.info("弾道: %s", ballistics.ARC_LABELS[self.arc])
        self._speed_for = None   # 弾道で届く範囲が変わるので、強さも選び直す

    def set_arc(self, arc: str) -> bool:
        """弾道を決めた値にする(練習メニューのセット)。速度学習版ではドライブのまま。変えたら True。"""
        if arc not in (ballistics.ARC_LOW, ballistics.ARC_HIGH) or arc == self.arc:
            return False
        if self.speed_learn is not None:
            log.warning("速度学習版では、弾道はドライブのままです。")
            return False
        if self.beginner:
            log.warning("初心者モードでは、弾道はドライブだけです(メニューの高い弾道もドライブで撃ちます)。")
            return False
        self.arc = arc
        log.info("弾道: %s(練習メニュー)", ballistics.ARC_LABELS[self.arc])
        self._speed_for = None
        return True

    def fire_interval_sec(self) -> float:
        """自動発射の間隔。練習メニューの間隔が長ければそちら(AUTO_FIRE_INTERVAL_SEC より短くはならない)。
        初心者モードは BEGINNER_FIRE_INTERVAL_SEC(間隔をそろえるため長め)。"""
        base = config.BEGINNER_FIRE_INTERVAL_SEC if self.beginner else 0.0
        return max(config.AUTO_FIRE_INTERVAL_SEC, base, self.menu_interval_sec or 0.0)

    def enable_auto(self, why: str, pick_speed: bool = False) -> None:
        """自動狙いと自動発射をオンにする(M と F を押したのと同じ)。音声の「スタート」から使う。

        pick_speed=True なら、人を見つけたときに、立ち位置に届く強さを自動で決めて設定する。
        """
        if self._refuse_auto():
            return
        if not (self.aim_enabled and self.fire_enabled):
            self.aim_enabled = self.fire_enabled = True
            log.info("自動狙い・自動発射をオンにしました(%s)。", why)
        self._speed_for = None   # 人がいれば、すぐに立ち位置から強さを選び直す
        if pick_speed:
            self.speed_pending = True
            log.info("強さは、人を見つけたら立ち位置から自動で決めます。")

    def disable(self, why: str) -> None:
        self.speed_pending = False
        if self.aim_enabled or self.fire_enabled:
            self.aim_enabled = self.fire_enabled = False
            log.info("自動狙い・自動発射をオフにしました(%s)。", why)
            self._notify("自動オフ", None, why)

    def _notify(self, kind: str, shot_id, text: str, t: float = None) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, shot_id, text, self._clock() if t is None else t)
        except Exception as e:      # 記録の不具合で、発射機の操作を止めない
            log.error("出来事を記録できませんでした(%s: %s)。記録をやめます。", type(e).__name__, e)
            self.on_event = None

    def _auto_speed(self, status) -> None:
        """自動狙いの間、狙う立ち位置が変わるたびに、学習した速さから強さを選んで設定する。

        ローラーが止まっている(強さ 0、停止の後)ときは、オンにした直後(speed_pending)だけ回し始める。
        手で 2/3/4 キーで強さを変えても、次に狙い直すときに選び直す。
        """
        if not self.aim_enabled or self._aim_point is None or not status.motors.running:
            return
        if self.speed_learn is not None:
            self._speed_learn_speed(status)
            return
        if self.beginner:
            # 初心者モード:出力は BEGINNER_ROLLER_PERCENT だけ。止まっていれば、オンにした直後だけ回し始める
            if self.speed_pending:
                self.speed_pending = False
                self._speed_for = self._aim_since
                if status.feeder.speed not in (1, 2, 3) or getattr(status, "locked", False):
                    self.beginner_roller("自動狙いを始めたため")
            return
        if self._speed_for == self._aim_since:
            return
        current = status.feeder.speed if status.feeder.speed in (1, 2, 3) else None
        if not self.speed_pending and (current is None or getattr(status, "locked", False)):
            return
        self._speed_for = self._aim_since
        self.speed_pending = False
        speed, why = self.model.choose_speed(*self._aim_point, self.arc, current=current)
        if speed is None or speed == current:
            log.info("強さは %s のまま:%s。", current, why)
            return
        self.launcher.set_speed(speed)
        log.info("強さを自動で %d(%s)にしました:%s。", speed, config.SPEED_LABELS[speed], why)

    def _update_speed_learn(self) -> Optional[SpeedLearnStatus]:
        self._speed_learn_status = self.speed_learn.status(
            self.shot_log.session_shots(), [p.shot.shot_id for p in self._pending], self.model.state)
        return self._speed_learn_status

    def _speed_learn_speed(self, status) -> None:
        """速度学習版:今集めている強さにする。全部集まったら自動発射を止める。"""
        st = self._speed_learn_status
        if st.finished:
            if self.fire_enabled:
                self.fire_enabled = False
                log.info("速度学習:全部の強さで %d 発ずつ集まったので、自動発射をオフにしました。学習した値: %s",
                         self.speed_learn.shots_per_speed, self.model.describe())
            return
        current = status.feeder.speed if status.feeder.speed in (1, 2, 3) else None
        if current is None and not self.speed_pending:
            return   # ローラーを止めた後は勝手に回さない(M か「スタート」で回し始める)
        self.speed_pending = False
        if current != st.current:
            self.launcher.set_speed(st.current)
            row = next(r for r in st.rows if r.speed == st.current)
            where = "" if row.catch_distance_cm is None else f"。今の学習の値では、発射口から約 {row.catch_distance_cm / 100:.1f}m で取れる高さ"
            log.info("速度学習:強さ %d(%s)にしました(%d/%d 発)%s。", st.current, config.SPEED_LABELS[st.current],
                     row.done, row.target, where)

    # ---- 毎周期 ----------------------------------------------------------------

    def _update_person(self, person, now: float) -> None:
        if person is not None and person.timestamp != self._last_person_ts:
            self._last_person_ts = person.timestamp
            self._last_seen = now
            self._last_method = person.method
            self._history.append((now, person.X, person.Z))
            for p in self._pending:
                p.samples.append((now, person.X, person.Z))
        keep = max(config.PERSON_SMOOTHING_SEC, config.AUTO_FIRE_STABLE_SEC) + 0.5
        while self._history and now - self._history[0][0] > keep:
            self._history.popleft()
        lost = self._last_seen is None or now - self._last_seen > config.PERSON_LOST_SEC
        recent = [(x, z) for t, x, z in self._history if now - t <= config.PERSON_SMOOTHING_SEC]
        if lost or not recent:
            self._smoothed = None
        else:
            self._smoothed = (statistics.median(x for x, _ in recent), statistics.median(z for _, z in recent))

    def _update_aim_point(self, now: float) -> None:
        """狙う立ち位置を決める。ならした位置が、狙っている位置から一定以上離れたときだけ変える。

        カメラが低い(床から 20cm)ので、奥行き Z は止まっていても 0.6 秒の中央値で ±50cm ほど揺れる
        (2026-12-09 の記録)。届く距離の限界近くでは 50cm で pitch が約 20° 変わるので、揺れのたびに
        狙い直すと発射機が上下に振れ続けて定まらない。そこで、揺れの範囲では狙いを固定する。
        奥行きの揺れは遠いほど大きいので、Z の許す幅は距離に比例して広げる。
        """
        if self._smoothed is None:
            self._aim_point = self._aim_since = None
            return
        if self._aim_point is not None:
            x, z = self._smoothed
            hx, hz = self._aim_point
            z_tol = max(config.AIM_HOLD_Z_CM, config.AIM_HOLD_Z_FRACTION * abs(hz))
            if abs(x - hx) <= config.AIM_HOLD_X_CM and abs(z - hz) <= z_tol:
                return
        self._aim_point = self._smoothed
        self._aim_since = now

    def _person_stable(self, now: float) -> bool:
        """狙う立ち位置が AUTO_FIRE_STABLE_SEC の間 変わっていなければ「止まっている」。"""
        return self._aim_since is not None and now - self._aim_since >= config.AUTO_FIRE_STABLE_SEC

    @staticmethod
    def _settled(motors) -> bool:
        if motors.current_yaw is None or motors.current_pitch is None:
            return False
        return (abs(motors.current_yaw - motors.target_yaw) <= config.AIM_SETTLED_DEG
                and abs(motors.current_pitch - motors.target_pitch) <= config.AIM_SETTLED_DEG)

    def tick(self, person) -> AutoStatus:
        """person: カメラの最新の立ち位置(PersonObservation。古い・無いときは None)。"""
        now = self._clock()
        self._update_person(person, now)
        self._update_aim_point(now)
        self._judge_pending(now)
        if self.speed_learn is not None:
            self._update_speed_learn()
        status = self.launcher.status()
        before = (status.feeder.speed, getattr(status.feeder, "percent", None))
        self._keep_beginner_output(status)
        self._auto_speed(status)
        after = self.launcher.status()
        if (after.feeder.speed, getattr(after.feeder, "percent", None)) != before:
            status = after
        speed = status.feeder.speed
        self._solution = (self.model.solve(*self._aim_point, speed, self.arc, beginner=self.beginner)
                          if self._aim_point else None)

        sol = self._solution
        if self.aim_enabled and sol is not None and status.motors.running:
            pitch = sol.pitch_deg if sol.pitch_deg is not None else status.motors.target_pitch
            if (abs(sol.yaw_deg - status.motors.target_yaw) > config.AIM_DEADBAND_DEG
                    or abs(pitch - status.motors.target_pitch) > config.AIM_DEADBAND_DEG):
                self.launcher.aim(sol.yaw_deg, pitch)
                status = self.launcher.status()

        settled = self._settled(status.motors)
        reasons = self._auto_fire_reasons(now, status, sol, settled)
        if self.fire_enabled and not reasons:
            self.fire("auto")
        return self.status(now, settled, reasons)

    def _keep_beginner_output(self, status) -> None:
        """初心者モードの間、ローラーが回っていれば出力を BEGINNER_ROLLER_PERCENT に保つ(強さ 2 などに戻さない)。

        自動狙い・自動発射のオン/オフに関係なく、毎周期確かめる。止まっている・停止の後なら何もしない(勝手に回さない)。
        """
        if not self.beginner:
            return
        f = status.feeder
        if f.speed not in (1, 2, 3) or getattr(status, "locked", False):
            return
        if f.speed == config.BEGINNER_FEEDER_SPEED and getattr(f, "percent", None) == config.BEGINNER_ROLLER_PERCENT:
            return
        self.beginner_roller("初心者モードの間は、この出力に保つため")

    def _auto_fire_reasons(self, now, status, sol, settled) -> List[str]:
        reasons = []
        if not self.aim_enabled:
            reasons.append(REASON_AIM_OFF)
        if not status.motors.running:
            reasons.append(REASON_MOTORS_STOPPED)
        if self._aim_point is None:
            reasons.append(REASON_PERSON_LOST)
        elif not self._person_stable(now):
            reasons.append(REASON_PERSON_MOVING)
        # 距離では撃つ・撃たないを決めない(距離で決めるのは角度・強さだけ。届かない・近すぎる警告は画面に出すだけ)
        if sol is not None and sol.pitch_deg is None:
            reasons.append(REASON_NO_PITCH)
        if self.aim_enabled and not settled:
            reasons.append(REASON_NOT_SETTLED)
        if self._speed_learn_status is not None and self._speed_learn_status.finished:
            reasons.append(REASON_SPEED_LEARN_DONE)
        interval = self.fire_interval_sec()
        if self._last_fire is not None and now - self._last_fire < interval:
            reasons.append(f"前の発射から {interval:.0f} 秒たっていません")
        reasons.extend(status.fire_reasons)
        return reasons

    def status(self, now=None, settled=None, reasons=None) -> AutoStatus:
        now = self._clock() if now is None else now
        shots = self.shot_log.session_shots()
        return AutoStatus(
            aim_enabled=self.aim_enabled,
            fire_enabled=self.fire_enabled,
            arc=self.arc,
            person=self._aim_point,
            person_age_sec=None if self._last_seen is None else now - self._last_seen,
            solution=self._solution,
            settled=bool(settled),
            auto_fire_reasons=list(reasons or []),
            last_shot=shots[-1] if shots else None,
            model_text=self.model.describe(),
            video_name=self.video.name if self.video is not None and self.video.recording else None,
            recent_shots=shots[-4:],
            judging_ids=[p.shot.shot_id for p in self._pending],
            speed_pending=self.speed_pending,
            speed_learn=self._speed_learn_status,
            beginner=self.beginner,
        )

    # ---- 発射 ------------------------------------------------------------------

    def fire(self, trigger: str) -> Optional[Shot]:
        """発射して、成功したら記録する。trigger: "key"(1 キー)/ "auto"。"""
        status = self.launcher.status()
        frame = self.video.frame_count if self.video is not None and self.video.recording else None
        ok, _ = self.launcher.fire()
        if not ok:
            if trigger == "auto":  # 条件は確かめてあるはずだが、念のため連続で試さないようにする
                self._last_fire = self._clock()
            return None
        self._last_fire = self._clock()
        self._judge_pending(self._last_fire, force=True)   # 前の発射の判定は、ここまでの立ち位置で済ませる
        m = status.motors
        speed = status.feeder.speed
        percent = getattr(status.feeder, "percent", None)
        if percent is None:
            percent = config.ROLLER_POWER_PERCENT.get(speed)
        # 初心者モードの発射は、強さ 1〜3 の段階ではない出力なので、記録の強さは 0 にする
        # (古い版の学習でも強さ 1〜3 に混ざらないように)。実際の出力は power_percent、モードは mode に残す。
        # 速さが未測定なので、発射の速さと予想飛距離は記録しない
        known = not (self.beginner or custom_output(status.feeder))
        if not known:
            speed = 0
        yaw = m.current_yaw if m.current_yaw is not None else m.target_yaw
        pitch = m.current_pitch if m.current_pitch is not None else m.target_pitch
        shot = Shot(
            shot_id=self.shot_log.next_id(), session=self.session,
            time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            trigger=trigger, speed=speed, yaw_deg=yaw, pitch_deg=pitch, auto_aim=self.aim_enabled, arc=self.arc,
            launch_speed_ms=self.model.state.speeds_ms.get(speed) if known else None,
            yaw_bias_deg=self.model.state.yaw_bias_deg,
            predicted_distance_cm=self.model.predicted_distance(pitch, speed) if known else None,
            video=self.video.name if frame is not None else "", video_frame=frame,
            power_percent=percent, mode=self.mode,
        )
        sol = self._solution
        if self._aim_point is not None and sol is not None:
            shot.person_X_cm, shot.person_Z_cm = self._aim_point
            shot.person_method = self._last_method
            shot.person_distance_cm = sol.person_distance_cm
            shot.person_yaw_deg = sol.person_yaw_deg
        self.shot_log.add(shot)
        self._notify("発射", shot.shot_id,
                     f"{'自動' if trigger == 'auto' else '1キー'} {shot_power_text(shot)} yaw{yaw:+.1f} pitch{pitch:+.1f} "
                     f"弾道{self.arc}", self._last_fire)
        if config.AUTO_LABEL_ENABLED and self._aim_point is not None:
            self._pending.append(_PendingCatch(shot, self._last_fire, self._aim_point))
        where = (f"人まで {shot.person_distance_cm / 100:.2f}m" if shot.person_distance_cm is not None
                 else "人なし")
        pred = (f"予想 {shot.predicted_distance_cm / 100:.2f}m" if shot.predicted_distance_cm is not None
                else ("予想なし(この出力の速さは未測定)" if not known else "予想なし"))
        after = ("受け手が取りに行った位置で自動判定します(見送ったら Z/X/C キーか文章で入力)"
                 if shot.shot_id in [p.shot.shot_id for p in self._pending]
                 else "人がいないので自動判定はできません。結果は Z/X/C キーか文章で入力してください")
        log.info("発射 #%d(%s・%s)%s、yaw %+.1f°、pitch %+.1f°、%s、%s。%s。",
                 shot.shot_id, "自動" if trigger == "auto" else "1 キー", MODE_LABELS[self.mode], shot_power_text(shot),
                 yaw, pitch, where, pred, after)
        return shot

    # ---- 自動判定 ----------------------------------------------------------------

    def _judge_pending(self, now: float, force: bool = False) -> None:
        """時間がたった(force なら全部の)発射を判定して記録し、使える結果なら学習し直す。"""
        done, waiting = [], []
        for p in self._pending:
            (done if force or now - p.t_fire >= config.AUTO_LABEL_WINDOW_SEC else waiting).append(p)
        if not done:
            return
        self._pending = waiting
        relearn = []
        for p in done:
            result = estimate_catch(p.baseline, p.samples, p.t_fire)
            self.shot_log.apply_auto(p.shot, result)
            self._notify("自動判定", p.shot.shot_id,
                         self._auto_text(p.shot) if result.usable else f"判定できない: {result.note}")
            if not result.usable:
                log.info("#%d の自動判定はできませんでした: %s。Z/X/C キーか文章で入力してください。",
                         p.shot.shot_id, result.note)
            elif p.shot.label_source() != "auto":
                log.info("#%d の自動判定: %s(入力された結果を優先します)", p.shot.shot_id,
                         self._auto_text(p.shot))
            else:
                relearn.append(f"#{p.shot.shot_id}: {self._auto_text(p.shot)}")
        if relearn:
            self._relearn(" / ".join(relearn))

    def finish(self) -> None:
        """終了するとき:判定の途中の発射を、ここまでの立ち位置で判定する。"""
        self._judge_pending(self._clock(), force=True)

    @staticmethod
    def _auto_text(shot: Shot) -> str:
        return shot.result_text().replace("自動: ", "自動判定 ")

    # ---- キー入力(Z/X/C) ---------------------------------------------------------

    def quick_label(self, label: str) -> None:
        """直前の発射に、キーで結果を付ける。label: "short" / "ok" / "long"。"""
        shot = self.shot_log.get(None)
        if shot is None:
            log.warning("まだ発射していません。")
            return
        if shot.person_distance_cm is None:
            log.warning("#%d は人がいないときの発射なので、キー入力は使えません。"
                        "巻き尺で測って「飛距離4.5m」のように入力してください。", shot.shot_id)
            return
        self.shot_log.apply_quick(shot, label)
        self._notify("キー判定", shot.shot_id, QUICK_LABEL_TEXT[label])
        if shot.label_source() != "key":
            log.info("#%d: キー「%s」を記録しました(文章で入力した結果を優先します)。",
                     shot.shot_id, QUICK_LABEL_TEXT[label])
            return
        self._relearn(f"#{shot.shot_id}: キー「{QUICK_LABEL_TEXT[label]}」")

    # ---- ターミナルの入力 ---------------------------------------------------------

    def handle_line(self, line: str) -> None:
        cmd = parse_command(line)
        if cmd.kind == "empty":
            return
        if cmd.kind == "help":
            for text in HELP_TEXT.splitlines():
                log.info("%s", text)
            return
        if cmd.kind == "undo":
            shot_id = self.shot_log.undo()
            if shot_id is None:
                log.warning("取り消す入力がありません。")
                return
            self._notify("取り消し", shot_id, "直前の入力を取り消した")
            self._relearn(f"#{shot_id} の直前の入力を取り消しました")
            return
        shot = self.shot_log.get(cmd.shot_id)
        if shot is None:
            log.warning("%s。入力は使いませんでした: %s",
                        "まだ発射していません" if cmd.shot_id is None else f"#{cmd.shot_id} の発射はありません",
                        line.strip())
            return
        fb = cmd.feedback
        self.shot_log.apply_feedback(shot, fb)
        self._notify("文章", shot.shot_id, fb.text)
        if not fb.usable:
            log.info("#%d にメモとして保存しました(学習には使いません): %s", shot.shot_id, fb.text)
            return
        if fb.distance_error_cm is not None and shot.person_distance_cm is None:
            log.warning("#%d は人がいないときの発射なので、「〜足りない」は使えません。"
                        "巻き尺で測って「飛距離4.5m」のように入力してください。", shot.shot_id)
        self._relearn(f"#{shot.shot_id}: {fb.summary()}")

    def _relearn(self, what: str) -> None:
        self.model.learn(self.shot_log.all())
        log.info("%s → 学習し直しました: %s", what, self.model.describe())


def shot_power_text(shot: Shot) -> str:
    """記録の強さの表示:「強さ2」、初心者モードなどの出力なら「出力30%」。"""
    if shot.learn_speed() is None and shot.power_percent is not None:
        return f"出力{shot.power_percent}%"
    return f"強さ{shot.speed}"
