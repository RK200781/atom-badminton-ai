# -*- coding: utf-8 -*-
"""
CubeMars AK45-10 モーター(yaw=105、pitch=104)の CAN 操作。

**電流による制御**(ノートブック Untitled-2.ipynb のコンプライアンス版、commit 04b201e と同じ方式)。

- モーターには位置ではなく**電流**(Current Loop、CAN_PACKET_SET_CURRENT)を送る。
  電流は Python 側で「目標角との差 × ばね − 速さ × ダンパ」で計算し、上限(MAX_CURRENT)で抑える。
- 角度は、モーターが返す絶対角度から原点を引いて -180〜+180° に直して使う(ノートブックの raw_to_relative())。
  モーター内部の角度の基準(何周目か)がずれていても、影響を受けない。
  ※ 以前は位置の指令(Position-Speed Loop)を送っていたが、モーターが返す角度と位置の指令の基準が
    食い違うことがあり、起動時に pitch が端まで回って押し続けた(2026-12-04 実機)。そのためこの方式に変えた。
- 目標角(set_target / nudge)へは、TARGET_SLEW_RATE_DEG_S の速さでゆっくり近づける(ランプ)。
- 起動時(再開時も)は、両方のモーターから角度が届くまで何も送らない。届いたらその場の角度を目標にして
  制御を始めるので、起動しただけでは動かない。
- 可動範囲:目標角は範囲に丸め(警告を出し、丸めた値を目標に書き戻す)、範囲の外にいるときは、
  さらに外へ押す電流を 0 にする(ノートブックのソフトリミット)。
- 安全装置:現在角が目標から TRACKING_ERROR_LIMIT_DEG 以上離れたまま TRACKING_ERROR_SEC たったら、
  電流を 0 にして止める(電流の向きの設定ミスや引っかかりで、端を押し続けないように)。
  目標へ向けて電流を出しているのに目標から遠ざかっている(逆走)ときは、REVERSE_SEC で止める。
- 角度が届かないあいだは電流 0 を送る。FEEDBACK_LOST_SEC 届かなければ通信エラーとして止める。
- 止まるとき(終了・エラー)は電流 0 を送る。**力が抜けるので、pitch は重さで下がることがある**。
- CAN の送受信は1つのスレッド(CAN スレッド)だけが行う。通信エラーで止まったら error に理由が残り、
  restart() で接続を開き直して再開できる。
"""

import collections
import csv
import datetime
import logging
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import config

log = logging.getLogger("launcher.motors")


# ============================================================
# 軸の定義
# ============================================================

@dataclass(frozen=True)
class Axis:
    name: str
    motor_id: int
    origin_deg: float
    min_deg: float
    max_deg: float
    kp: float               # ばね [A/deg]
    kd: float               # ダンパ [A/(deg/s)]
    ki: float               # 積分 [A/(deg·s)]
    ki_max_a: float         # 積分で足す電流の上限 [A]
    max_current_a: float    # 電流の上限 [A]
    current_sign: float     # 電流の向き(+1 / -1)


YAW = Axis("yaw", config.YAW_ID, config.YAW_ORIGIN_DEG, config.YAW_MIN_DEG, config.YAW_MAX_DEG,
           config.YAW_KP, config.YAW_KD, config.YAW_KI, config.YAW_KI_MAX_A,
           config.YAW_MAX_CURRENT_A, config.YAW_CURRENT_SIGN)
PITCH = Axis("pitch", config.PITCH_ID, config.PITCH_ORIGIN_DEG, config.PITCH_MIN_DEG, config.PITCH_MAX_DEG,
             config.PITCH_KP, config.PITCH_KD, config.PITCH_KI, config.PITCH_KI_MAX_A,
             config.PITCH_MAX_CURRENT_A, config.PITCH_CURRENT_SIGN)

# フィードバックの速度(ERPM)→ 出力軸の deg/s。記録用(制御には使っていない)
_POLE_PAIRS, _GEAR_RATIO = 14, 10.0
AXES = (YAW, PITCH)
AXIS_BY_ID = {axis.motor_id: axis for axis in AXES}


def wrap_deg(angle_deg: float) -> float:
    """角度を -180〜+180° に直す。ノートブックの raw_to_relative() と同じ計算。"""
    return (angle_deg + 180.0) % 360.0 - 180.0


def clamp_angle(axis: Axis, angle_deg: float) -> Tuple[float, bool]:
    """原点からの角度を可動範囲に丸める。(丸めた値, 丸めたかどうか) を返す。"""
    clamped = max(axis.min_deg, min(axis.max_deg, float(angle_deg)))
    return clamped, clamped != float(angle_deg)


def move_toward(current: float, target: float, max_step: float) -> float:
    """current を target へ max_step だけ近づける(ノートブックと同じ)。"""
    if target > current:
        return min(current + max_step, target)
    if target < current:
        return max(current - max_step, target)
    return current


def hold_current(axis: Axis, current_deg: float, target_deg: float, velocity_deg_s: float,
                 integral_a: float = 0.0) -> float:
    """保持の電流 [A](向きの補正 current_sign をかける前)。ノートブックの HOLD 用電流とソフトリミットに、積分を足したもの。"""
    amps = axis.kp * (target_deg - current_deg) - axis.kd * velocity_deg_s + integral_a
    amps = max(-axis.max_current_a, min(axis.max_current_a, amps))
    # 範囲の外にいるときは、さらに外へ押さない
    if current_deg <= axis.min_deg and amps < 0:
        amps = 0.0
    if current_deg >= axis.max_deg and amps > 0:
        amps = 0.0
    return amps


# ============================================================
# CAN フレームの組み立て・読み取り
# ============================================================

def encode_current(motor_id: int, current_a: float) -> Tuple[int, bytes]:
    """電流の指令フレーム (拡張ID, 4バイト) を作る。ノートブックの send_current() と同じ(A × 1000、int32)。"""
    current_cmd = int(round(float(current_a) * 1000.0))
    current_cmd = max(-60000, min(60000, current_cmd))
    arbitration_id = (config.CAN_PACKET_SET_CURRENT << 8) | motor_id
    return arbitration_id, struct.pack(">i", current_cmd)


def decode_feedback(arbitration_id: int, data: bytes) -> Optional[Tuple[int, float]]:
    """状態フィードバックのフレームなら (モーターID, 絶対角度[deg]) を、違えば None を返す。"""
    function_id = (arbitration_id >> 8) & 0xFF
    motor_id = arbitration_id & 0xFF
    if function_id != config.CAN_FEEDBACK_FUNCTION_ID or len(data) != 8:
        return None
    position_raw = int.from_bytes(data[0:2], byteorder="big", signed=True)
    return motor_id, position_raw * 0.1


# ============================================================
# CAN ポート(実機用。--mock のときは mock.FakeCanPort を使う)
# ============================================================

class PythonCanPort:
    """python-can の Bus を、送受信に必要な最小限の形で包む。"""

    def __init__(self, interface=config.CAN_INTERFACE, channel=config.CAN_CHANNEL,
                 bitrate=config.CAN_BITRATE):
        import can  # 実機のときだけ必要なので、ここで読み込む
        self._can = can
        try:
            self._bus = can.Bus(interface=interface, channel=channel, bitrate=bitrate)
        except Exception as e:
            if interface == "pcan":
                hint = ("PCAN-USB が挿さっているか、デバイスマネージャーの「CAN-Hardware」に出ているかを確認してください"
                        "(出ていなければ PEAK の Device Driver Setup を入れる)。2 台目以降なら --can-channel PCAN_USBBUS2 など。"
                        "PCAN-View など他のプログラムが使っていないかも確認してください。")
            else:
                hint = ("USB がつながっているか、デバイスマネージャーの「ポート(COM と LPT)」で番号を確認し、"
                        "違っていれば --can-channel COM番号@115200 で指定してください。"
                        "PCAN-USB(XCAN-USB など)なら --can-interface pcan を付けてください。"
                        "ノートブックなど他のプログラムがポートを使っていないかも確認してください。")
            raise ConnectionError(
                f"USB-CAN({interface} {channel})を開けませんでした({type(e).__name__}: {e})。" + hint) from e
        log.info("CAN を開きました: %s %s %d bps", interface, channel, bitrate)

    def send(self, arbitration_id: int, data: bytes) -> None:
        self._bus.send(self._can.Message(arbitration_id=arbitration_id, data=data, is_extended_id=True))

    def recv(self, timeout: float):
        msg = self._bus.recv(timeout=timeout)
        if msg is None:
            return None
        return msg.arbitration_id, bytes(msg.data)

    def shutdown(self) -> None:
        self._bus.shutdown()


# ============================================================
# モーターの操作
# ============================================================

class TrackingError(RuntimeError):
    """現在角が目標から離れたままになった(安全装置)。"""


@dataclass
class MotorState:
    running: bool                    # CAN スレッド(制御ループ)が動いているか
    error: Optional[str]             # 止まった理由(動いている間は None)
    target_yaw: float                # 原点からの目標角 [deg](ゆっくり近づける前の、最終の目標)
    target_pitch: float
    current_yaw: Optional[float]     # 原点からの現在角 [deg]。届いていない・古いときは None
    current_pitch: Optional[float]
    amps_yaw: float = 0.0            # 最後に送った電流 [A](向きの補正後)
    amps_pitch: float = 0.0


@dataclass
class _AxisControl:
    ramp: Optional[float] = None         # 実際に制御に使う目標角(目標へゆっくり近づける)
    velocity: float = 0.0                # 角速度(フィルター後)[deg/s]
    integral: float = 0.0                # 積分で足している電流 [A]
    off_since: Optional[float] = None    # 目標から大きく離れ始めた時刻
    reverse_since: Optional[float] = None  # 目標へ押しているのに遠ざかり始めた時刻
    amps: float = 0.0                    # 最後に送った電流


def window_velocity(history, window_sec: float) -> Optional[float]:
    """届いた角度の履歴 [(時刻, 角度), ...](古い順)から、直近 window_sec の幅での角速度 [deg/s]。

    幅が短すぎて(角度がまとめて届いた直後など)計算できないときは None。
    """
    if len(history) < 2:
        return None
    t1, a1 = history[-1]
    t0, a0 = history[0]
    for t, a in history:
        if t >= t1 - window_sec:
            t0, a0 = t, a
            break
    if t1 - t0 < window_sec * 0.5:
        # 幅が足りないときは、それより古い角度も使う
        older = [(t, a) for t, a in history if t < t0]
        if older:
            t0, a0 = older[-1]
    if t1 - t0 < 1e-3:
        return None
    return (a1 - a0) / (t1 - t0)


TRACE_DIR = Path(__file__).resolve().parent / "logs"


class MotorController:
    def __init__(self, port_factory: Callable[[], object], clock=time.monotonic, trace: bool = False):
        """trace=True なら、制御の記録(角度・目標・速さ・電流)を logs/motor_trace_<日時>.csv に残す。"""
        self._port_factory = port_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._target = {YAW.name: 0.0, PITCH.name: 0.0}  # 最終の目標角。制御を始めるときに現在角で置き換える
        self._raw = {YAW.name: None, PITCH.name: None}   # (モーターの絶対角度, 受け取った時刻)
        self._history = {axis.name: collections.deque(maxlen=64) for axis in AXES}  # (時刻, 原点からの角度)
        self._motor_speed = {axis.name: 0.0 for axis in AXES}  # モーターが返す速度 [deg/s](記録用)
        self._trace_enabled = trace
        self._trace_file = None
        self._trace_writer = None
        self.trace_path: Optional[Path] = None
        self._ctrl = {axis.name: _AxisControl() for axis in AXES}
        self._lost_since: Optional[float] = None
        self._last_step: Optional[float] = None
        self._port = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._error: Optional[str] = None

    # ---- 状態 -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> Optional[str]:
        return self._error

    def current_angle(self, axis: Axis) -> Optional[float]:
        """原点からの現在角 [deg](-180〜+180°)。届いていない・古いときは None。"""
        with self._lock:
            value = self._raw[axis.name]
        if value is None or self._clock() - value[1] > config.ANGLE_STALE_SEC:
            return None
        return wrap_deg(value[0] - axis.origin_deg)

    def state(self) -> MotorState:
        with self._lock:
            target = dict(self._target)
            amps = {name: c.amps for name, c in self._ctrl.items()}
        return MotorState(
            running=self.running,
            error=self._error,
            target_yaw=target[YAW.name],
            target_pitch=target[PITCH.name],
            current_yaw=self.current_angle(YAW),
            current_pitch=self.current_angle(PITCH),
            amps_yaw=amps[YAW.name],
            amps_pitch=amps[PITCH.name],
        )

    # ---- 目標角の指定(CAN には CAN スレッドが送る) ----------------------------

    def set_target(self, yaw_deg: float, pitch_deg: float) -> None:
        with self._lock:
            self._target[YAW.name] = float(yaw_deg)
            self._target[PITCH.name] = float(pitch_deg)

    def nudge(self, d_yaw_deg: float, d_pitch_deg: float) -> None:
        with self._lock:
            self._target[YAW.name] += d_yaw_deg
            self._target[PITCH.name] += d_pitch_deg

    def hold_here(self) -> bool:
        """目標角を現在角に置き換えて、その場で保持する(ゆっくり近づける途中の目標も現在角にする)。

        現在角が分からない軸は目標角を変えない。両方とも置き換えられたら True。
        """
        replaced = 0
        for axis in AXES:
            current = self.current_angle(axis)
            if current is None:
                log.warning("%s の現在角が分からないため、目標角はそのままにします。", axis.name)
                continue
            with self._lock:
                self._target[axis.name] = current
                self._ctrl[axis.name].ramp = current
            replaced += 1
        return replaced == len(AXES)

    # ---- 開始・再開・終了 ---------------------------------------------------

    def start(self) -> None:
        """CAN を開いて制御ループを始める。動いていれば何もしない。"""
        if self.running:
            log.info("制御ループはすでに動いています。")
            return
        if self._port is None:
            self._port = self._port_factory()
        self._error = None
        self._stop_event.clear()
        with self._lock:  # 前回の角度は使わず、新しく届いた角度から始める
            for axis in AXES:
                self._raw[axis.name] = None
                self._history[axis.name].clear()
                self._ctrl[axis.name] = _AxisControl()
        self._lost_since = None
        self._last_step = None
        self._thread = threading.Thread(target=self._run, name="can-loop", daemon=True)
        self._thread.start()
        log.info("モーターの角度が届くのを待っています(届いたらその場で保持を始めます)。")

    def restart(self) -> None:
        """通信エラーなどで止まった後に、接続を開き直して再開する。"""
        if self.running:
            log.info("制御ループは動いているので、再開の必要はありません。")
            return
        self._close_port()
        self.start()

    def shutdown(self) -> None:
        """制御ループを止め(電流 0 を送る)、CAN を閉じる。何度呼んでもよい。"""
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                log.error("CAN スレッドが2秒以内に止まりませんでした。")
        self._close_port()

    def _close_port(self) -> None:
        port, self._port = self._port, None
        if port is None:
            return
        try:
            port.shutdown()
            log.info("CAN を閉じました。")
        except Exception as e:  # 閉じるときのエラーでは止めない
            log.warning("CAN を閉じるときにエラー: %s", e)

    # ---- CAN スレッド ------------------------------------------------------

    def _open_trace(self) -> None:
        if not self._trace_enabled or self._trace_file is not None:
            return
        try:
            TRACE_DIR.mkdir(exist_ok=True)
            self.trace_path = TRACE_DIR / f"motor_trace_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
            self._trace_file = open(self.trace_path, "w", newline="", encoding="utf-8")
            self._trace_writer = csv.writer(self._trace_file)
            header = ["time_s"]
            for axis in AXES:
                header += [f"{axis.name}_{k}" for k in ("motor_deg", "angle", "ramp", "target", "velocity",
                                                         "motor_speed", "integral", "amps")]
            self._trace_writer.writerow(header)
            log.info("制御の記録を残します: %s", self.trace_path)
        except OSError as e:
            log.warning("制御の記録のファイルを作れませんでした: %s", e)
            self._trace_file = self._trace_writer = None

    def _close_trace(self) -> None:
        f, self._trace_file, self._trace_writer = self._trace_file, None, None
        if f is not None:
            f.close()

    def _run(self) -> None:
        self._open_trace()
        try:
            self._run_loop()
        finally:
            self._close_trace()

    def _run_loop(self) -> None:
        try:
            if not self._wait_for_first_feedback():
                return  # 待っている間に終了を指示された
            self._hold_from_current()
            log.info("制御ループを開始しました(電流による制御、%.0fms 周期)。", config.CONTROL_INTERVAL_SEC * 1000)
            next_tick = time.monotonic()
            while not self._stop_event.is_set():
                self._control_step()
                next_tick += config.CONTROL_INTERVAL_SEC
                self._receive_until(next_tick)
                if time.monotonic() - next_tick > config.CONTROL_INTERVAL_SEC * 4:
                    next_tick = time.monotonic()  # 大きく遅れたら周期を取り直す
        except Exception as e:
            self._error = str(e) if isinstance(e, TrackingError) else f"{type(e).__name__}: {e}"
            log.error("モーターの制御を止めました: %s(R キーで再開)", self._error)
            self._send_zero()
            self._close_port()
        else:
            self._send_zero()
            log.info("制御ループを止めました(電流 0 を送りました)。")

    def _wait_for_first_feedback(self) -> bool:
        """両方のモーターの角度が届くまで、受信だけを行う。届けば True、終了を指示されたら False。"""
        deadline = time.monotonic() + config.STARTUP_FEEDBACK_TIMEOUT_SEC
        while not self._stop_event.is_set():
            missing = [axis.name for axis in AXES if self.current_angle(axis) is None]
            if not missing:
                return True
            if time.monotonic() >= deadline:
                raise ConnectionError(
                    f"{config.STARTUP_FEEDBACK_TIMEOUT_SEC:.0f} 秒待っても {', '.join(missing)} の角度が届きません。"
                    "モーターの電源・CAN の配線・COM 番号を確認してください")
            self._receive_until(min(deadline, time.monotonic() + 0.05))
        return False

    def _hold_from_current(self) -> None:
        """目標角を現在角にする(起動しただけでは動かない)。"""
        self._last_step = self._clock()
        for axis in AXES:
            with self._lock:
                motor_angle = self._raw[axis.name][0]
            current = wrap_deg(motor_angle - axis.origin_deg)
            with self._lock:
                self._target[axis.name] = current
                self._ctrl[axis.name] = _AxisControl(ramp=current)
            log.info("%s はその場(原点から %+.1f°、モーターの角度 %.1f°)で保持を始めます。",
                     axis.name, current, motor_angle)
            if not axis.min_deg <= current <= axis.max_deg:
                log.warning("%s の現在角 %+.1f° は可動範囲(%+.1f〜%+.1f°)の外です。範囲の端までゆっくり戻します。",
                            axis.name, current, axis.min_deg, axis.max_deg)

    def _control_step(self) -> None:
        """1周期分:現在角から電流を計算して、両方のモーターへ送る。"""
        now = self._clock()
        dt = 0.0 if self._last_step is None else min(now - self._last_step, 0.1)
        self._last_step = now
        angles = {axis.name: self.current_angle(axis) for axis in AXES}
        missing = [name for name, a in angles.items() if a is None]
        if missing:
            # 角度が分からないまま力を出さない(ノートブックと同じく両方とも 0)
            self._send_zero()
            if self._lost_since is None:
                self._lost_since = now
                log.warning("%s の角度が届かないので、電流を 0 にしています。", ", ".join(missing))
            elif now - self._lost_since > config.FEEDBACK_LOST_SEC:
                raise ConnectionError(f"{config.FEEDBACK_LOST_SEC:.0f} 秒間 {', '.join(missing)} の角度が届きません")
            return
        if self._lost_since is not None:
            log.info("角度が届くようになったので、制御を再開します。")
            self._lost_since = None

        for axis in AXES:
            current = angles[axis.name]
            with self._lock:
                raw_target = self._target[axis.name]
            target, was_clamped = clamp_angle(axis, raw_target)
            if was_clamped:
                log.warning("%s の目標角 %+.1f° は可動範囲外(%+.1f〜%+.1f°)のため %+.1f° に丸めました。",
                            axis.name, raw_target, axis.min_deg, axis.max_deg, target)
                with self._lock:
                    if self._target[axis.name] == raw_target:  # 読んだ後に変わっていなければ書き戻す
                        self._target[axis.name] = target
            c = self._ctrl[axis.name]
            if c.ramp is None:
                c.ramp = current
            c.ramp = move_toward(c.ramp, target, config.TARGET_SLEW_RATE_DEG_S * dt)

            with self._lock:
                history = list(self._history[axis.name])
            raw_velocity = window_velocity(history, config.VELOCITY_WINDOW_SEC)
            if raw_velocity is not None:
                a = config.VELOCITY_FILTER_ALPHA
                c.velocity = a * raw_velocity + (1.0 - a) * c.velocity

            # 安全装置:目標から大きく離れたままなら止める
            if abs(c.ramp - current) > config.TRACKING_ERROR_LIMIT_DEG:
                if c.off_since is None:
                    c.off_since = now
                elif now - c.off_since > config.TRACKING_ERROR_SEC:
                    raise TrackingError(
                        f"{axis.name} が目標({c.ramp:+.1f}°)から {config.TRACKING_ERROR_LIMIT_DEG:.0f}° 以上離れたまま"
                        f"(現在 {current:+.1f}°)だったので、力を抜きました。"
                        f"電流の向き({axis.name.upper()}_CURRENT_SIGN)、引っかかり、重さに対して電流が足りているかを確認")
            else:
                c.off_since = None

            # 積分:目標の近くで止まっているのにずれたまま(重さなど)のとき、少しずつ電流を足す
            if axis.ki > 0:
                if abs(c.ramp - current) < config.KI_ZONE_DEG:
                    c.integral += axis.ki * (c.ramp - current) * dt
                c.integral = max(-axis.ki_max_a, min(axis.ki_max_a, c.integral))
            amps = hold_current(axis, current, c.ramp, c.velocity, c.integral)
            # 安全装置(逆走):目標へ向けて押しているのに、目標から遠ざかっている
            error = c.ramp - current
            moving_away = c.velocity * (1.0 if error > 0 else -1.0) < -config.REVERSE_MIN_SPEED_DEG_S
            pushing_toward = amps * error > 0
            if abs(error) > config.REVERSE_MIN_ERROR_DEG and moving_away and pushing_toward:
                if c.reverse_since is None:
                    c.reverse_since = now
                elif now - c.reverse_since > config.REVERSE_SEC:
                    raise TrackingError(
                        f"{axis.name} が目標({c.ramp:+.1f}°)へ向けて電流を出しているのに、逆向きに動きました"
                        f"(現在 {current:+.1f}°、{c.velocity:+.0f}°/s)。力を抜きました。"
                        f"電流の向き({axis.name.upper()}_CURRENT_SIGN)が逆か、重さに対して電流が足りないかを確認")
            else:
                c.reverse_since = None
            amps *= axis.current_sign
            self._port.send(*encode_current(axis.motor_id, amps))
            with self._lock:
                c.amps = amps

        if self._trace_writer is not None:
            row = [f"{now:.4f}"]
            for axis in AXES:
                c = self._ctrl[axis.name]
                with self._lock:
                    raw = self._raw[axis.name]
                    target = self._target[axis.name]
                    speed = self._motor_speed[axis.name]
                row += [f"{raw[0]:.1f}", f"{angles[axis.name]:.2f}", f"{c.ramp:.2f}", f"{target:.2f}",
                        f"{c.velocity:.1f}", f"{speed:.1f}", f"{c.integral:.3f}", f"{c.amps:.3f}"]
            self._trace_writer.writerow(row)

    def _send_zero(self) -> None:
        """両方のモーターに電流 0 を送る(力を抜く)。送れなくても止めない。"""
        port = self._port
        if port is None:
            return
        for axis in AXES:
            try:
                port.send(*encode_current(axis.motor_id, 0.0))
            except Exception as e:
                log.warning("%s に電流 0 を送れませんでした: %s", axis.name, e)
                return
            with self._lock:
                self._ctrl[axis.name].amps = 0.0

    def _receive_until(self, deadline: float) -> None:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            frame = self._port.recv(timeout=remaining)
            if frame is not None:
                self._handle_frame(*frame)

    def _handle_frame(self, arbitration_id: int, data: bytes) -> None:
        decoded = decode_feedback(arbitration_id, data)
        if decoded is None:
            return
        motor_id, motor_angle_deg = decoded
        axis = AXIS_BY_ID.get(motor_id)
        if axis is None:
            return
        now = self._clock()
        speed_erpm = int.from_bytes(data[2:4], byteorder="big", signed=True) * 10.0
        with self._lock:
            self._motor_speed[axis.name] = speed_erpm / _POLE_PAIRS / _GEAR_RATIO * 6.0
            self._raw[axis.name] = (motor_angle_deg, now)
            self._history[axis.name].append((now, wrap_deg(motor_angle_deg - axis.origin_deg)))
