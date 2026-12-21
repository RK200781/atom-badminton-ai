# -*- coding: utf-8 -*-
"""音声のコマンド(voice/ の VoicePipeline の結果)で、発射機を操作する(auto_main.py --voice で使う)。

    「ストップ」:スペースキーと同じ停止(ローラーの強さ 0・その場で保持・発射不可)と、自動狙い・自動発射をオフ。
                 いつでも受け付ける(安全側)。
    「スタート」:自動狙い・自動発射をオン(M と F を押したのと同じ)。強さは、止める前の強さに戻す。
                 まだ一度も強さを設定していなければ、人を見つけたときに立ち位置から自動で決める(届く一番弱い強さ)。
                 初心者モードなら、止める前の強さではなく、初心者モードの出力(BEGINNER_ROLLER_PERCENT)で始める。
                 モーターの制御が止まっていれば(角度が届かなくなったときなど)、R キーと同じく再開してから始める。
                 次のときは受け付けない(理由をログと画面に出す):
                   ・カメラが使えない(自動で狙えない)
                   ・話し終わってから判定までの遅れが大きすぎる(古い指示で動き出さないように)
    「初心者モード」「通常モード」:モードを切り替える(G キーと同じ)。止まっているローラーは回さず、発射も始めない。
                 通常モードは速くなるので、スタートと同じく、遅れが大きすぎる古い指示は受け付けない。

指示は Whisper の結果(VoiceResult)からも、Gemini Live の関数の呼び出し(voice/assistant.py の VoiceCommand)からも
同じ形で届く。どちらから来たかは source(「Whisper」/「Gemini」)。どの指示を通すか(Gemini Live につながっている間は
スタートを Gemini に任せる、など)は voice/assistant.py が決める。ここは届いた指示をそのまま処理する。

StickS3 のボタン(CMD,START / CMD,STOP)は発射機の操作に使わない(表示とログだけ。2026-12-04 に決めた方針)。
発射機の部品(launcher、auto_controller)には、ここからだけ触る。
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import config

log = logging.getLogger("launcher.voice")

START, STOP = "start", "stop"
BEGINNER, NORMAL = "beginner", "normal"
KIND_LABELS = {START: "スタート", STOP: "ストップ", BEGINNER: "初心者モード", NORMAL: "通常モード"}


@dataclass
class VoiceAction:
    """音声のコマンドを受けて、何をしたか(画面とログ用)。"""
    kind: str               # START / STOP / BEGINNER / NORMAL
    text: str               # 認識した文
    accepted: bool
    detail: str             # したこと、または受け付けなかった理由
    wall_time: float
    source: str = "Whisper" # 指示の出どころ(「Whisper」/「Gemini」)


class VoiceControl:
    def __init__(self, launcher, controller, clock=time.time):
        self.launcher = launcher
        self.controller = controller
        self._clock = clock
        self.last_speed: Optional[int] = None       # 最後に設定されていた強さ(1〜3)。スタートで戻す
        self.history: List[VoiceAction] = []        # 新しいものが後ろ

    def observe(self, status) -> None:
        """毎周期呼ぶ。強さを覚えておく(スペース・5 キー・音声のどれで止めても、止める前の強さに戻せるように)。"""
        speed = status.feeder.speed
        percent = getattr(status.feeder, "percent", None)
        if percent is not None and speed in (1, 2, 3) and percent != config.ROLLER_POWER_PERCENT[speed]:
            return      # 初心者モードの出力は強さ 1〜3 ではないので覚えない(通常モードのスタートで戻さない)
        if speed in (1, 2, 3) and not status.locked:
            self.last_speed = speed

    def handle(self, result, camera_ok: bool) -> Optional[VoiceAction]:
        """VoiceResult を 1 つ処理する。コマンドでなければ何もしない(None)。"""
        if result.dropped:
            return None
        kind = result.command.kind
        if kind == STOP:
            action = self._stop(result)
        elif kind == START:
            action = self._start(result, camera_ok)
        elif kind in (BEGINNER, NORMAL):
            action = self._mode(result, kind)
        else:
            return None
        action.source = getattr(result, "source", "Whisper")
        self.history.append(action)
        del self.history[:-5]
        return action

    def _stop(self, result) -> VoiceAction:
        status = self.launcher.status()
        self.observe(status)
        self.controller.disable("音声で「ストップ」と言ったため")
        self.launcher.stop()
        log.warning("音声「%s」→ ストップ:停止しました(遅れ %.2f 秒)。", result.text, result.latency_sec)
        return VoiceAction(STOP, result.text, True, "停止しました", self._clock())

    def _mode(self, result, kind: str) -> VoiceAction:
        beginner, label = kind == BEGINNER, KIND_LABELS[kind]
        reason = ""
        if beginner and self.controller.speed_learn is not None:
            reason = "速度学習版は通常モードだけです"
        elif not beginner:
            reason = self._too_old(result)
        if reason:
            log.warning("音声「%s」→ %sへの切り替えは受け付けませんでした:%s", result.text, label, reason)
            return VoiceAction(kind, result.text, False, reason, self._clock())
        if self.controller.beginner == beginner:
            detail = f"すでに{label}です"
        else:
            self.controller.set_beginner(beginner)
            status = self.launcher.status()
            if status.locked or status.feeder.speed not in (1, 2, 3):
                detail = f"{label}にしました(ローラーは止まったままです)"
            else:
                detail = f"{label}にしました(" + (f"出力 {config.BEGINNER_ROLLER_PERCENT}%)" if beginner else
                                                 f"強さ {config.DRIVE_SPEED}({config.SPEED_LABELS[config.DRIVE_SPEED]}))")
        log.info("音声「%s」→ %s(遅れ %.2f 秒)。", result.text, detail, result.latency_sec)
        return VoiceAction(kind, result.text, True, detail, self._clock())

    def _start(self, result, camera_ok: bool) -> VoiceAction:
        reason = self._start_refusal(result, camera_ok)
        if reason:
            log.warning("音声「%s」→ スタートは受け付けませんでした:%s", result.text, reason)
            return VoiceAction(START, result.text, False, reason, self._clock())
        status = self.launcher.status()
        restarted = ""
        if not status.motors.running:
            log.warning("音声「スタート」:モーターの制御が止まっているので、再開します(R キーと同じ)。")
            self.launcher.restart_motors()
            restarted = "モーターの制御を再開し、"
        speed = self.last_speed
        if getattr(self.controller, "beginner", False) is True:
            if status.locked or status.feeder.speed not in (1, 2, 3):
                self.controller.beginner_roller("音声で「スタート」と言ったため")
            self.controller.enable_auto("音声で「スタート」と言ったため")
            detail = f"初心者モード(出力 {config.BEGINNER_ROLLER_PERCENT}%)で自動狙い・自動発射をオンにしました"
        elif speed is None:
            self.controller.enable_auto("音声で「スタート」と言ったため", pick_speed=True)
            detail = "自動狙い・自動発射をオンにしました(強さは人を見つけたら自動で決めます)"
        else:
            if status.locked or status.feeder.speed != speed:
                self.launcher.set_speed(speed)
            self.controller.enable_auto("音声で「スタート」と言ったため")
            detail = f"強さ {speed}({config.SPEED_LABELS[speed]})で自動狙い・自動発射をオンにしました"
        detail = restarted + detail
        log.warning("音声「%s」→ スタート:%s(遅れ %.2f 秒)。", result.text, detail, result.latency_sec)
        return VoiceAction(START, result.text, True, detail, self._clock())

    @staticmethod
    def _too_old(result) -> str:
        if result.latency_sec > config.VOICE_START_MAX_LATENCY_SEC:
            return (f"話し終わってから {result.latency_sec:.1f} 秒たっていた"
                    f"(上限 {config.VOICE_START_MAX_LATENCY_SEC:.0f} 秒。古い指示で動き出さないように)")
        return ""

    def _start_refusal(self, result, camera_ok: bool) -> str:
        reason = self._too_old(result)
        if reason:
            return reason
        status = self.launcher.status()
        self.observe(status)
        if not camera_ok:
            return "カメラが使えないので、自動で狙えない"
        return ""
