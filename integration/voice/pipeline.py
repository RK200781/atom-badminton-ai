# -*- coding: utf-8 -*-
"""受信 → 発話の区切り → 文字起こし → コマンドの判定 をつないだもの。

    pipeline = VoicePipeline()
    pipeline.start()
    while ...:                         # メインループ
        for result in pipeline.results():   # 待たずに取り出す(auto_main.py の ConsoleInput.lines() と同じ)
            ...
    pipeline.stop()

スレッドは 2 本:受信(区切りも受信スレッドの中で行う)と Whisper。
"""

import datetime
import logging
import queue
import threading
import time
from dataclasses import dataclass

from . import settings
from .commands import NONE, CommandResult, classify
from .receiver import AudioReceiver, ReceiverStatus
from .segmenter import Segmenter, SegmenterConfig, Utterance
from .transcriber import Transcriber, TranscriberStatus, Transcription, WhisperEngine, hallucination_reason

log = logging.getLogger("voice.pipeline")


@dataclass
class VoiceResult:
    text: str                   # 文字起こしした文(捨てた文もそのまま入れる)
    command: CommandResult
    dropped_reason: str         # 捨てた理由(捨てていなければ "")。捨てた文はコマンドなし扱い
    utterance: Utterance
    decided_time: float         # 判定が出た時刻(monotonic)
    wall_time: datetime.datetime
    whisper_sec: float
    model_name: str
    device: str
    error: str = ""

    @property
    def latency_sec(self) -> float:
        """話し終わり(最後に音があった音を受け取った時刻)から、判定が出るまで。"""
        return self.decided_time - self.utterance.speech_end_time

    @property
    def silence_wait_sec(self) -> float:
        """話し終わりから、発話の終わりと判断するまで(無音を待った時間)。"""
        return self.utterance.finalized_time - self.utterance.speech_end_time

    @property
    def dropped(self) -> bool:
        return bool(self.dropped_reason)


def judge(text: str):
    """文 → (判定, 捨てた理由)。ストップと判定された文は、雑音から作られがちな文でも捨てない(安全側)。"""
    command = classify(text)
    reason = hallucination_reason(text)
    if reason and command.kind != "stop":
        return CommandResult(NONE, normalized=command.normalized, method=command.method), reason
    return command, ""


@dataclass
class VoiceStatus:
    receiver: ReceiverStatus
    whisper: TranscriberStatus
    segment_active: bool
    segments_discarded: int


class VoicePipeline:
    def __init__(self, port: int = settings.LISTEN_PORT, host: str = settings.LISTEN_HOST, engine=None,
                 segmenter_config: SegmenterConfig = None):
        self.engine = engine if engine is not None else WhisperEngine()
        self.segmenter = Segmenter(segmenter_config)
        self._seg_lock = threading.Lock()
        self._results: "queue.Queue[VoiceResult]" = queue.Queue()
        self.transcriber = Transcriber(self.engine, self._on_transcription)
        self.receiver = AudioReceiver(port=port, host=host, on_audio=self._on_audio,
                                      on_disconnect=self._on_disconnect)

    @property
    def port(self) -> int:
        return self.receiver.port

    def start(self) -> None:
        self.receiver.start()       # ポートが使えなければここで例外
        self.transcriber.start()

    def stop(self) -> None:
        self.receiver.stop()
        self.transcriber.stop()

    def results(self):
        """判定の結果を、待たずに取り出す。"""
        while True:
            try:
                yield self._results.get_nowait()
            except queue.Empty:
                return

    def status(self) -> VoiceStatus:
        with self._seg_lock:
            active, discarded = self.segmenter.active, self.segmenter.discarded
        return VoiceStatus(self.receiver.status(), self.transcriber.status(), active, discarded)

    # ---- 受信スレッドの中 ----

    def _on_audio(self, samples, recv_time, stick_ms) -> None:
        with self._seg_lock:
            utterances = self.segmenter.feed(samples, recv_time, stick_ms)
        for utt in utterances:
            log.info("発話を区切りました(%.1f 秒%s)。", utt.speech_sec, "、最長で区切り" if utt.forced else "")
            self.transcriber.submit(utt)

    def _on_disconnect(self) -> None:
        with self._seg_lock:
            if self.segmenter.active:
                log.info("話している途中で切れたので、その発話は捨てます。")
            self.segmenter.reset()

    # ---- Whisper スレッドの中 ----

    def _on_transcription(self, t: Transcription) -> None:
        command, reason = judge(t.text)
        if t.error:
            reason = "文字起こしのエラー"
        result = VoiceResult(text=t.text, command=command, dropped_reason=reason, utterance=t.utterance,
                             decided_time=time.monotonic(), wall_time=datetime.datetime.now(),
                             whisper_sec=t.whisper_sec, model_name=getattr(self.engine, "model_name", "?"),
                             device=getattr(self.engine, "device", None) or "-", error=t.error)
        if reason:
            log.info("捨てた文:「%s」(%s)", t.text, reason)
        else:
            log.info("認識:「%s」→ %s%s(遅れ %.2f 秒)", t.text, command.label,
                     f"[{command.matched}]" if command.matched else "", result.latency_sec)
        self._results.put(result)
