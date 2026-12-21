# -*- coding: utf-8 -*-
"""受信 → 発話の区切り → 文字起こし → コマンドの判定 をつないだもの。

    pipeline = VoicePipeline()               # 既定は UDP(今の StickS3 のファームウェア)。TCP は protocol="tcp"
    pipeline.start()
    while ...:                         # メインループ
        for result in pipeline.results():   # 待たずに取り出す(auto_main.py の ConsoleInput.lines() と同じ)
            ...
        for imu in pipeline.imu_samples():        # IMU(UDP のときだけ。将来のスイングの検出用)
            ...
        for cmd in pipeline.button_commands():    # StickS3 のボタン(cmd.source == "ボタン"。音声の判定とは別)
            ...
    pipeline.stop()

スレッドは 2 本:受信(区切りも受信スレッドの中で行う)と Whisper。
"""

import collections

import datetime
import logging
import queue
import threading
import time
from dataclasses import dataclass

from . import settings
from .commands import NONE, CommandResult, classify
from .receiver import AudioReceiver, ReceiverStatus
from .udp_receiver import PROTOCOL_UDP, UdpReceiver

PROTOCOL_TCP = "tcp"
PROTOCOLS = (PROTOCOL_UDP, PROTOCOL_TCP)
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
    receiver: ReceiverStatus        # UDP のときは UdpReceiverStatus
    whisper: TranscriberStatus
    segment_active: bool
    segments_discarded: int


class VoicePipeline:
    def __init__(self, port: int = settings.LISTEN_PORT, host: str = None, engine=None,
                 segmenter_config: SegmenterConfig = None, protocol: str = settings.PROTOCOL,
                 audio_port: int = settings.UDP_AUDIO_PORT, imu_port: int = settings.UDP_IMU_PORT,
                 device_id=settings.DEVICE_IDS, audio_listener=None):
        """port は TCP のとき、audio_port・imu_port・device_id は UDP のときに使う。
        device_id はカンマ区切りで複数受け付けられる(使うのは 1 本ずつ。voice/udp_receiver.py)。

        audio_listener(samples) を渡すと、受け取った音をすべてそのまま渡す(受信スレッドから。Gemini Live に送る)。
        """
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol は {PROTOCOLS} のどれか({protocol!r} でした)")
        self.protocol = protocol
        self.engine = engine if engine is not None else WhisperEngine()
        self.segmenter = Segmenter(segmenter_config)
        self._seg_lock = threading.Lock()
        self._lost_in_utterance = 0     # 区切り中の発話の間に、連番の抜けを無音で埋めた数
        self._noise_logged_t = None     # 周りの音を最後にログに出した時刻
        self._audio_listener = audio_listener
        self.sound_listener = None      # sound_listener(samples, 受け取った時刻, StickS3 の時刻 ms):打球音の判定に渡す
        self._last_voice_time = None    # 最後に声(区切りの音量以上)があった音を受け取った時刻(monotonic)
        self._results: "queue.Queue[VoiceResult]" = queue.Queue()
        self._imu_lock = threading.Lock()
        self._imu = collections.deque(maxlen=settings.IMU_QUEUE_MAX)
        self._buttons = collections.deque(maxlen=settings.BUTTON_QUEUE_MAX)
        self.transcriber = Transcriber(self.engine, self._on_transcription)
        if protocol == PROTOCOL_TCP:
            self.receiver = AudioReceiver(port=port, host=host or settings.LISTEN_HOST, on_audio=self._on_audio,
                                          on_disconnect=self._on_disconnect)
        else:
            self.receiver = UdpReceiver(audio_port=audio_port, imu_port=imu_port,
                                        host=host or settings.UDP_LISTEN_HOST, device_id=device_id,
                                        on_audio=self._on_audio, on_reset=self._on_reset, on_fill=self._on_fill,
                                        on_imu=self._on_imu, on_button=self._on_button)

    @property
    def port(self) -> int:
        """TCP の受信ポート(UDP のときは音声のポート)。"""
        return self.receiver.port

    @property
    def audio_port(self) -> int:
        return getattr(self.receiver, "audio_port", self.receiver.port)

    @property
    def imu_port(self) -> int:
        return getattr(self.receiver, "imu_port", None)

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

    def imu_samples(self):
        """届いた IMU(ImuSample)を、待たずに古い順に取り出す(UDP のときだけ届く)。"""
        with self._imu_lock:
            items = list(self._imu)
            self._imu.clear()
        yield from items

    def button_commands(self):
        """StickS3 のボタンのコマンド(ButtonCommand、source は「ボタン」)を、待たずに取り出す。"""
        with self._imu_lock:
            items = list(self._buttons)
            self._buttons.clear()
        yield from items

    def last_voice_time(self):
        """最後に声があった時刻(monotonic。まだ一度もなければ None)。Gemini の指示の遅れを測るのに使う。"""
        with self._seg_lock:
            return self._last_voice_time

    def status(self) -> VoiceStatus:
        with self._seg_lock:
            active, discarded = self.segmenter.active, self.segmenter.discarded
        return VoiceStatus(self.receiver.status(), self.transcriber.status(), active, discarded)

    # ---- 受信スレッドの中 ----

    def _on_audio(self, samples, recv_time, stick_ms) -> None:
        if self._audio_listener is not None:
            try:
                self._audio_listener(samples)
            except Exception as e:     # 送る側の不具合で、Whisper の受信を止めない
                log.warning("音声を渡す先でエラー: %s", e)
        if self.sound_listener is not None:
            try:
                self.sound_listener(samples, recv_time, stick_ms)
            except Exception as e:
                log.warning("打球音の判定に音を渡せませんでした(使うのをやめます): %s", e)
                self.sound_listener = None
        with self._seg_lock:
            utterances = self.segmenter.feed(samples, recv_time, stick_ms)
            loud = self.segmenter.last_loud_time
            for utt in utterances:
                loud = max(loud or 0.0, utt.speech_end_time)
            if loud is not None and (self._last_voice_time is None or loud > self._last_voice_time):
                self._last_voice_time = loud
            if self.protocol == PROTOCOL_UDP:
                for utt in utterances:
                    utt.extra["lost_packets"] = self._lost_in_utterance
                    self._lost_in_utterance = 0
                if not self.segmenter.active:
                    self._lost_in_utterance = 0
            noise = self._noise_line(recv_time)
        if noise:
            log.info(noise)
        for utt in utterances:
            log.info("発話を区切りました(%.1f 秒%s)。", utt.speech_sec, "、最長で区切り" if utt.forced else "")
            self.transcriber.submit(utt)

    def _noise_line(self, now: float) -> str:
        """SEG_NOISE_LOG_SEC ごとに、周りの音と区切りのしきい値の 1 行(それ以外は "")。_seg_lock の中で呼ぶ。"""
        seg = self.segmenter
        if seg.noise_floor_dbfs is None:
            return ""
        if self._noise_logged_t is not None and now - self._noise_logged_t < settings.SEG_NOISE_LOG_SEC:
            return ""
        self._noise_logged_t = now
        return (f"周りの音 {seg.noise_floor_dbfs:.1f} dBFS → 区切りのしきい値:始まり {seg.start_dbfs:.1f}・"
                f"続き {seg.continue_dbfs:.1f} dBFS")

    def _on_disconnect(self) -> None:
        with self._seg_lock:
            if self.segmenter.active:
                log.info("話している途中で切れたので、その発話は捨てます。")
            self.segmenter.reset()
            self._lost_in_utterance = 0

    def _on_reset(self, reason: str) -> None:
        """UDP:届かなくなった・大きく飛んだ・再起動のとき、区切り中の発話を捨てる。"""
        with self._seg_lock:
            if self.segmenter.active:
                log.info("話している途中で音声が途切れたので(%s)、その発話は捨てます。", reason)
            self.segmenter.reset()
            self._lost_in_utterance = 0

    def _on_fill(self, missing: int) -> None:
        with self._seg_lock:
            if self.segmenter.active:
                self._lost_in_utterance += missing

    def _on_imu(self, sample) -> None:
        with self._imu_lock:
            self._imu.append(sample)

    def _on_button(self, command) -> None:
        with self._imu_lock:
            self._buttons.append(command)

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
