# -*- coding: utf-8 -*-
"""faster-whisper による文字起こし(別スレッド)。

WhisperEngine が faster-whisper を包む。テストでは同じ形(load()・transcribe()・device・model_name)の
偽物を渡せる。Transcriber は、モデルの読み込み(数秒〜数十秒)も含めてスレッドの中で行う。

Windows で GPU を使うとき、faster-whisper(CTranslate2)は cuBLAS と cuDNN 9 の DLL を探す。
CUDA 版の torch が入っていれば torch\\lib に同じ DLL があるので、まずそこを探す場所に加える
(何もインストールしなくてよい)。pip の nvidia-cublas-cu12 / nvidia-cudnn-cu12 があれば、そちらも加える。
"""

import importlib.util
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import settings
from .wav_io import to_float32

log = logging.getLogger("voice.transcriber")
# モデルのダウンロードや、1 回ごとの処理のログは多すぎるので出さない
for _name in ("faster_whisper", "httpx", "httpx2", "huggingface_hub"):
    logging.getLogger(_name).setLevel(logging.WARNING)

STATE_LOADING = "準備中"
STATE_READY = "準備完了"
STATE_ERROR = "エラー"
STATE_STOPPED = "停止"


# ============================================================
# Windows で CUDA の DLL を見つけられるようにする
# ============================================================

_dll_dirs_added = False


def cuda_dll_dirs():
    dirs = []
    for name in ("torch", "nvidia"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for base in spec.submodule_search_locations:
            base = Path(base)
            if name == "torch":
                dirs.append(base / "lib")
            else:   # nvidia/cublas/bin、nvidia/cudnn/bin など
                dirs.extend(sorted(base.glob("*/bin")))
    return [d for d in dirs if d.is_dir()]


def add_cuda_dll_dirs() -> list:
    """Windows のときだけ、DLL を探す場所を加える。加えたフォルダを返す。"""
    global _dll_dirs_added
    if sys.platform != "win32" or _dll_dirs_added:
        return []
    _dll_dirs_added = True
    dirs = cuda_dll_dirs()
    for d in dirs:
        try:
            os.add_dll_directory(str(d))
        except OSError:
            pass
    if dirs:
        os.environ["PATH"] = os.pathsep.join([str(d) for d in dirs] + [os.environ.get("PATH", "")])
        log.info("CUDA の DLL を探す場所に加えました: %s", ", ".join(str(d) for d in dirs))
    return dirs


# ============================================================
# faster-whisper
# ============================================================

@dataclass
class EngineOutput:
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0


class WhisperEngine:
    def __init__(self, model_name: str = settings.WHISPER_MODEL, device: str = settings.WHISPER_DEVICE,
                 beam_size: int = settings.WHISPER_BEAM_SIZE, hint: str = settings.WHISPER_HINT,
                 language: str = settings.WHISPER_LANGUAGE, local_files_only: bool = False,
                 temperature_fallback: bool = settings.WHISPER_TEMPERATURE_FALLBACK):
        self.model_name = model_name
        self.requested_device = device
        self.device = None          # 実際に使っている装置("cuda" / "cpu")
        self.compute_type = None
        self.beam_size = beam_size
        self.hint = hint or None
        self.language = language
        self.temperature_fallback = temperature_fallback
        self.local_files_only = local_files_only   # True ならダウンロードしない(テスト用)
        self._model = None

    def load(self) -> None:
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel   # 入っていないときは ImportError

        candidates = [self.requested_device]
        if self.requested_device == "auto":
            candidates = ["cuda", "cpu"] if _cuda_available() else ["cpu"]
        last_error = None
        for device in candidates:
            compute_type = settings.WHISPER_COMPUTE_TYPE[device]
            try:
                log.info("Whisper のモデル %s を読み込みます(%s, %s)…", self.model_name, device, compute_type)
                model = WhisperModel(self.model_name, device=device, compute_type=compute_type,
                                     local_files_only=self.local_files_only)
                self._model, self.device, self.compute_type = model, device, compute_type
                self._warmup()
                return
            except Exception as e:
                last_error = e
                self._model = None
                if device == "cuda" and len(candidates) > 1:
                    log.warning("GPU(CUDA)で Whisper を動かせなかったので CPU を使います: %s", e)
        raise last_error

    def _warmup(self) -> None:
        """cuDNN などは最初の文字起こしで読み込まれ、時間もかかるので、ここで一度動かしておく。
        (VAD を使うと無音は取り除かれてモデルが動かないので、VAD なしでも動かす)"""
        segments, _ = self._model.transcribe(np.zeros(settings.SAMPLE_RATE, np.float32), language=self.language,
                                             beam_size=self.beam_size, vad_filter=False,
                                             condition_on_previous_text=False, without_timestamps=True)
        list(segments)
        self.transcribe(np.zeros(settings.SAMPLE_RATE, np.float32))   # VAD のモデルもここで読み込む

    def transcribe(self, audio: np.ndarray) -> EngineOutput:
        segments, _info = self._model.transcribe(
            audio, language=self.language, beam_size=self.beam_size, vad_filter=True,
            condition_on_previous_text=False, initial_prompt=self.hint, without_timestamps=True,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if self.temperature_fallback else 0.0)
        texts, no_speech, logprob = [], [], []
        for seg in segments:
            texts.append(seg.text)
            no_speech.append(seg.no_speech_prob)
            logprob.append(seg.avg_logprob)
        return EngineOutput(text="".join(texts).strip(),
                            no_speech_prob=max(no_speech) if no_speech else 0.0,
                            avg_logprob=min(logprob) if logprob else 0.0)


def _cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def hallucination_reason(text: str):
    """捨てる文なら理由を返す。"""
    if not text.strip():
        return "空の文"
    for phrase in settings.HALLUCINATION_PHRASES:
        if phrase in text:
            return f"雑音から作られがちな文(「{phrase}」)"
    return None


# ============================================================
# スレッド
# ============================================================

@dataclass
class Transcription:
    utterance: object       # segmenter.Utterance
    text: str
    started_time: float     # monotonic
    finished_time: float    # monotonic
    output: EngineOutput = None
    error: str = ""

    @property
    def whisper_sec(self) -> float:
        return self.finished_time - self.started_time


@dataclass
class TranscriberStatus:
    state: str
    model_name: str
    device: str
    error: str
    queued: int
    dropped: int
    done: int
    working: bool = False   # 今、文字起こしをしている


class Transcriber:
    """submit() で発話を受け取り、文字起こしの結果を on_result(Transcription) で返す。"""

    def __init__(self, engine, on_result, queue_max: int = settings.UTTERANCE_QUEUE_MAX):
        self.engine = engine
        self._on_result = on_result
        self._queue: "queue.Queue" = queue.Queue()
        self._queue_max = queue_max
        self._lock = threading.Lock()
        self._state = STATE_LOADING
        self._error = ""
        self._dropped = 0
        self._done = 0
        self._working = False
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="voice-whisper", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                log.warning("Whisper のスレッドが %.0f 秒で終わらなかったので、待たずに終了します。", timeout)
        with self._lock:
            if self._state != STATE_ERROR:
                self._state = STATE_STOPPED

    def submit(self, utterance) -> None:
        # 追いつかないときは古い発話から捨てる(新しい発話のほうが大事)
        while self._queue.qsize() >= self._queue_max:
            try:
                old = self._queue.get_nowait()
            except queue.Empty:
                break
            if old is None:      # 終了の合図は残す
                self._queue.put(None)
                return
            with self._lock:
                self._dropped += 1
            log.warning("文字起こしが追いつかないので、古い発話(%.1f 秒)を捨てました。", old.duration_sec)
        self._queue.put(utterance)

    def status(self) -> TranscriberStatus:
        with self._lock:
            return TranscriberStatus(self._state, getattr(self.engine, "model_name", "?"),
                                     getattr(self.engine, "device", None) or "-", self._error,
                                     self._queue.qsize(), self._dropped, self._done, self._working)

    def _set(self, state, error=""):
        with self._lock:
            self._state, self._error = state, error

    def _run(self) -> None:
        try:
            t0 = time.monotonic()
            self.engine.load()
            self._set(STATE_READY)
            log.info("Whisper の準備ができました(%s、%s、%.1f 秒)。", self.engine.model_name,
                     self.engine.device, time.monotonic() - t0)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if isinstance(e, ImportError):
                msg += "(pip install -r integration/requirements-voice.txt)"
            self._set(STATE_ERROR, msg)
            log.error("Whisper を準備できませんでした: %s", msg)
            return
        while True:
            utt = self._queue.get()
            if utt is None:
                return
            started = time.monotonic()
            with self._lock:
                self._working = True
            output, error = None, ""
            try:
                output = self.engine.transcribe(to_float32(utt.audio))
                text = output.text
            except Exception as e:
                text, error = "", f"{type(e).__name__}: {e}"
                log.error("文字起こしでエラー: %s", error)
            with self._lock:
                self._done += 1
                self._working = False
            try:
                self._on_result(Transcription(utt, text, started, time.monotonic(), output, error))
            except Exception:
                log.exception("文字起こしの結果の処理でエラー")
