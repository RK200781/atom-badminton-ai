# -*- coding: utf-8 -*-
"""PC のスピーカーで鳴らす(Gemini の返事の声と、VOICEVOX の知らせ)。sounddevice を使う。

    player = AudioPlayer(); player.start()
    player.play_pcm16(data_bytes, 24000)    # Gemini の返事(届いた分から続けて鳴らす)
    player.play(samples_int16, rate)        # VOICEVOX
    player.clear()                          # 鳴らしている途中の声をやめる(Gemini が話を止めたとき)
    player.beep(2)                          # 短い通知音を 2 回(VOICEVOX が使えないときの知らせ)
    player.last_sound_time                  # 最後に音を鳴らした時刻(マイクが拾った声と区別するため)
    player.sound_between(t0, t1)            # t0〜t1 のどこかで音を鳴らしていたか(「どうぞ」が Gemini の声でないか)
    player.stalled(now)                     # 鳴らす音があるのに、スピーカーの再生が止まっているか
    player.restart()                        # 再生をやり直す(鳴らす音は捨てない)
    player.stop()

スピーカーが使えなくても例外にしない(error に理由を入れ、音は捨てる。発射機の操作はそのまま)。
"""

import collections
import logging
import threading
import time

import numpy as np

from . import settings

log = logging.getLogger("voice.player")


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    samples = np.asarray(samples, np.int16)
    if rate == target or samples.size == 0:
        return samples
    n_out = max(1, int(round(samples.size * target / rate)))
    out = np.interp(np.linspace(0, samples.size - 1, n_out), np.arange(samples.size), samples.astype(np.float64))
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def _default_stream(rate, device, callback):
    import sounddevice as sd
    return sd.OutputStream(samplerate=rate, channels=1, dtype="int16", device=device, callback=callback)


def make_beeps(count: int, rate: int, freq: float = settings.BEEP_FREQ_HZ, sec: float = settings.BEEP_SEC,
               gap: float = settings.BEEP_GAP_SEC, volume: float = settings.BEEP_VOLUME) -> np.ndarray:
    """短い通知音を count 回(言葉ではないので、マイクが拾っても Whisper の命令にならない)。"""
    if count <= 0:
        return np.zeros(0, np.int16)
    n = int(rate * sec)
    t = np.arange(n) / rate
    fade = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / max(1, int(rate * 0.01)))
    tone = (np.sin(2 * np.pi * freq * t) * fade * volume * 32767).astype(np.int16)
    silence = np.zeros(int(rate * gap), np.int16)
    parts = []
    for i in range(count):
        parts.append(tone)
        if i < count - 1:
            parts.append(silence)
    return np.concatenate(parts)


class AudioPlayer:
    def __init__(self, rate: int = settings.PLAYBACK_RATE, device=settings.PLAYBACK_DEVICE, stream_factory=None,
                 clock=time.monotonic):
        self.rate = rate
        self.device = device
        self._factory = stream_factory or _default_stream
        self._lock = threading.Lock()
        self._chunks = collections.deque()
        self._offset = 0            # 先頭の塊の、どこまで鳴らしたか
        self._stream = None
        self._clock = clock
        self.last_sound_time = None     # 最後に音を鳴らした時刻(clock。まだなら None)
        self._spans = collections.deque(maxlen=64)  # 鳴らしていた間 [始め, 終わり](clock)
        self.error = ""
        self.last_callback_time = None  # スピーカーから最後に「次の音をください」と呼ばれた時刻(再生が動いている印)
        self._queued_since = None       # 鳴らす音が溜まり始めた時刻(再生が止まっているかの判断に使う)

    def start(self) -> bool:
        try:
            self._stream = self._factory(self.rate, self.device, self._callback)
            self._stream.start()
            return True
        except Exception as e:
            self._stream = None
            self.error = f"スピーカーを使えません({type(e).__name__}: {e})"
            log.error("%s。声の返事・知らせは鳴りません(sounddevice を入れる、スピーカーをつなぐ)。", self.error)
            return False

    def stop(self) -> None:
        self._close_stream()
        self.clear()

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def restart(self) -> bool:
        """再生をやり直す(スピーカーの再生が止まったとき)。鳴らす音は捨てない。"""
        self._close_stream()
        self.error = ""
        self.last_callback_time = None
        with self._lock:
            self._queued_since = self._clock() if self._chunks else None
        return self.start()

    def stalled(self, now: float, sec: float = None) -> bool:
        """鳴らす音が溜まっているのに、sec 秒以上スピーカーの再生が進んでいない(音が鳴らない)か。"""
        sec = settings.PLAYBACK_STALL_SEC if sec is None else sec
        with self._lock:
            if not self._chunks or self._queued_since is None:
                return False
            since = max(self._queued_since, self.last_callback_time or self._queued_since)
        return now - since > sec

    def play(self, samples, rate: int) -> None:
        data = resample(np.asarray(samples, np.int16), rate, self.rate)
        if data.size == 0:
            return
        with self._lock:
            if not self._chunks:
                self._queued_since = self._clock()
            self._chunks.append(data)

    def beep(self, count: int) -> None:
        self.play(make_beeps(count, self.rate), self.rate)

    def play_pcm16(self, data: bytes, rate: int) -> None:
        self.play(np.frombuffer(data, "<i2"), rate)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._queued_since = None

    def sound_between(self, t0: float, t1: float) -> bool:
        """t0〜t1(clock)のどこかで音を鳴らしていたか。"""
        with self._lock:
            return any(start <= t1 and end >= t0 for start, end in self._spans)

    @property
    def playing(self) -> bool:
        with self._lock:
            return bool(self._chunks)

    def _callback(self, outdata, frames, time_info, status) -> None:
        out = outdata.reshape(-1)
        self.last_callback_time = self._clock()
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                head = self._chunks[0]
                n = min(frames - filled, head.size - self._offset)
                out[filled:filled + n] = head[self._offset:self._offset + n]
                filled += n
                self._offset += n
                if self._offset >= head.size:
                    self._chunks.popleft()
                    self._offset = 0
        if filled > 0:
            now = self._clock()
            self.last_sound_time = now
            gap = 2.0 * frames / self.rate + 0.05   # 続けて鳴らしているなら、同じ間にまとめる
            with self._lock:
                if self._spans and now - self._spans[-1][1] <= gap:
                    self._spans[-1][1] = now
                else:
                    self._spans.append([now - frames / self.rate, now])
        if filled < frames:
            out[filled:] = 0
