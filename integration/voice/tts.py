# -*- coding: utf-8 -*-
"""VOICEVOX で短い知らせを話す(Gemini Live の接続が切れた・戻ったとき。voice/link.py が決める)。

VOICEVOX(アプリまたはエンジン)を PC で起動しておく。インターネットは使わない(PC の中の 127.0.0.1:50021)。

    announcer = Announcer(Voicevox(), player)
    announcer.prepare([...])     # 先に声を作っておく(別スレッド。言うときに待たないように)
    announcer.say("接続が切れました。")    # 別スレッドで作って鳴らす(作ってあればすぐ)

VOICEVOX が起動していなくても例外にしない(error に理由を入れ、ログに出す。発射機の操作はそのまま)。
そのときは代わりに短い通知音を鳴らす(回数は settings.ANNOUNCE_BEEPS)。tts=None(--no-voicevox)なら、いつも通知音。
"""

import io
import json
import logging
import threading
import urllib.parse
import urllib.request
import wave

import numpy as np

from . import settings

log = logging.getLogger("voice.tts")


class Voicevox:
    def __init__(self, url: str = settings.VOICEVOX_URL, speaker: int = settings.VOICEVOX_SPEAKER,
                 timeout: float = settings.VOICEVOX_TIMEOUT_SEC, opener=None):
        self.url = url.rstrip("/")
        self.speaker = speaker
        self.timeout = timeout
        self._open = opener or urllib.request.urlopen

    def synthesize(self, text: str):
        """文 → (int16 の音, サンプリング周波数)。"""
        q = urllib.parse.urlencode({"text": text, "speaker": self.speaker})
        req = urllib.request.Request(f"{self.url}/audio_query?{q}", data=b"", method="POST")
        with self._open(req, timeout=self.timeout) as r:
            query = json.loads(r.read().decode("utf-8"))
        req = urllib.request.Request(f"{self.url}/synthesis?speaker={self.speaker}",
                                     data=json.dumps(query).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json"})
        with self._open(req, timeout=self.timeout) as r:
            wav = r.read()
        return read_wav_bytes(wav)


def read_wav_bytes(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{width * 8}bit の wav には対応していません")
    samples = np.frombuffer(raw, "<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples, rate


class Announcer:
    def __init__(self, tts, player, beeps=None):
        self.tts = tts
        self.player = player
        self.beeps = settings.ANNOUNCE_BEEPS if beeps is None else beeps
        self._cache = {}
        self._lock = threading.Lock()
        self.error = ""
        self.last_text = ""

    def prepare(self, texts) -> None:
        if self.tts is None:
            return
        threading.Thread(target=self._prepare, args=(list(texts),), name="voicevox-prepare", daemon=True).start()

    def say(self, text: str) -> None:
        self.last_text = text
        log.info("知らせ(%s):「%s」", "VOICEVOX" if self.tts is not None else "通知音", text)
        threading.Thread(target=self._say, args=(text,), name="voicevox-say", daemon=True).start()

    def _prepare(self, texts) -> None:
        for t in texts:
            if self._get(t) is None:
                return      # 1 つ目で失敗したら、残りも作れない(起動していない)

    def _say(self, text: str) -> None:
        voice = self._get(text) if self.tts is not None else None
        if voice is not None:
            self.player.play(*voice)
        else:
            self.player.beep(self.beeps.get(text, 1))

    def _get(self, text):
        with self._lock:
            if text in self._cache:
                return self._cache[text]
        try:
            voice = self.tts.synthesize(text)
        except Exception as e:
            self.error = f"VOICEVOX を使えません({type(e).__name__}: {e})"
            log.warning("%s。VOICEVOX を起動しておく(%s)。", self.error, getattr(self.tts, "url", ""))
            return None
        self.error = ""
        with self._lock:
            self._cache[text] = voice
        return voice
