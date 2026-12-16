# -*- coding: utf-8 -*-
"""Gemini Live だけを試す(発射機・カメラ・StickS3 は使わない)。

    python gemini_live_check.py                         PC のマイクで話す(Ctrl+C で終わり)
    python gemini_live_check.py --wav hello.wav         wav を送る(既定 10 回。返事までの秒数の中央値と最大を出す)
    python gemini_live_check.py --wav hello.wav --repeat 3 --gap 6
    python gemini_live_check.py --no-play               返事の声を鳴らさない(文字起こしだけ見る)
    python gemini_live_check.py --model gemini-3.8-live モデルを変えて試す(普段は .env の GEMINI_LIVE_MODEL)

表示するもの:聞き取った文、返事(文字起こし)、返事までの秒数(話し終わり → 返事の声が届き始めるまで)、呼ばれた関数。
関数(start_launcher など)が呼ばれても**発射機は動かさない**(「テストなので発射機は動かしません」と Gemini に返す)。

**マイクの音(または wav)は Google に送られる。** API キーはリポジトリ直下の .env の GEMINI_API_KEY。
記録は voice_logs/gemini_check_<セッション>.csv(Git の管理外。返事までの秒数は「返事まで_秒」の列)。

マイクとスピーカーを両方使うと、スピーカーの返事をマイクが拾うことがある。イヤホンを使うか、--no-play にする。
"""

import argparse
import dataclasses
import datetime
import logging
import queue
import secrets
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice import settings  # noqa: E402
from voice.link import LinkMonitor  # noqa: E402
from voice.live import (CONNECTED, DISCONNECTED, HEARD, INTERRUPTED, REPLY, TOOL, TURN_DONE,  # noqa: E402
                        GeminiLive)
from voice.llm import load_gemini_config  # noqa: E402
from voice.player import resample  # noqa: E402
from voice.records import EventLog  # noqa: E402
from voice.segmenter import Segmenter  # noqa: E402

log = logging.getLogger("gemini_live_check")

CHUNK = settings.SAMPLE_RATE // 50          # 20ms(StickS3 と同じ大きさ)
TEST_RESULT = "テストなので発射機は動かしません"


def read_wav(path: Path) -> np.ndarray:
    """wav → 16kHz・16bit・モノラル。"""
    with wave.open(str(path), "rb") as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"16bit の wav にしてください({width * 8}bit でした)")
    samples = np.frombuffer(raw, "<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return resample(samples, rate, settings.SAMPLE_RATE)


def summarize(latencies) -> str:
    if not latencies:
        return "返事までの秒数:測れませんでした(返事が来なかった)"
    xs = sorted(latencies)
    return (f"返事までの秒数({len(xs)} 回):中央値 {statistics.median(xs):.2f} 秒、最大 {xs[-1]:.2f} 秒、"
            f"最小 {xs[0]:.2f} 秒  [{', '.join(f'{x:.2f}' for x in latencies)}]")


class Checker:
    """Gemini Live のイベントを表示・記録し、返事までの秒数を測る(LinkMonitor と同じ測り方)。"""

    def __init__(self, live, event_log, clock=time.monotonic, out=print):
        self.live = live
        self.event_log = event_log
        self.clock = clock
        self.out = out
        self.monitor = LinkMonitor(no_reply_sec=1e9)    # 返事までの秒数を測るだけ(切り替えはしない)
        self.segmenter = Segmenter()
        self.latencies = []
        self.tools = []
        self.connected = False
        self._heard = self._reply = ""
        self._measured = 0

    def feed(self, samples) -> None:
        """送る音(16kHz)。Gemini に送り、話し終わりを測る。"""
        now = self.clock()
        self.live.feed_audio(samples)
        for u in self.segmenter.feed(samples, now):
            self.monitor.on_user_speech(u.speech_end_time - u.speech_sec, u.speech_end_time, "発話")

    def poll(self) -> None:
        for ev in self.live.events():
            if ev.kind == CONNECTED:
                self.connected = True
                self.monitor.on_connected(ev.time)
                self._write("接続", f"つながりました(モデル {self.live.cfg.live_model})")
            elif ev.kind == DISCONNECTED:
                self.connected = False
                self.monitor.connected = False
                self._write("切断", ("予定どおり:" if ev.planned else "") + ev.text)
            elif ev.kind == HEARD:
                self.monitor.on_activity(ev.time)
                self._heard += ev.text
            elif ev.kind == REPLY:
                self.monitor.on_activity(ev.time, reply=not ev.text)
                self._reply += ev.text
            elif ev.kind == TOOL:
                self.monitor.on_activity(ev.time, reply=True)
                self.tools.append(ev.call.name)
                self._write("関数", f"{ev.call.name} が呼ばれました(聞き取り「{self._heard.strip()}」)→ {TEST_RESULT}")
                self.live.send_tool_result(ev.call, False, TEST_RESULT)
            elif ev.kind in (TURN_DONE, INTERRUPTED):
                if self._heard.strip() or self._reply.strip():
                    cut = "(途中で止めた)" if ev.kind == INTERRUPTED else ""
                    self._write("会話", f"聞き取り「{self._heard.strip()}」/ 返事「{self._reply.strip()}{cut}」")
                self._heard = self._reply = ""
        self.monitor.tick(self.clock())
        if self.monitor.latency_count != self._measured:
            self._measured = self.monitor.latency_count
            lat = self.monitor.last_reply_latency
            self.latencies.append(lat)
            self._write("返事まで", f"話し終わりから返事が届き始めるまで {lat:.2f} 秒", latency=lat)

    def _write(self, kind, text, latency=None) -> None:
        self.out(f"{datetime.datetime.now():%H:%M:%S} [{kind}] {text}")
        if self.event_log is not None:
            self.event_log.write(kind, text, latency=latency, mode="確認")


def wait_connected(checker, timeout: float, feed_silence=True) -> bool:
    deadline = time.monotonic() + timeout
    silence = np.zeros(CHUNK, np.int16)
    while time.monotonic() < deadline:
        if feed_silence:
            checker.feed(silence)
        checker.poll()
        if checker.connected:
            return True
        time.sleep(0.02)
    return False


def run_wav(checker, samples, repeat: int, gap: float) -> None:
    silence = np.zeros(CHUNK, np.int16)
    for i in range(repeat):
        print(f"--- {i + 1}/{repeat} 回目を送ります")
        t0 = time.monotonic()
        for k, start in enumerate(range(0, samples.size, CHUNK)):
            chunk = samples[start:start + CHUNK]
            if chunk.size < CHUNK:
                chunk = np.concatenate([chunk, np.zeros(CHUNK - chunk.size, np.int16)])
            checker.feed(chunk)
            checker.poll()
            _sleep_until(t0 + (k + 1) * 0.02)
        t1 = time.monotonic()
        n = int(gap / 0.02)
        for k in range(n):         # 話し終わった後も無音を送り続ける(Gemini が話し終わりに気づけるように)
            checker.feed(silence)
            checker.poll()
            _sleep_until(t1 + (k + 1) * 0.02)


def run_mic(checker) -> None:
    import sounddevice as sd
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata[:, 0].copy())
    print("PC のマイクで話してください(Ctrl+C で終わり)。")
    with sd.InputStream(samplerate=settings.SAMPLE_RATE, channels=1, dtype="int16", blocksize=CHUNK,
                        device=None, callback=callback):
        while True:
            try:
                checker.feed(q.get(timeout=0.1))
            except queue.Empty:
                pass
            checker.poll()


def _sleep_until(t: float) -> None:
    d = t - time.monotonic()
    if d > 0:
        time.sleep(d)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Gemini Live だけを試す(発射機は動かさない)")
    p.add_argument("--wav", type=Path, default=None, help="送る wav(16bit)。無ければ PC のマイク")
    p.add_argument("--repeat", type=int, default=10, help="--wav を送る回数(既定 10)")
    p.add_argument("--gap", type=float, default=8.0, help="--wav を送った後、次を送るまで待つ秒数(既定 8)")
    p.add_argument("--model", default=None, help="使うモデル(既定は .env の GEMINI_LIVE_MODEL、空なら "
                                                 f"{settings.GEMINI_LIVE_DEFAULT_MODEL})")
    p.add_argument("--no-play", action="store_true", help="返事の声を PC のスピーカーで鳴らさない")
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_gemini_config()
    if not cfg.has_key:
        print("Gemini の API キーがありません。リポジトリ直下の .env に GEMINI_API_KEY を書いてください。")
        return 1
    if args.model:
        cfg = dataclasses.replace(cfg, live_model=args.model)
    samples = read_wav(args.wav) if args.wav else None

    player = None
    if not args.no_play:
        from voice.player import AudioPlayer
        player = AudioPlayer()
        player.start()
    live = GeminiLive(cfg, on_audio_out=player.play_pcm16 if player else None,
                      on_interrupted=player.clear if player else None, idle_sec=None)
    session = f"check_{datetime.datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
    event_log = EventLog(settings.LOG_DIR, session)
    checker = Checker(live, event_log)
    print(f"Gemini Live({cfg.live_model})につなぎます。{'wav' if samples is not None else 'マイク'}の音を Google に送ります。"
          f"記録: {event_log.path}")
    live.start()
    try:
        if not wait_connected(checker, settings.GEMINI_LIVE_CONNECT_TIMEOUT_SEC + 5):
            print(f"つながりませんでした:{live.status().error or '時間切れ'}")
            return 1
        if samples is not None:
            run_wav(checker, samples, args.repeat, args.gap)
        else:
            run_mic(checker)
    except KeyboardInterrupt:
        pass
    finally:
        live.stop()
        if player is not None:
            player.stop()
        print(summarize(checker.latencies))
        if checker.tools:
            print(f"呼ばれた関数:{', '.join(checker.tools)}(発射機は動かしていません)")
        event_log.write("まとめ", summarize(checker.latencies), mode="確認")
        event_log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
