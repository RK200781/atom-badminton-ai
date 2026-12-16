# -*- coding: utf-8 -*-
"""gemini_live_check.py(Gemini Live だけを試すスクリプト)のテスト。Gemini・マイク・スピーカーは使わない。"""

import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gemini_live_check as glc  # noqa: E402
from voice.live import CONNECTED, HEARD, REPLY, TOOL, TOOL_START, TURN_DONE, LiveEvent, ToolCall  # noqa: E402
from voice.records import EventLog, read_rows  # noqa: E402


class FakeLive:
    def __init__(self):
        self.cfg = SimpleNamespace(live_model="test-live")
        self.queue = []
        self.fed = 0
        self.results = []

    def feed_audio(self, samples):
        self.fed += 1

    def events(self):
        items, self.queue = self.queue, []
        yield from items

    def send_tool_result(self, call, accepted, detail):
        self.results.append((call.name, accepted, detail))
        return True


class CheckerTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.live = FakeLive()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = EventLog(Path(self.tmp.name), "check_t")
        self.addCleanup(self.log.close)
        self.lines = []
        self.c = glc.Checker(self.live, self.log, clock=lambda: self.now, out=self.lines.append)

    def ev(self, kind, **kw):
        self.live.queue.append(LiveEvent(kind=kind, time=self.now, **kw))

    def speak(self, start, sec):
        """start 秒から sec 秒話して、その後 1.5 秒黙る(20ms ずつ送る)。"""
        loud = (8000 * np.sin(np.arange(glc.CHUNK) / 3)).astype(np.int16)
        quiet = np.zeros(glc.CHUNK, np.int16)
        self.now = start
        for _ in range(int(sec / 0.02)):
            self.c.feed(loud)
            self.now += 0.02
        for _ in range(int(1.5 / 0.02)):
            self.c.feed(quiet)
            self.now += 0.02

    def test_latency_tool_and_conversation(self):
        self.ev(CONNECTED)
        self.c.poll()
        self.assertTrue(self.c.connected)
        self.speak(1.0, 1.0)                     # 2.0 秒ごろに話し終わる
        self.now = 3.0
        self.ev(HEARD, text="こんにちは")
        self.ev(REPLY)                           # 返事の声が届き始めた
        self.ev(REPLY, text="こんにちは。")
        self.ev(TOOL, call=ToolCall("c1", TOOL_START, "start", 3.0, 1))
        self.ev(TURN_DONE)
        self.c.poll()
        self.assertEqual(len(self.c.latencies), 1)
        self.assertAlmostEqual(self.c.latencies[0], 1.0, delta=0.05)
        self.assertEqual(self.live.results, [(TOOL_START, False, glc.TEST_RESULT)])   # 発射機は動かさない
        self.assertEqual(self.c.tools, [TOOL_START])
        self.assertTrue(any("聞き取り「こんにちは」" in x for x in self.lines))
        kinds = [r["種類"] for r in read_rows(self.log.path)]
        for k in ("接続", "返事まで", "関数", "会話"):
            self.assertIn(k, kinds)
        self.assertGreater(self.live.fed, 0)

    def test_summarize(self):
        self.assertIn("測れません", glc.summarize([]))
        s = glc.summarize([1.0, 3.0, 2.0])
        self.assertIn("中央値 2.00", s)
        self.assertIn("最大 3.00", s)


class WavTest(unittest.TestCase):
    def test_read_wav_resamples_to_16k_mono(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(np.ones(4800 * 2, "<i2").tobytes())
            samples = glc.read_wav(path)
        self.assertEqual(samples.size, 1600)
        self.assertEqual(samples.dtype, np.int16)

    def test_args(self):
        a = glc.parse_args([])
        self.assertIsNone(a.wav)
        self.assertEqual(a.repeat, 10)
        self.assertFalse(a.no_play)


if __name__ == "__main__":
    unittest.main()
