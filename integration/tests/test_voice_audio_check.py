# -*- coding: utf-8 -*-
"""Gemini の返事の声が鳴らないときを見分ける記録と、スピーカーの再生が止まったときのやり直し、
トランシーバー式で自動で閉じた直後に安全策へ切り替えてしまわないこと(2026-12-17)のテスト。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_voice_live as tvl  # noqa: E402
import test_voice_ptt as ptt  # noqa: E402
from voice import settings  # noqa: E402
from voice.link import ONLINE  # noqa: E402
from voice.live import REPLY, TURN_DONE, GeminiLive, LiveEvent  # noqa: E402
from voice.llm import GeminiConfig  # noqa: E402
from voice.player import AudioPlayer  # noqa: E402


def audio_message(seconds=0.0, done=False, text=""):
    data = b"\0\0" * int(settings.GEMINI_OUTPUT_RATE * seconds)
    parts = [SimpleNamespace(inline_data=SimpleNamespace(data=data))] if data else []
    sc = SimpleNamespace(input_transcription=None,
                         output_transcription=SimpleNamespace(text=text) if text else None,
                         model_turn=SimpleNamespace(parts=parts), interrupted=False, turn_complete=done)
    return SimpleNamespace(server_content=sc, tool_call=None, session_resumption_update=None, go_away=None)


class LiveAudioCountTest(unittest.TestCase):
    def test_turn_done_reports_received_audio(self):
        live = GeminiLive(GeminiConfig(api_key=tvl.KEY, live_model="t"), connect=tvl.FakeConnect())
        live._handle_message(audio_message(1.0, text="はい"))
        live._handle_message(audio_message(0.5))
        live._handle_message(audio_message(done=True))
        done = [e for e in live.events() if e.kind == TURN_DONE]
        self.assertAlmostEqual(done[-1].audio_sec, 1.5, places=3)
        live._handle_message(audio_message(text="文字だけ"))
        live._handle_message(audio_message(done=True))
        self.assertEqual([e for e in live.events() if e.kind == TURN_DONE][-1].audio_sec, 0.0)   # 数え直している


class SilentReplyLogTest(unittest.TestCase):
    make = ptt.AssistantPttTest.make

    def finish(self, a, text, audio_sec):
        self.live.queue.append(LiveEvent(kind=REPLY, time=self.now, text=text))
        self.live.queue.append(LiveEvent(kind=TURN_DONE, time=self.now, audio_sec=audio_sec))
        a.poll()

    def test_reply_without_voice_is_marked(self):
        a = self.make()
        self.now = 5.0
        with self.assertLogs("voice.assistant", level="WARNING"):
            self.finish(a, "画面にメニューを出しました", 0.0)
        self.assertIn("声なし", a.status().recent_log[-1][2])
        self.assertIn("声なし", a.last_reply)
        self.finish(a, "いいですね", 2.0)
        self.assertNotIn("声なし", a.status().recent_log[-1][2])

    def test_auto_close_does_not_switch_to_fallback_at_once(self):
        """30 秒で自動で閉じたとき、最後の言葉から 10 秒以上たっていても、閉じた瞬間には安全策にしない。"""
        a = self.make()
        self.now = 2.0
        ptt.AssistantPttTest.hear(self, a, ptt.said("どうぞ", end=1.0))
        self.now = 4.0
        ptt.AssistantPttTest.hear(self, a, ptt.said("スタート", end=3.0))
        self.now = 2.0 + settings.PTT_MAX_OPEN_SEC            # 閉じる「どうぞ」なしで自動で閉じる(最後の言葉から 28 秒)
        a.poll()
        self.assertFalse(a.status().ptt_open)
        self.assertEqual(a.mode, ONLINE)                         # すぐには切り替えない(返事を待つ)
        self.now += 5.0
        a.poll()
        self.assertEqual(a.mode, ONLINE)
        self.now += 6.0                                          # 閉じてから 10 秒、何も来ない
        a.poll()
        self.assertNotEqual(a.mode, ONLINE)




class SpeakerStallTest(unittest.TestCase):
    def setUp(self):
        self.now = [10.0]
        self.streams = []
        self.p = AudioPlayer(rate=24000, clock=lambda: self.now[0],
                             stream_factory=lambda r, d, cb: self.streams.append(tvl.FakeStream(r, d, cb))
                             or self.streams[-1])
        self.p.start()

    def test_stalled_only_when_audio_waits(self):
        self.assertFalse(self.p.stalled(100.0))                 # 鳴らす音が無ければ止まっていない
        self.p.play(np.ones(48000, np.int16), 24000)
        self.now[0] = 11.0
        self.streams[0].pull(240)                                # 再生が進んでいる
        self.assertFalse(self.p.stalled(11.0 + settings.PLAYBACK_STALL_SEC - 0.1))
        self.assertTrue(self.p.stalled(11.0 + settings.PLAYBACK_STALL_SEC + 0.1))   # 進まなくなった

    def test_assistant_restarts_stalled_speaker(self):
        pipeline = tvl.FakePipeline()
        from voice.assistant import VoiceAssistant
        clock = [10.0]
        a = VoiceAssistant(pipeline, live=None, player=self.p, clock=lambda: clock[0])
        self.p.play(np.ones(48000, np.int16), 24000)             # 声が届いたが、スピーカーが呼んでこない
        clock[0] = self.now[0] = 10.0 + settings.PLAYBACK_STALL_SEC + 0.5
        a.poll()
        self.assertEqual(len(self.streams), 2)                   # 再生をやり直した
        self.assertEqual(a.speaker_stalls, 1)
        self.assertIn("再生が止まっています", a.status().recent_log[-1][2])
        self.assertTrue(self.p.playing)                          # 声は捨てていない
        self.streams[1].pull(240)
        a.poll()
        self.assertIn("再生が戻りました", a.status().recent_log[-1][2])


if __name__ == "__main__":
    unittest.main()


class PttBufferTest(unittest.TestCase):
    def test_buffer_covers_a_whole_utterance(self):
        """発話は最長 SEG_MAX_SEC で区切られ、聞き取りに約 1 秒かかる。その始めの声まで取っておけること。"""
        self.assertGreaterEqual(settings.PTT_BUFFER_SEC, settings.SEG_MAX_SEC + 2.0)

    def test_open_sends_start_of_long_utterance(self):
        import asyncio
        from voice import live as live_mod
        clock = [0.0]
        g = GeminiLive(GeminiConfig(api_key=tvl.KEY, live_model="t"), connect=tvl.FakeConnect(), clock=lambda: clock[0])
        g.ptt = True
        q = asyncio.Queue()
        g._audio_q = q
        n = settings.UDP_AUDIO_SAMPLES
        per = n / settings.SAMPLE_RATE
        t = 0.0
        while t <= settings.SEG_MAX_SEC + 1.0:                    # 15 秒の発話 + 聞き取りの 1 秒
            g._enqueue(q, np.full(n, 1, "<i2").tobytes(), t)
            t += per
        while not q.empty():
            q.get_nowait()
        g._open_turn_in_loop(0.0 - settings.PTT_PREROLL_SEC)      # 発話の始まりから送る
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        self.assertIs(items[0], live_mod._ACTIVITY_START)
        sent_sec = sum(len(x) for x in items[1:]) / 2 / settings.SAMPLE_RATE
        self.assertGreater(sent_sec, settings.SEG_MAX_SEC)        # 発話の始めの声まで送っている
