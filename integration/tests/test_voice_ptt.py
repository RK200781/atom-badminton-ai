# -*- coding: utf-8 -*-
"""トランシーバー式(「どうぞ」で話しかけ始め・終わり)のテスト。Gemini・StickS3 は偽物を使う。"""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_voice_live import (KEY, FakeAnnouncer, FakeConnect, FakeLive, FakePipeline, FakePlayer,  # noqa: E402
                             FakeStream, wait_for)
from voice import settings  # noqa: E402
from voice.assistant import VoiceAssistant  # noqa: E402
from voice.commands import NONE, START, STOP, CommandResult, count_ptt_keywords, normalize, strip_ptt_keywords  # noqa: E402
from voice.link import FALLBACK, ONLINE, LinkMonitor  # noqa: E402
from voice.live import (CONNECTED, DISCONNECTED, HEARD, REPLY, TOOL, TURN_DONE, GeminiLive, LiveEvent,  # noqa: E402
                        ToolCall, build_live_config)  # noqa: E402
from voice.llm import GeminiConfig  # noqa: E402
from voice.player import AudioPlayer  # noqa: E402
from voice.records import EventLog  # noqa: E402


class KeywordTest(unittest.TestCase):
    def test_count(self):
        self.assertEqual(count_ptt_keywords("どうぞ"), 1)
        self.assertEqual(count_ptt_keywords("ドウゾ。"), 1)
        self.assertEqual(count_ptt_keywords("どーぞー"), 1)
        self.assertEqual(count_ptt_keywords("どうぞ、メニューを作って、どうぞ。"), 2)
        self.assertEqual(count_ptt_keywords("どうぞよろしくお願いします"), 0)
        self.assertEqual(count_ptt_keywords("オーバー"), 0)    # 前の合図はもう使わない
        self.assertEqual(count_ptt_keywords("スタート"), 0)
        self.assertEqual(count_ptt_keywords(""), 0)
        self.assertEqual(strip_ptt_keywords("どうぞ、メニューを作って。どうぞ"), normalize("メニューを作って"))
        self.assertEqual(strip_ptt_keywords("どうぞ どうぞ"), "")
        self.assertEqual(strip_ptt_keywords("どうぞ、どうぞよろしく"), normalize("どうぞよろしく"))


class ConfigTest(unittest.TestCase):
    def test_ptt_config(self):
        c = build_live_config(ptt=True)
        self.assertEqual(c["realtime_input_config"],
                         {"automatic_activity_detection": {"disabled": True},
                          "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY"})
        self.assertIn("どうぞ", c["system_instruction"])
        self.assertNotIn("realtime_input_config", build_live_config())
        self.assertNotIn("トランシーバー", build_live_config()["system_instruction"])


class LivePttTest(unittest.TestCase):
    """送る順:閉じている間は無音、開いたら取っておいた声から、閉じたら また無音。"""

    def make(self):
        self.connect = FakeConnect()
        live = GeminiLive(GeminiConfig(api_key=KEY, live_model="test-live"), connect=self.connect,
                          retry_sec=(0.05,), idle_sec=None, ptt=True)
        live.start()
        self.addCleanup(live.stop)
        self.assertTrue(wait_for(lambda: live.connected))
        return live, self.connect.sessions[0]

    def audio_after(self, s, i):
        return [d for k, d in s.order[i:] if k == "audio"]

    def test_order(self):
        live, s = self.make()
        self.assertEqual(self.connect.configs[0]["realtime_input_config"]["automatic_activity_detection"],
                         {"disabled": True})
        voice = np.full(320, 1000, np.int16)
        live.feed_audio(voice)                          # 「どうぞ」の前の雑談:無音を送る
        self.assertTrue(wait_for(lambda: len(s.order) >= 1))
        self.assertEqual(s.order[0][1], bytes(640))
        self.assertFalse(live.sending)
        since = time.monotonic()
        time.sleep(0.01)
        for _ in range(3):                              # 「どうぞ、メニュー作って」(Whisper が分かる前に届いた声)
            live.feed_audio(voice)
        self.assertTrue(wait_for(lambda: sum(len(d) for k, d in s.order if k == "audio") >= 4 * 640))
        self.assertTrue(live.open_turn(since))
        self.assertTrue(wait_for(lambda: ("activity_start", None) in s.order))
        i = s.order.index(("activity_start", None))
        self.assertTrue(wait_for(lambda: len(self.audio_after(s, i)) >= 1))
        sent = b"".join(self.audio_after(s, i))
        self.assertEqual(sent, voice.tobytes() * 3)     # 取っておいた声(since より前の雑談は送らない)
        self.assertTrue(live.sending)
        live.feed_audio(voice)                          # 開いている間はそのまま送る
        self.assertTrue(wait_for(lambda: b"".join(self.audio_after(s, i)) == voice.tobytes() * 4))
        live.close_turn()
        self.assertTrue(wait_for(lambda: ("activity_end", None) in s.order))
        j = s.order.index(("activity_end", None))
        live.feed_audio(voice)
        self.assertTrue(wait_for(lambda: len(self.audio_after(s, j)) >= 1))
        self.assertEqual(self.audio_after(s, j), [bytes(640)])
        self.assertFalse(live.sending)

    def test_not_ptt_sends_voice(self):
        connect = FakeConnect()
        live = GeminiLive(GeminiConfig(api_key=KEY, live_model="m"), connect=connect, idle_sec=None)
        live.start()
        self.addCleanup(live.stop)
        self.assertTrue(wait_for(lambda: live.connected))
        live.feed_audio(np.full(320, 7, np.int16))
        self.assertTrue(wait_for(lambda: connect.sessions[0].audio))
        self.assertEqual(connect.sessions[0].audio[0]["data"], np.full(320, 7, np.int16).tobytes())
        self.assertFalse(live.open_turn(0.0))           # トランシーバー式でなければ何もしない


class PttLive(FakeLive):
    def __init__(self):
        super().__init__()
        self.turns = []
        self.turn_open = False

    def open_turn(self, since):
        if not self.connected:
            return False
        self.turns.append(("open", since))
        self.turn_open = True
        return True

    def close_turn(self):
        self.turns.append(("close", None))
        self.turn_open = False
        return True


def said(text, end, sec=1.0, kind=NONE):
    u = SimpleNamespace(speech_end_time=end, speech_sec=sec, finalized_time=end + 0.6, duration_sec=sec + 0.9)
    return SimpleNamespace(command=CommandResult(kind), text=text, latency_sec=0.8, dropped_reason="",
                           dropped=False, utterance=u)


class AssistantPttTest(unittest.TestCase):
    def make(self):
        self.now = 0.0
        self.pipeline, self.live, self.player = FakePipeline(), PttLive(), FakePlayer()
        self.player.spans = []
        self.player.sound_between = lambda t0, t1: any(a <= t1 and b >= t0 for a, b in self.player.spans)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = EventLog(Path(tmp.name), "t")
        self.addCleanup(log.close)
        self.monitor = LinkMonitor(10.0, 10.0)
        a = VoiceAssistant(self.pipeline, live=self.live, monitor=self.monitor, announcer=FakeAnnouncer(),
                           player=self.player, event_log=log, clock=lambda: self.now, ptt=True)
        a.start()
        self.live.queue.append(LiveEvent(kind=CONNECTED, time=0.0))
        a.poll()
        self.assertEqual(a.mode, ONLINE)
        return a

    def hear(self, a, *results):
        self.pipeline.pending.extend(results)
        return a.poll()

    def test_open_talk_close(self):
        a = self.make()
        self.now = 11.0
        self.hear(a, said("今日は暑いね", end=10.0))             # 合図なし:何もしない・返事も待たない
        self.assertEqual(self.live.turns, [])
        self.assertIsNone(self.monitor._pending)
        self.now = 21.0
        self.hear(a, said("どうぞ", end=20.0))
        self.assertEqual(self.live.turns, [("open", 20.6 - 1.9 - settings.PTT_PREROLL_SEC)])
        st = a.status()
        self.assertTrue(st.ptt_open)
        self.assertIn("送信中", st.sending_label)
        self.assertAlmostEqual(st.ptt_left_sec, settings.PTT_MAX_OPEN_SEC)
        self.assertFalse(a.can_notify(self.now))                 # 話しかけ中は知らせを送らない
        self.now = 24.0
        self.hear(a, said("練習メニューを作って", end=23.0))
        self.assertEqual(len(self.live.turns), 1)
        self.now = 26.0
        self.hear(a, said("どうぞ", end=25.0))
        self.assertEqual(self.live.turns[-1], ("close", None))
        st = a.status()
        self.assertFalse(st.ptt_open)
        self.assertIn("声は送っていません", st.sending_label)
        p = self.monitor._pending                                # 返事を待つのは閉じてから(全体を 1 つの発話として)
        self.assertEqual((p.end, p.text), (26.0, normalize("練習メニューを作って")))   # 閉じた時刻から数える

    def test_one_breath(self):
        a = self.make()
        self.now = 6.0
        self.hear(a, said("どうぞ、メニュー作って、どうぞ", end=5.0))
        self.assertEqual([k for k, _ in self.live.turns], ["open", "close"])

    def gemini_says(self, a, t, *pieces):
        """Gemini の返事の文字起こし(細切れで届く)と、その返事の終わり。"""
        for text in pieces:
            self.live.queue.append(LiveEvent(kind=REPLY, time=t, text=text))
        self.live.queue.append(LiveEvent(kind=TURN_DONE, time=t))
        a.poll()

    def test_echo_and_not_keyword(self):
        a = self.make()
        self.player.spans = [(4.0, 5.5)]                         # Gemini が話していた
        self.gemini_says(a, 4.5, "はい、どう", "ぞ")              # Gemini 自身が「どうぞ」と言った(細切れ)
        self.now = 6.0
        self.hear(a, said("はい、どうぞ", end=5.0))
        self.assertEqual(self.live.turns, [])
        self.assertIn("Gemini 自身の「どうぞ」", a.status().recent_log[-1][2])
        self.now = 16.0
        self.hear(a, said("どうぞよろしくお願いします", end=15.0))
        self.assertEqual(self.live.turns, [])

    def test_speaker_without_keyword_does_not_block(self):
        """スピーカーが鳴っていても、Gemini が「どうぞ」と言っていなければ、選手の「どうぞ」を受け付ける。"""
        a = self.make()
        self.player.spans = [(4.0, 9.0)]                         # 15 秒で区切った発話の途中で、Gemini が返事をしていた
        self.gemini_says(a, 5.0, "どんな練習がご希望ですか?", "内容を教えてください。")
        self.now = 16.0
        self.hear(a, said("どうぞ先ほどの4球の", end=15.0, sec=14.1))
        self.assertEqual([k for k, _ in self.live.turns], ["open"])

    def test_old_keyword_from_gemini_does_not_block_later(self):
        a = self.make()
        self.player.spans = [(4.0, 5.0), (30.0, 33.0)]
        self.gemini_says(a, 4.5, "どうぞ")                       # 前の返事で「どうぞ」と言っていた
        self.gemini_says(a, 31.0, "わかりました")                 # 今の返事には無い
        self.now = 36.0
        self.hear(a, said("どうぞ", end=35.0, sec=6.0))
        self.assertEqual([k for k, _ in self.live.turns], ["open"])

    def test_stop_works_without_keyword_and_while_open(self):
        a = self.make()
        self.now = 3.0
        items = self.hear(a, said("ストップ", end=2.0, kind=STOP))
        self.assertEqual(items[0].command.command.kind, STOP)
        self.hear(a, said("どうぞ", end=3.0))
        self.now = 5.0
        items = self.hear(a, said("ストップ", end=4.0, kind=STOP))
        self.assertEqual(items[0].command.command.kind, STOP)

    def test_timeout_and_disconnect(self):
        a = self.make()
        self.now = 2.0
        self.hear(a, said("どうぞ", end=1.0))
        self.now = 2.0 + settings.PTT_MAX_OPEN_SEC
        a.poll()
        self.assertEqual(self.live.turns[-1], ("close", None))
        self.assertFalse(a.status().ptt_open)
        self.assertIsNone(self.monitor._pending)        # 合図だけだったので、返事は待たない(安全策に切り替えない)
        self.now = 50.0
        self.hear(a, said("どうぞ", end=49.0))
        self.assertTrue(a.status().ptt_open)
        self.live.queue.append(LiveEvent(kind=DISCONNECTED, time=self.now, text="切れた"))
        a.poll()
        self.assertFalse(a.status().ptt_open)
        self.assertEqual(self.live.turns[-1][0], "open")         # 切れた接続には閉じる印を送らない

    def test_not_connected(self):
        a = self.make()
        self.live.connected = False
        self.now = 2.0
        self.hear(a, said("どうぞ", end=1.0))
        self.assertEqual(self.live.turns, [])
        self.assertIn("つながっていません", a.status().last_note)

    def test_gemini_start_after_turn(self):
        """「どうぞ、始めて、どうぞ」の後の start_launcher は、Gemini が話し始めていても受け付ける。"""
        a = self.make()
        self.now = 2.0
        self.hear(a, said("どうぞ、発射を始めて", end=1.0))
        self.pipeline.voice_time = 3.0
        self.now = 4.0
        self.hear(a, said("どうぞ", end=3.0))
        self.live.queue.append(LiveEvent(kind=HEARD, time=5.0, text="発射を始めて"))
        self.player.last_sound_time = 5.5                     # 「かしこまりました」と話し始めた
        self.now = 6.5
        self.live.queue.append(LiveEvent(kind=TOOL, time=6.5, call=ToolCall(
            call_id="1", name="start_launcher", kind=START, received_time=6.5, connection=1)))
        items = a.poll()
        self.assertEqual([i.command.command.kind for i in items if i.command], [START])


class GeminiBadgeTest(unittest.TestCase):
    """発射機の画面の上の帯:Gemini に声を送っているか。"""

    def st(self, **kw):
        from voice.assistant import AssistantStatus
        from voice.live import LiveStatus
        base = dict(mode=ONLINE, mode_label="", reason="", live=LiveStatus(state="接続済み", model="m"), ptt=True)
        base.update(kw)
        return AssistantStatus(**base)

    def test_states(self):
        import auto_main as am
        self.assertEqual(am.gemini_screen_state(None)[1], am.GEMINI_OFF)
        self.assertEqual(am.gemini_screen_state(self.st(live=None))[1], am.GEMINI_OFF)
        text, state = am.gemini_screen_state(self.st())
        self.assertEqual(state, am.GEMINI_WAITING)
        self.assertIn("止まっています", text)
        text, state = am.gemini_screen_state(self.st(ptt_open=True, ptt_left_sec=12.3))
        self.assertEqual(state, am.GEMINI_SENDING)
        self.assertIn("送信中", text)
        self.assertIn("あと 12 秒", text)
        self.assertEqual(am.gemini_screen_state(self.st(mode=FALLBACK))[1], am.GEMINI_DOWN)
        self.assertEqual(am.gemini_screen_state(self.st(ptt=False, sending=True))[1], am.GEMINI_SENDING)

class PlayerSpanTest(unittest.TestCase):
    def test_sound_between(self):
        streams, now = [], [10.0]
        p = AudioPlayer(rate=24000, clock=lambda: now[0],
                        stream_factory=lambda r, d, cb: streams.append(FakeStream(r, d, cb)) or streams[-1])
        p.start()
        self.assertFalse(p.sound_between(0, 100))
        p.play(np.ones(2400, np.int16), 24000)
        streams[0].pull(2400)                       # 10.0 秒に 0.1 秒鳴らした
        self.assertTrue(p.sound_between(9.95, 9.96))
        self.assertFalse(p.sound_between(10.5, 12.0))
        now[0] = 20.0
        streams[0].pull(10)                         # 何も鳴らしていない
        self.assertFalse(p.sound_between(10.5, 25.0))


if __name__ == "__main__":
    unittest.main()
