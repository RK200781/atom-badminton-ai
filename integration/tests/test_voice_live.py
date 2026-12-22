# -*- coding: utf-8 -*-
"""Gemini Live を基本にし、回線が悪いときは Whisper のスタート・ストップだけにする部分のテスト。

Gemini・VOICEVOX・スピーカー・StickS3 は使わない(すべて偽物)。
voice/link.py(切り替え)、voice/live.py(Gemini Live との接続)、voice/assistant.py(まとめ)、
voice/player.py(スピーカー)、voice/tts.py(VOICEVOX)、auto_main.py の --voice まわり。
"""

import asyncio
import io
import json
import queue
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock as umock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice import settings  # noqa: E402
from voice.assistant import SOURCE_GEMINI, SOURCE_WHISPER, VoiceAssistant, gemini_start_refusal  # noqa: E402
from voice.commands import NONE, START, STOP, CommandResult, classify  # noqa: E402
from voice.link import FALLBACK, ONLINE, LinkMonitor  # noqa: E402
from voice.live import (ACTIVE, CONNECTED, DISCONNECTED, HEARD, IDLE, INTERRUPTED, REPLY, STATE_IDLE,  # noqa: E402
                        STATE_NO_KEY, TURN_DONE,
                        TOOL, TOOL_MENU, TOOL_START, TOOL_STOP, TOOL_SUMMARY, GeminiLive, LiveEvent, LiveStatus, ToolCall, build_live_config)
from voice.llm import GeminiConfig, load_gemini_config  # noqa: E402
from voice.player import AudioPlayer, make_beeps, resample  # noqa: E402
from voice.records import EVENT_COLUMNS, EventLog, read_rows  # noqa: E402
from voice.tts import Announcer, Voicevox, read_wav_bytes  # noqa: E402

KEY = "AIzaTESTKEY-do-not-print-0123456789"


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ============================================================
# 切り替え(LinkMonitor)
# ============================================================

class LinkMonitorTest(unittest.TestCase):
    def online(self):
        m = LinkMonitor(no_reply_sec=10.0, recover_sec=10.0)
        m.start(0.0)
        c = m.on_connected(1.0)
        self.assertEqual((c.mode, c.announce), (ONLINE, ""))     # 初めてつながったときは知らせない
        return m

    def test_provisional_values(self):
        # 仮の値(GitHub issue #5 で実測してから決める)
        self.assertEqual(settings.LINK_NO_REPLY_SEC, 10.0)
        self.assertEqual(settings.LINK_RECOVER_STABLE_SEC, 10.0)

    def test_starts_in_fallback_until_connected(self):
        m = LinkMonitor()
        self.assertEqual(m.mode, FALLBACK)

    def test_disconnect_switches_at_once(self):
        m = self.online()
        c = m.on_disconnected(5.0, "ネットにつながらない")
        self.assertEqual((c.mode, c.announce), (FALLBACK, settings.ANNOUNCE_LOST))
        self.assertIsNone(m.on_disconnected(6.0, "まだ"))            # 2 回目は知らせない

    def test_planned_disconnect_does_not_switch(self):
        m = self.online()
        self.assertIsNone(m.on_disconnected(5.0, "GoAway", planned=True))
        self.assertEqual(m.mode, ONLINE)
        self.assertIsNone(m.on_connected(5.5))
        self.assertEqual(m.tick(20.0), [])

    def test_no_reply_after_10_seconds(self):
        m = self.online()
        m.on_user_speech(20.0, 21.0, "こんにちは")
        self.assertEqual(m.tick(30.9), [])
        [c] = m.tick(31.0)
        self.assertEqual((c.mode, c.announce, c.reconnect), (FALLBACK, settings.ANNOUNCE_LOST, True))
        # つなぎ直すまでは戻さない(今の接続のまま 10 秒たっていても)
        self.assertEqual(m.tick(31.1), [])
        m.on_disconnected(31.2, "返事が来ない")
        m.on_connected(32.0)
        self.assertEqual(m.tick(41.9), [])
        [c] = m.tick(42.0)
        self.assertEqual((c.mode, c.announce), (ONLINE, settings.ANNOUNCE_BACK))

    def test_heard_counts_as_answer_and_latency_measured(self):
        m = self.online()
        m.on_activity(20.5)                         # 話している間に聞き取りの文字起こしが届いた
        m.on_user_speech(20.0, 21.0, "こんにちは")
        m.on_activity(22.2, reply=True)            # 返事の声が届き始めた
        self.assertEqual(m.tick(40.0), [])
        self.assertAlmostEqual(m.last_reply_latency, 1.2)
        self.assertEqual(m.latency_count, 1)
        self.assertEqual(m.mode, ONLINE)

    def test_activity_before_speech_does_not_count(self):
        m = self.online()
        m.on_activity(10.0, reply=True)
        m.on_user_speech(20.0, 21.0, "こんにちは")
        self.assertEqual(m.tick(31.0)[0].mode, FALLBACK)

    def test_short_text_ignored(self):
        m = self.online()
        m.on_user_speech(20.0, 21.0, "あ")
        self.assertEqual(m.tick(40.0), [])

    def test_earliest_waiting_speech_decides(self):
        m = self.online()
        m.on_user_speech(20.0, 21.0, "一つ目")
        m.on_user_speech(25.0, 26.0, "二つ目")
        self.assertEqual(m.tick(31.0)[0].mode, FALLBACK)

    def test_recover_needs_stable_connection(self):
        m = self.online()
        m.on_disconnected(5.0, "x")
        m.on_connected(6.0)
        m.on_disconnected(10.0, "また切れた")
        m.on_connected(11.0)
        self.assertEqual(m.tick(20.9), [])
        self.assertEqual(m.tick(21.0)[0].announce, settings.ANNOUNCE_BACK)

    def test_never_connected_announced_once(self):
        m = LinkMonitor(no_reply_sec=10.0)
        m.start(0.0)
        self.assertEqual(m.tick(9.9), [])
        [c] = m.tick(10.0)
        self.assertEqual(c.announce, settings.ANNOUNCE_NO_CONNECT)
        self.assertEqual(m.tick(30.0), [])
        self.assertIsNone(m.on_disconnected(31.0, "x"))
        # 「つながりません」と知らせた後なので、つながっても安定するまで待ち、「戻りました」と知らせる
        self.assertIsNone(m.on_connected(40.0))
        self.assertEqual(m.mode, FALLBACK)
        [c] = m.tick(50.0)
        self.assertEqual((c.mode, c.announce), (ONLINE, settings.ANNOUNCE_BACK))

    def test_connected_in_time_is_quiet(self):
        m = LinkMonitor(no_reply_sec=10.0)
        m.start(0.0)
        c = m.on_connected(9.0)
        self.assertEqual((c.mode, c.announce), (ONLINE, ""))
        self.assertEqual(m.tick(30.0), [])

    def test_idle_is_quiet_and_resumes_quietly(self):
        m = self.online()
        self.assertIsNone(m.on_idle(100.0, "StickS3 の音声が届かない"))   # 自分から切った:知らせない
        self.assertEqual(m.mode, FALLBACK)                                  # Whisper のスタートも使えるように
        self.assertTrue(m.idle)
        self.assertEqual(m.tick(500.0), [])                                 # 待っている間は何も知らせない
        m.on_active(500.0)
        c = m.on_connected(501.0)
        self.assertEqual((c.mode, c.announce), (ONLINE, ""))                # 戻っても知らせない
        self.assertFalse(m.idle)

    def test_idle_at_startup_does_not_announce(self):
        m = LinkMonitor(no_reply_sec=10.0)
        m.start(0.0)
        m.on_idle(0.1, "StickS3 の音声が届かない")
        self.assertEqual(m.tick(100.0), [])

    def test_no_connection_after_audio_back_announced(self):
        m = self.online()
        m.on_idle(100.0, "x")
        m.on_active(200.0)
        self.assertEqual(m.tick(209.9), [])
        [c] = m.tick(210.0)
        self.assertEqual(c.announce, settings.ANNOUNCE_NO_CONNECT)
        self.assertEqual(m.tick(300.0), [])


class AnnouncementTextTest(unittest.TestCase):
    def test_announcements_are_not_commands(self):
        # スピーカーの知らせをラケットのマイクが拾っても、Whisper が命令と取り違えないこと
        for text in settings.ANNOUNCE_BEEPS:
            self.assertEqual(classify(text).kind, NONE, text)
            self.assertNotIn("スタート", text)
            self.assertNotIn("ストップ", text)

    def test_every_announcement_has_beeps(self):
        for text in (settings.ANNOUNCE_LOST, settings.ANNOUNCE_BACK, settings.ANNOUNCE_NO_CONNECT, settings.ANNOUNCE_USER):
            self.assertGreaterEqual(settings.ANNOUNCE_BEEPS[text], 1)
        self.assertNotEqual(settings.ANNOUNCE_BEEPS[settings.ANNOUNCE_LOST],
                            settings.ANNOUNCE_BEEPS[settings.ANNOUNCE_BACK])   # 切れた・戻ったを音で区別できる


# ============================================================
# Gemini Live(偽物の接続で)
# ============================================================

class FakeSession:
    def __init__(self):
        self.inbox = queue.Queue()      # テストから入れるメッセージ。Exception を入れると切れる
        self.audio = []
        self.tool_responses = []
        self.client_content = []
        self.texts = []
        self.order = []         # 送った順:("audio", bytes) / ("activity_start", None) / ("activity_end", None)

    async def send_realtime_input(self, audio=None, **kw):
        if audio is not None:
            self.audio.append(audio)
            self.order.append(("audio", audio["data"]))
        if "text" in kw:
            self.texts.append(kw["text"])
        for k in ("activity_start", "activity_end"):
            if k in kw:
                self.order.append((k, None))

    async def send_client_content(self, turns=None, turn_complete=False):
        self.client_content.append((turns, turn_complete))

    async def send_tool_response(self, function_responses):
        self.tool_responses.extend(function_responses)

    async def receive(self):
        while True:
            try:
                msg = self.inbox.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if isinstance(msg, BaseException):
                raise msg
            yield msg
            sc = getattr(msg, "server_content", None)
            if sc is not None and getattr(sc, "turn_complete", False):
                return


class FakeConnect:
    def __init__(self, fail_first=0):
        self.sessions = []
        self.configs = []
        self.fail_first = fail_first

    def __call__(self, cfg, config):
        self.configs.append(config)
        outer = self

        class CM:
            async def __aenter__(self):
                if outer.fail_first > 0:
                    outer.fail_first -= 1
                    raise ConnectionError(f"つながらない key={KEY}")
                s = FakeSession()
                outer.sessions.append(s)
                return s

            async def __aexit__(self, *a):
                return False
        return CM()


def msg(**kw):
    base = dict(server_content=None, tool_call=None, go_away=None, session_resumption_update=None)
    base.update(kw)
    return SimpleNamespace(**base)


def content(**kw):
    base = dict(input_transcription=None, output_transcription=None, model_turn=None, interrupted=False,
                turn_complete=False)
    base.update(kw)
    return SimpleNamespace(**base)


class GeminiLiveTest(unittest.TestCase):
    def make(self, fail_first=0, idle_sec=None, resume_sec=0.2, keepalive_sec=None):
        self.connect = FakeConnect(fail_first)
        self.audio_out = []
        self.interrupted = []
        live = GeminiLive(GeminiConfig(api_key=KEY, live_model="test-live"), connect=self.connect,
                          on_audio_out=lambda d, r: self.audio_out.append((d, r)),
                          on_interrupted=lambda: self.interrupted.append(1), retry_sec=(0.05,),
                          idle_sec=idle_sec, resume_sec=resume_sec, keepalive_sec=keepalive_sec)
        live.start()
        self.addCleanup(live.stop)
        self.events = []
        return live

    def wait_event(self, live, kind, timeout=5.0):
        def found():
            self.events.extend(live.events())
            return any(e.kind == kind for e in self.events)
        self.assertTrue(wait_for(found, timeout), f"{kind} が来ない: {[e.kind for e in self.events]}")
        ev = next(e for e in self.events if e.kind == kind)
        self.events.remove(ev)
        return ev

    def test_config(self):
        c = build_live_config()
        names = [f["name"] for f in c["tools"][0]["function_declarations"]]
        self.assertEqual(names, [TOOL_START, TOOL_STOP, TOOL_MENU, TOOL_SUMMARY, "accept_menu", "cancel_menu", "set_mode"])
        self.assertEqual(c["response_modalities"], ["AUDIO"])
        self.assertIn("sliding_window", c["context_window_compression"])
        self.assertEqual(c["session_resumption"], {})
        self.assertEqual(build_live_config("H1")["session_resumption"], {"handle": "H1"})
        self.assertNotIn("speech_config", build_live_config(language="", voice=""))

    def test_send_event_as_client_content(self):
        idle = GeminiLive(GeminiConfig(api_key=KEY, live_model="test-live"), connect=FakeConnect())
        self.assertFalse(idle.connected)
        self.assertFalse(idle.send_event("[システム通知] x"))        # つながっていなければ送らない(後からも送らない)
        live = self.make()
        self.wait_event(live, CONNECTED)
        self.assertTrue(live.connected)
        self.assertTrue(live.send_event("[システム通知] 結果=打ち返し成功"))
        s = self.connect.sessions[-1]
        self.assertTrue(wait_for(lambda: s.client_content))
        turns, complete = s.client_content[0]
        self.assertEqual(turns, [{"role": "user", "parts": [{"text": "[システム通知] 結果=打ち返し成功"}]}])
        self.assertTrue(complete)
        self.assertEqual(s.texts, [])
        self.assertFalse(live.speaking)

    def test_menu_tool_args_and_context_only_event(self):
        """段階6:propose_menu の引数を受け取る。集計は返事をさせずに材料として送る(turn_complete=False)。"""
        live = self.make()
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[-1]
        self.assertTrue(live.send_event("[システム通知] 練習の集計 発射=3", reply=False))
        self.assertTrue(wait_for(lambda: s.client_content))
        self.assertFalse(s.client_content[0][1])
        args = {"sets": [{"arc": "drive", "shots": 10, "interval_sec": 7, "rest_sec": 60}]}
        s.inbox.put(msg(tool_call=SimpleNamespace(function_calls=[SimpleNamespace(id="m1", name=TOOL_MENU,
                                                                                  args=args)])))
        call = self.wait_event(live, TOOL).call
        self.assertEqual((call.kind, call.args), ("menu", args))
        names = [f["name"] for f in build_live_config()["tools"][0]["function_declarations"]]
        self.assertIn(TOOL_MENU, names)

    def test_send_event_realtime_method(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        with umock.patch.object(settings, "GEMINI_NOTICE_METHOD", "realtime"):
            self.assertTrue(live.send_event("[システム通知] y"))
        s = self.connect.sessions[-1]
        self.assertTrue(wait_for(lambda: s.texts))
        self.assertEqual(s.texts, ["[システム通知] y"])

    def test_no_key_does_nothing(self):
        live = GeminiLive(GeminiConfig(api_key=""), connect=FakeConnect())
        live.start()
        live.feed_audio(np.zeros(320, np.int16))
        self.assertEqual(live.status().state, STATE_NO_KEY)
        self.assertEqual(list(live.events()), [])
        live.stop()

    def test_audio_tool_call_and_result(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[0]
        live.feed_audio(np.arange(320, dtype=np.int16))
        self.assertTrue(wait_for(lambda: s.audio))
        self.assertEqual(s.audio[0]["mime_type"], "audio/pcm;rate=16000")
        self.assertEqual(s.audio[0]["data"][:4], np.arange(2, dtype="<i2").tobytes())
        s.inbox.put(msg(server_content=content(input_transcription=SimpleNamespace(text="始めて"))))
        self.assertEqual(self.wait_event(live, HEARD).text, "始めて")
        s.inbox.put(msg(tool_call=SimpleNamespace(function_calls=[SimpleNamespace(id="c1", name=TOOL_START,
                                                                                  args={})])))
        call = self.wait_event(live, TOOL).call
        self.assertEqual((call.call_id, call.kind), ("c1", "start"))
        self.assertTrue(live.send_tool_result(call, True, "始めました"))
        self.assertTrue(wait_for(lambda: s.tool_responses))
        r = s.tool_responses[0]
        self.assertEqual((r["id"], r["name"], r["response"]["accepted"]), ("c1", TOOL_START, True))
        audio = msg(server_content=content(model_turn=SimpleNamespace(parts=[
            SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x00" * 10))])))
        s.inbox.put(audio)
        s.inbox.put(audio)
        self.assertEqual(self.wait_event(live, REPLY).text, "")
        self.assertTrue(wait_for(lambda: len(self.audio_out) == 2))
        self.assertEqual(self.audio_out[0][1], 24000)
        s.inbox.put(msg(server_content=content(interrupted=True, turn_complete=True)))
        self.assertTrue(wait_for(lambda: self.interrupted))
        self.assertTrue(live.status().audio_sent >= 1)

    def test_go_away_reconnects_with_handle_without_switching(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[0]
        s.inbox.put(msg(session_resumption_update=SimpleNamespace(resumable=True, new_handle="H42")))
        s.inbox.put(msg(go_away=SimpleNamespace(time_left="5s")))
        ev = self.wait_event(live, DISCONNECTED)
        self.assertTrue(ev.planned)
        self.wait_event(live, CONNECTED)
        self.assertEqual(self.connect.configs[-1]["session_resumption"], {"handle": "H42"})

    def test_error_reconnects_and_old_call_not_answered(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[0]
        s.inbox.put(msg(tool_call=SimpleNamespace(function_calls=[SimpleNamespace(id="c1", name=TOOL_STOP)])))
        call = self.wait_event(live, TOOL).call
        s.inbox.put(ConnectionError("切れた"))
        ev = self.wait_event(live, DISCONNECTED)
        self.assertFalse(ev.planned)
        self.assertIn("切れた", ev.text)
        self.wait_event(live, CONNECTED)
        self.assertFalse(live.send_tool_result(call, True, "止めました"))   # 前の接続の呼び出しには返さない

    def test_already_connected_drops_handle(self):
        """続きの番号でつなぎ直したら「前の接続がまだある」と断られた:次は続きを使わずに新しく始める。"""
        live = self.make()
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[0]
        s.inbox.put(msg(session_resumption_update=SimpleNamespace(resumable=True, new_handle="H7")))
        self.assertTrue(wait_for(lambda: live._handle == "H7"))
        s.inbox.put(RuntimeError("1008 None. BidiGenerateContent session is already connected to an existing client"))
        self.wait_event(live, DISCONNECTED)
        self.wait_event(live, CONNECTED)
        self.assertEqual(self.connect.configs[-1]["session_resumption"], {})

    def test_connect_failure_retries_and_hides_key(self):
        live = self.make(fail_first=2)
        ev = self.wait_event(live, DISCONNECTED)
        self.assertNotIn(KEY, ev.text)
        self.assertIn("***", ev.text)
        self.wait_event(live, CONNECTED)
        self.assertEqual(live.status().connections, 1)
        self.assertNotIn(KEY, repr(live.status()) + repr(live.cfg))

    def test_reconnect_on_request(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        live.reconnect("返事が来ない")
        ev = self.wait_event(live, DISCONNECTED)
        self.assertEqual(ev.text, "返事が来ない")
        self.wait_event(live, CONNECTED)
        self.assertEqual(len(self.connect.sessions), 2)

    def test_new_conversation_drops_handle(self):
        live = self.make()
        self.wait_event(live, CONNECTED)
        self.connect.sessions[0].inbox.put(
            msg(session_resumption_update=SimpleNamespace(resumable=True, new_handle="OLD")))
        end = time.monotonic() + 3
        while live._handle != "OLD" and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(live._handle, "OLD")
        live.new_conversation("切り替え")
        self.assertTrue(self.wait_event(live, DISCONNECTED).planned)    # 「接続が切れました」と言わない
        self.wait_event(live, CONNECTED)
        self.assertEqual(self.connect.configs[-1]["session_resumption"], {})

    def test_keepalive_sends_silence_while_sticks3_is_quiet(self):
        """StickS3 の音声が途切れても切らず、PC が無音を送ってつながりを保つ。音声が戻ったらそれを送る。"""
        live = self.make(keepalive_sec=0.3)
        self.wait_event(live, CONNECTED)
        s = self.connect.sessions[0]
        self.assertTrue(wait_for(lambda: len(s.audio) >= 3))           # 音声が一度も来ていなくても送る
        self.assertTrue(all(set(a["data"]) == {0} for a in s.audio))
        n = len(s.audio)
        for _ in range(10):
            live.feed_audio(np.full(320, 7, np.int16))
            time.sleep(0.02)
        self.assertTrue(wait_for(lambda: any(set(a["data"]) != {0} for a in s.audio[n:])))
        self.assertEqual(len(self.connect.sessions), 1)

    def test_waits_for_audio_and_drops_when_audio_stops(self):
        live = self.make(idle_sec=0.4, resume_sec=0.2)
        self.assertIn("届かない", self.wait_event(live, IDLE).text)       # 音声が来るまで、つながない
        time.sleep(0.3)
        self.assertEqual(self.connect.sessions, [])
        self.assertEqual(live.status().state, STATE_IDLE)
        self.assertFalse(live.sending)
        stop_feed = []

        def feeder():
            while not stop_feed:
                live.feed_audio(np.zeros(320, np.int16))
                time.sleep(0.02)
        import threading
        t = threading.Thread(target=feeder, daemon=True)
        t.start()
        self.wait_event(live, ACTIVE)
        self.wait_event(live, CONNECTED)
        self.assertTrue(live.sending)
        time.sleep(0.6)                                     # 音声が届いている間は切らない
        self.assertEqual(len(self.connect.sessions), 1)
        stop_feed.append(1)
        t.join()
        self.wait_event(live, IDLE)                         # 止まったら自分から切る(DISCONNECTED は出さない)
        self.assertFalse(any(e.kind == DISCONNECTED for e in self.events))
        self.assertFalse(live.sending)
        live.feed_audio(np.zeros(320, np.int16))
        self.wait_event(live, CONNECTED)                    # 戻ったら、つなぎ直す
        self.assertEqual(len(self.connect.sessions), 2)

    def test_live_model_from_dotenv(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text(f"GEMINI_API_KEY={KEY}\nGEMINI_LIVE_MODEL=my-live\n", encoding="utf-8")
            cfg = load_gemini_config(env, environ={})
            self.assertEqual(cfg.live_model, "my-live")
            env.write_text(f"GEMINI_API_KEY={KEY}\n", encoding="utf-8")
            self.assertEqual(load_gemini_config(env, environ={}).live_model, settings.GEMINI_LIVE_DEFAULT_MODEL)


# ============================================================
# まとめ(VoiceAssistant)
# ============================================================

class FakePipeline:
    def __init__(self):
        self.pending = []
        self.voice_time = None
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def results(self):
        items, self.pending = self.pending, []
        yield from items

    def last_voice_time(self):
        return self.voice_time


class FakeLive:
    def __init__(self, has_key=True):
        self.cfg = GeminiConfig(api_key=KEY if has_key else "")
        self.queue = []
        self.results = []
        self.reconnects = []
        self.started = False
        self.sending = False
        self.connected = True
        self.speaking = False
        self.events_sent = []

    def start(self):
        self.started = True

    def send_event(self, text, reply=True):
        if not self.connected:
            return False
        self.events_sent.append(text)
        return True

    def stop(self):
        pass

    def events(self):
        items, self.queue = self.queue, []
        yield from items

    def send_tool_result(self, call, accepted, detail):
        self.results.append((call.call_id, accepted, detail))
        return True

    def reconnect(self, reason):
        self.reconnects.append(reason)

    def status(self):
        return LiveStatus(state="接続済み", model="m")


class FakeAnnouncer:
    def __init__(self):
        self.said = []
        self.prepared = []
        self.error = ""

    def prepare(self, texts):
        self.prepared = list(texts)

    def say(self, text):
        self.said.append(text)


class FakePlayer:
    def __init__(self):
        self.cleared = 0
        self.error = ""
        self.last_sound_time = None
        self.beeps = []

    def beep(self, count):
        self.beeps.append(count)

    def start(self):
        return True

    def stop(self):
        pass

    def clear(self):
        self.cleared += 1


def whisper(kind, text=None, end=10.0, sec=1.0, dropped=""):
    text = text or {START: "スタート", STOP: "ストップ", NONE: "ナイスショット"}[kind]
    u = SimpleNamespace(speech_end_time=end, speech_sec=sec)
    return SimpleNamespace(command=CommandResult(kind), text=text, latency_sec=0.8, dropped_reason=dropped,
                           dropped=bool(dropped), utterance=u)


class VoiceAssistantTest(unittest.TestCase):
    def make(self, has_key=True):
        self.now = 0.0
        self.pipeline, self.live = FakePipeline(), FakeLive(has_key)
        self.announcer, self.player = FakeAnnouncer(), FakePlayer()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = EventLog(Path(self.tmp.name), "t")
        self.addCleanup(self.log.close)
        a = VoiceAssistant(self.pipeline, live=self.live, monitor=LinkMonitor(10.0, 10.0),
                           announcer=self.announcer, player=self.player, event_log=self.log,
                           clock=lambda: self.now)
        a.start()
        return a

    def event(self, kind, **kw):
        self.live.queue.append(LiveEvent(kind=kind, time=self.now, **kw))

    def connect(self, a):
        self.event(CONNECTED)
        self.assertEqual(a.poll(), [])
        self.assertEqual(a.mode, ONLINE)

    # ---- 段階4:装置からの知らせ ----

    def test_notice_only_start_is_refused(self):
        """知らせだけで start_launcher が来ても始めない(選手の声を聞き取っていない)。"""
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.pipeline.voice_time = 49.5          # マイクには音があった(打球音など)が、言葉は聞き取れていない
        self.assertTrue(a.send_notice("[システム通知] 結果=打ち返し成功", self.now))
        self.assertEqual(self.live.events_sent, ["[システム通知] 結果=打ち返し成功"])
        self.event(TOOL, call=ToolCall("n1", TOOL_START, "start", self.now, 1))
        self.assertEqual(a.poll(), [])
        cid, accepted, detail = self.live.results[-1]
        self.assertFalse(accepted)
        self.assertIn("知らせへの返事の途中", detail)

    def test_start_during_notice_reply_refused_even_after_heard(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.pipeline.voice_time = 49.5
        self.event(HEARD, text="始めて")
        a.poll()
        a.send_notice("[システム通知] 結果=空振り", self.now)
        self.event(TOOL, call=ToolCall("n2", TOOL_START, "start", self.now, 1))
        self.assertEqual(a.poll(), [])
        self.assertFalse(self.live.results[-1][1])

    def test_start_after_player_speech_accepted(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        a.send_notice("[システム通知] 結果=打ち返し成功", self.now)
        self.event(REPLY)
        self.event(TURN_DONE)
        a.poll()
        self.now = 52.0
        [item] = self.start_call(a, 51.6, "s9")
        self.assertEqual(item.command.command.kind, START)

    def test_start_needs_recent_heard_text(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.event(HEARD, text="始めて")
        a.poll()
        self.now = 50.0 + settings.GEMINI_START_HEARD_SEC + 1.0
        self.pipeline.voice_time = self.now - 0.5
        self.event(TOOL, call=ToolCall("s3", TOOL_START, "start", self.now, 1))
        self.assertEqual(a.poll(), [])
        self.assertIn("聞き取っていない", self.live.results[-1][2])

    def test_stop_always_accepted_during_notice(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        a.send_notice("[システム通知] シャトル切れ=補充が必要", self.now)
        self.event(TOOL, call=ToolCall("t1", TOOL_STOP, "stop", self.now, 1))
        [item] = a.poll()
        self.assertEqual(item.command.command.kind, STOP)

    def test_notice_latency_kept_apart_from_reply_latency(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        a.send_notice("[システム通知] 結果=打ち返し成功", self.now)
        self.now = 51.2
        self.event(REPLY)
        self.event(REPLY, text="ナイス!")
        self.event(TURN_DONE)
        a.poll()
        self.assertAlmostEqual(a.status().last_notice_latency, 1.2)
        self.assertEqual(len(a.notice_latencies), 1)
        self.assertAlmostEqual(a.notice_latencies[0], 1.2)
        self.assertEqual(list(a.monitor.latencies), [])     # 選手への返事の秒数には混ぜない

    def test_interruptions_counted(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.event(REPLY)
        self.event(INTERRUPTED)              # 言葉は聞き取れていない → 物音で止まった
        a.poll()
        self.now = 60.0
        self.event(HEARD, text="ちょっと待って")
        self.event(REPLY)
        self.event(INTERRUPTED)
        a.poll()
        st = a.status()
        self.assertEqual((st.interruptions, st.noise_interruptions), (2, 1))

    def test_can_notify(self):
        a = self.make()
        self.assertFalse(a.can_notify(0.0))          # まだつながっていない
        self.connect(a)
        self.now = 50.0
        self.pipeline.voice_time = 49.8
        self.assertFalse(a.can_notify(self.now, 1.0))     # 選手が話し終わった直後
        self.pipeline.voice_time = 40.0
        self.assertTrue(a.can_notify(self.now, 1.0))
        self.live.speaking = True
        self.assertFalse(a.can_notify(self.now, 1.0))     # Gemini が話している
        self.live.speaking = False
        a.send_notice("[システム通知] x", self.now)
        self.assertFalse(a.can_notify(self.now, 1.0))     # 知らせへの返事を待っている
        self.event(TURN_DONE)
        a.poll()
        self.assertTrue(a.can_notify(self.now, 1.0))
        self.live.connected = False
        self.assertFalse(a.send_notice("[システム通知] y", self.now))
        self.assertFalse(a.can_notify(self.now, 1.0))

    def test_menu_call_goes_to_main_loop_not_launcher(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        c = ToolCall("m1", TOOL_MENU, "menu", self.now, 1, {"sets": []})
        self.event(TOOL, call=c)
        [item] = a.poll()
        self.assertIs(item.menu_call, c)
        self.assertIsNone(item.command)                      # 発射機の指示にはならない
        self.assertEqual(self.live.results, [])              # 結果は検査してから返す
        self.assertTrue(a.answer_tool(c, False, "範囲の外"))
        self.assertEqual(self.live.results[-1], ("m1", False, "範囲の外"))

    def test_summary_call_goes_to_main_loop_and_reply_kept(self):
        """get_practice_summary は発射機を動かさず、結果を返した後の返事をアドバイスとして受け取れる。"""
        a = self.make()
        self.connect(a)
        self.now = 50.0
        c = ToolCall("s1", TOOL_SUMMARY, "summary", self.now, 1)
        self.event(TOOL, call=c)
        [item] = a.poll()
        self.assertIs(item.summary_call, c)
        self.assertIsNone(item.command)
        self.assertIsNone(item.menu_call)
        self.assertEqual(self.live.results, [])
        self.assertTrue(a.answer_tool(c, True, "練習の集計 発射=3", tag="アドバイス"))
        self.assertEqual(self.live.results[-1], ("s1", True, "練習の集計 発射=3"))
        self.event(REPLY)
        self.event(REPLY, text="よく振れていました。")
        self.event(TURN_DONE)
        a.poll()
        self.assertEqual(a.take_notice_replies(), [("アドバイス", "よく振れていました。")])
        self.event(REPLY, text="次の返事")                     # 次の返事はもう残さない
        self.event(TURN_DONE)
        a.poll()
        self.assertEqual(a.take_notice_replies(), [])

    def test_prompt_tells_when_to_get_summary(self):
        for name in (TOOL_SUMMARY, "accept_menu", "cancel_menu", "set_mode"):
            self.assertIn(name, settings.GEMINI_LIVE_SYSTEM_PROMPT)

    def test_menu_accept_and_cancel_go_to_main_loop(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        for name, kind in (("accept_menu", "menu_accept"), ("cancel_menu", "menu_cancel")):
            c = ToolCall("x", name, kind, self.now, 1)
            self.event(TOOL, call=c)
            [item] = a.poll()
            self.assertIs(item.menu_call, c)
            self.assertIsNone(item.command)                  # 発射機の指示にはならない
        self.assertEqual(self.live.results, [])

    def test_tagged_notice_reply_kept(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.assertTrue(a.send_notice("[システム通知] 練習の集計 発射=3", self.now, reply=False))
        self.assertTrue(a.can_notify(self.now, 0.0))          # 材料だけなら、返事を待たない
        a.send_notice("[システム通知] 練習の終わり", self.now, tag="アドバイス")
        self.event(REPLY)
        self.event(REPLY, text="よく振れていました。")
        self.event(TURN_DONE)
        a.poll()
        self.assertEqual(a.take_notice_replies(), [("アドバイス", "よく振れていました。")])
        self.assertEqual(a.take_notice_replies(), [])

    def test_no_gemini_no_notice(self):
        a = self.make(has_key=False)
        self.assertFalse(a.can_notify(0.0))
        self.assertFalse(a.send_notice("[システム通知] x", 0.0))
        self.assertEqual(self.live.events_sent, [])

    def test_online_start_left_to_gemini_but_stop_always_whisper(self):
        a = self.make()
        self.connect(a)
        self.pipeline.pending = [whisper(START), whisper(STOP), whisper(NONE)]
        items = a.poll()
        self.assertEqual(len(items), 3)
        self.assertIsNone(items[0].command)
        self.assertIn("Gemini に任せます", items[0].note)
        self.assertEqual((items[1].command.command.kind, items[1].command.source), (STOP, SOURCE_WHISPER))
        self.assertIsNone(items[2].command)
        self.assertTrue(all(i.whisper is not None for i in items))

    def test_fallback_allows_whisper_start(self):
        a = self.make()                         # まだつながっていない = 安全策
        self.pipeline.pending = [whisper(START)]
        [item] = a.poll()
        self.assertEqual((item.command.command.kind, item.command.source), (START, SOURCE_WHISPER))

    def test_no_key_is_whisper_only(self):
        a = self.make(has_key=False)
        self.assertFalse(self.live.started)
        self.assertEqual(self.announcer.prepared, [])
        self.pipeline.pending = [whisper(START)]
        self.assertEqual(a.poll()[0].command.command.kind, START)
        self.assertIsNone(a.status().live)

    def test_gemini_tool_call_becomes_command_and_result_returned(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.pipeline.voice_time = 49.2
        self.event(HEARD, text="始めて")
        call = ToolCall("c1", TOOL_START, "start", 50.0, 1)
        self.event(TOOL, call=call)
        [item] = a.poll()
        cmd = item.command
        self.assertEqual((cmd.command.kind, cmd.source, cmd.text), (START, SOURCE_GEMINI, "始めて"))
        self.assertAlmostEqual(cmd.latency_sec, 0.8)
        self.assertFalse(cmd.dropped)
        a.report(cmd, SimpleNamespace(accepted=False, detail="カメラが使えないので、自動で狙えない"))
        self.assertEqual(self.live.results, [("c1", False, "カメラが使えないので、自動で狙えない")])

    def test_mode_by_whisper_works_online_and_announces(self):
        a = self.make()
        self.connect(a)
        self.pipeline.pending = [whisper("normal", "通常モード")]
        [item] = a.poll()
        self.assertEqual((item.command.command.kind, item.command.source), ("normal", SOURCE_WHISPER))
        a.report(item.command, SimpleNamespace(accepted=False, detail="x"))
        self.assertEqual(self.announcer.said, [])
        a.report(item.command, SimpleNamespace(accepted=True, detail="x"))
        self.assertEqual(self.announcer.said, [settings.ANNOUNCE_NORMAL])
        self.player.sound_between = lambda t0, t1: True      # スピーカーの声をマイクが拾ったもの
        self.pipeline.pending = [whisper("normal", "通常モード"), whisper(STOP)]
        items = a.poll()
        self.assertIsNone(items[0].command)
        self.assertEqual(items[1].command.command.kind, STOP)

    def mode_call(self, a, args):
        self.event(TOOL, call=ToolCall("m1", "set_mode", "mode", self.now, 1, args))
        return a.poll()

    def test_mode_by_gemini(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.assertEqual(self.mode_call(a, {"mode": "normal"}), [])      # 選手の声がない
        self.assertIn("切り替えません", self.live.results[-1][2])
        self.pipeline.voice_time = 49.5
        self.event(HEARD, text="通常モードにして")
        [item] = self.mode_call(a, {"mode": "normal"})
        self.assertEqual((item.command.command.kind, item.command.source), ("normal", SOURCE_GEMINI))
        a.report(item.command, SimpleNamespace(accepted=True, detail="通常モードにしました"))
        self.assertEqual(self.live.results[-1], ("m1", True, "通常モードにしました"))
        self.assertEqual(self.announcer.said, [])                        # Gemini が答えるので重ねて言わない
        for args in (None, {"mode": "start"}):
            self.assertEqual(self.mode_call(a, args), [])
            self.assertFalse(self.live.results[-1][1])
        a.send_notice("[システム通知] x", self.now)
        self.assertEqual(self.mode_call(a, {"mode": "normal"}), [])      # 知らせをきっかけには切り替えない

    def start_call(self, a, voice_time, cid="s1", heard="始めて"):
        self.pipeline.voice_time = voice_time
        if heard:
            self.event(HEARD, text=heard)
        self.event(TOOL, call=ToolCall(cid, TOOL_START, "start", self.now, 1))
        return a.poll()

    def test_gemini_start_without_player_voice_refused(self):
        # プログラムから送った文などで Gemini が start_launcher を呼んでも、選手の声がなければ始めない
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.assertEqual(self.start_call(a, None), [])
        self.assertEqual(self.live.results[0][:2], ("s1", False))
        self.assertIn("声を聞いていない", self.live.results[0][2])
        self.assertIn("受け付けなかった", a.status().last_note)

    def test_gemini_start_with_old_voice_refused(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.assertEqual(self.start_call(a, 46.9), [])
        self.assertIn("秒たっている", self.live.results[0][2])

    def test_gemini_start_overlapping_speaker_refused(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.player.last_sound_time = 49.5          # マイクの声は、スピーカーが鳴っていた時のもの
        self.assertEqual(self.start_call(a, 49.6), [])
        self.assertIn("スピーカー", self.live.results[0][2])
        self.player.last_sound_time = 48.0          # スピーカーが鳴り終わってから話した
        [item] = self.start_call(a, 49.0, "s2")
        self.assertEqual(item.command.command.kind, START)

    def test_gemini_stop_always_accepted(self):
        a = self.make()
        self.connect(a)
        self.now = 50.0
        self.pipeline.voice_time = None
        self.event(TOOL, call=ToolCall("t1", TOOL_STOP, "stop", 50.0, 1))
        [item] = a.poll()
        self.assertEqual((item.command.command.kind, item.command.source), (STOP, SOURCE_GEMINI))
        self.assertEqual(self.live.results, [])

    def test_refusal_rules(self):
        self.assertTrue(gemini_start_refusal(None, None, 10.0, 3.0))
        self.assertEqual(gemini_start_refusal(9.0, None, 10.0, 3.0), "")
        self.assertTrue(gemini_start_refusal(6.9, None, 10.0, 3.0))
        self.assertTrue(gemini_start_refusal(9.0, 8.8, 10.0, 3.0))
        self.assertEqual(gemini_start_refusal(9.0, 8.0, 10.0, 3.0), "")

    def test_idle_events_do_not_announce(self):
        a = self.make()
        self.connect(a)
        self.now = 100.0
        self.event(IDLE, text="StickS3 の音声が届かない")
        a.poll()
        self.assertEqual(a.mode, FALLBACK)
        self.now = 400.0
        a.poll()
        self.event(ACTIVE)
        self.event(CONNECTED)
        a.poll()
        self.assertEqual(a.mode, ONLINE)
        self.assertEqual(self.announcer.said, [])
        self.assertIn("音声待ち", [r["種類"] for r in read_rows(self.log.path)])

    def test_sending_status(self):
        a = self.make()
        self.live.sending = True
        st = a.status()
        self.assertTrue(st.sending)
        self.assertEqual(st.sending_label, "声を Google に送信中")
        self.live.sending = False
        self.assertEqual(a.status().sending_label, "声は送っていません")
        b = self.make(has_key=False)
        self.assertEqual(b.status().sending_label, "声は外部に送っていません")

    def test_unknown_tool_answered_without_command(self):
        a = self.make()
        self.connect(a)
        self.event(TOOL, call=ToolCall("c2", "fly_away", "", 0.0, 1))
        self.assertEqual(a.poll(), [])
        self.assertEqual(self.live.results[0][:2], ("c2", False))

    def test_disconnect_announces_and_recovers(self):
        a = self.make()
        self.connect(a)
        self.now = 5.0
        self.event(DISCONNECTED, text="切れた")
        a.poll()
        self.assertEqual(a.mode, FALLBACK)
        self.assertEqual(self.announcer.said, [settings.ANNOUNCE_LOST])
        self.assertEqual(self.player.cleared, 1)
        self.pipeline.pending = [whisper(START, end=5.5)]
        self.assertEqual(a.poll()[0].command.command.kind, START)     # 安全策ではスタートも Whisper で
        self.now = 6.0
        self.event(CONNECTED)
        a.poll()
        self.now = 16.0
        a.poll()
        self.assertEqual(a.mode, ONLINE)
        self.assertEqual(self.announcer.said, [settings.ANNOUNCE_LOST, settings.ANNOUNCE_BACK])
        kinds = [r["種類"] for r in read_rows(self.log.path)]
        self.assertIn("切り替え", kinds)
        self.assertEqual(list(read_rows(self.log.path)[0].keys()), EVENT_COLUMNS)

    def test_no_reply_reconnects(self):
        a = self.make()
        self.connect(a)
        self.now = 21.0
        self.pipeline.pending = [whisper(NONE, end=21.0)]
        a.poll()
        self.now = 30.9
        a.poll()
        self.assertEqual(a.mode, ONLINE)
        self.now = 31.0
        a.poll()
        self.assertEqual(a.mode, FALLBACK)
        self.assertEqual(len(self.live.reconnects), 1)
        self.assertEqual(self.announcer.said, [settings.ANNOUNCE_LOST])

    def test_reply_latency_logged(self):
        a = self.make()
        self.connect(a)
        self.now = 21.5
        self.event(REPLY)
        self.pipeline.pending = [whisper(NONE, end=21.0)]
        a.poll()
        rows = [r for r in read_rows(self.log.path) if r["種類"] == "返事まで"]
        self.assertEqual(rows[0]["返事まで_秒"], "0.500")
        self.assertAlmostEqual(a.status().last_reply_latency, 0.5)


# ============================================================
# スピーカーと VOICEVOX
# ============================================================

class FakeStream:
    def __init__(self, rate, device, callback):
        self.callback = callback
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        pass

    def pull(self, frames):
        out = np.full((frames, 1), 7, np.int16)
        self.callback(out, frames, None, None)
        return out.reshape(-1)


class PlayerTest(unittest.TestCase):
    def test_plays_in_order_and_clears(self):
        streams = []
        p = AudioPlayer(rate=24000, stream_factory=lambda r, d, cb: streams.append(FakeStream(r, d, cb)) or streams[-1])
        self.assertTrue(p.start())
        p.play_pcm16(np.array([1, 2, 3], "<i2").tobytes(), 24000)
        p.play(np.array([4, 5], np.int16), 24000)
        self.assertEqual(list(streams[0].pull(4)), [1, 2, 3, 4])
        self.assertEqual(list(streams[0].pull(3)), [5, 0, 0])
        self.assertFalse(p.playing)
        p.play(np.ones(10, np.int16), 24000)
        p.clear()
        self.assertEqual(list(streams[0].pull(2)), [0, 0])

    def test_beep_and_last_sound_time(self):
        streams = []
        now = [5.0]
        p = AudioPlayer(rate=24000, clock=lambda: now[0],
                        stream_factory=lambda r, d, cb: streams.append(FakeStream(r, d, cb)) or streams[-1])
        p.start()
        self.assertIsNone(p.last_sound_time)
        streams[0].pull(10)
        self.assertIsNone(p.last_sound_time)        # 何も鳴らしていなければ記録しない
        p.beep(2)
        expected = make_beeps(2, 24000)
        out = streams[0].pull(expected.size)
        self.assertEqual(list(out), list(expected))
        self.assertEqual(p.last_sound_time, 5.0)

    def test_make_beeps(self):
        one, two = make_beeps(1, 24000), make_beeps(2, 24000)
        self.assertEqual(one.size, int(24000 * settings.BEEP_SEC))
        self.assertEqual(two.size, 2 * one.size + int(24000 * settings.BEEP_GAP_SEC))
        self.assertGreater(np.abs(one).max(), 1000)
        self.assertEqual(make_beeps(0, 24000).size, 0)

    def test_resample(self):
        self.assertEqual(resample(np.zeros(160, np.int16), 16000, 24000).size, 240)

    def test_no_speaker_does_not_raise(self):
        def broken(*a):
            raise OSError("PortAudio library not found")
        p = AudioPlayer(stream_factory=broken)
        with self.assertLogs("voice.player", level="ERROR"):
            self.assertFalse(p.start())
        self.assertIn("スピーカー", p.error)
        p.play(np.ones(10, np.int16), 24000)


def wav_bytes(samples, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, "<i2").tobytes())
    return buf.getvalue()


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class VoicevoxTest(unittest.TestCase):
    def test_synthesize(self):
        requests = []

        def opener(req, timeout):
            requests.append(req)
            if "/audio_query" in req.full_url:
                return FakeResponse(json.dumps({"accent_phrases": []}).encode())
            return FakeResponse(wav_bytes([1, 2, 3]))
        samples, rate = Voicevox(url="http://127.0.0.1:50021", speaker=3, opener=opener).synthesize("接続が戻りました。")
        self.assertEqual((list(samples), rate), ([1, 2, 3], 24000))
        self.assertIn("speaker=3", requests[0].full_url)
        self.assertTrue(requests[0].full_url.startswith("http://127.0.0.1:50021/audio_query?"))
        self.assertEqual(json.loads(requests[1].data), {"accent_phrases": []})

    def test_read_wav_stereo(self):
        data = wav_bytes([10, 20, 30, 40])
        samples, rate = read_wav_bytes(data)
        self.assertEqual(rate, 24000)

    def test_announcer_caches_and_survives_missing_voicevox(self):
        played = []
        beeps = []
        player = SimpleNamespace(play=lambda s, r: played.append((list(s), r)), beep=beeps.append)
        calls = []

        class TTS:
            url = "x"

            def synthesize(self, text):
                calls.append(text)
                if text == "だめ":
                    raise ConnectionRefusedError("起動していない")
                return np.array([1, 2], np.int16), 24000
        a = Announcer(TTS(), player)
        a._prepare(["接続が切れました。"])
        a._say("接続が切れました。")
        self.assertEqual(calls, ["接続が切れました。"])                  # 作ってあれば作り直さない
        self.assertEqual(played, [([1, 2], 24000)])
        with self.assertLogs("voice.tts", level="WARNING"):
            a._say("だめ")
        self.assertIn("VOICEVOX", a.error)
        self.assertEqual(len(played), 1)
        self.assertEqual(beeps, [1])                 # VOICEVOX が使えないときは通知音

    def test_announcer_without_voicevox_beeps(self):
        beeps, played = [], []
        player = SimpleNamespace(play=lambda s, r: played.append(s), beep=beeps.append)
        a = Announcer(None, player)                  # --no-voicevox
        a.prepare([settings.ANNOUNCE_LOST])          # 何もしない(スレッドも作らない)
        a._say(settings.ANNOUNCE_LOST)
        a._say(settings.ANNOUNCE_BACK)
        self.assertEqual(beeps, [settings.ANNOUNCE_BEEPS[settings.ANNOUNCE_LOST],
                                 settings.ANNOUNCE_BEEPS[settings.ANNOUNCE_BACK]])
        self.assertEqual(played, [])
        self.assertEqual(a.error, "")


# ============================================================
# Whisper の受信から Gemini に音を渡す(VoicePipeline)
# ============================================================

class PipelineListenerTest(unittest.TestCase):
    def test_audio_listener_and_last_voice_time(self):
        from voice.pipeline import VoicePipeline
        got = []
        p = VoicePipeline(engine=SimpleNamespace(model_name="fake", device=None), protocol="tcp", port=0,
                          host="127.0.0.1", audio_listener=got.append)
        self.assertIsNone(p.last_voice_time())
        quiet = np.zeros(320, np.int16)
        loud = (8000 * np.sin(np.arange(320) / 3)).astype(np.int16)
        p._on_audio(quiet, 1.0, 0)
        self.assertIsNone(p.last_voice_time())
        p._on_audio(loud, 2.0, 20)
        self.assertEqual(p.last_voice_time(), 2.0)
        self.assertEqual(len(got), 2)

    def test_listener_error_does_not_stop_whisper(self):
        from voice.pipeline import VoicePipeline

        def broken(samples):
            raise RuntimeError("壊れた")
        p = VoicePipeline(engine=SimpleNamespace(model_name="fake", device=None), protocol="tcp", port=0,
                          host="127.0.0.1", audio_listener=broken)
        with self.assertLogs("voice.pipeline", level="WARNING"):
            p._on_audio(np.zeros(320, np.int16), 1.0, 0)


# ============================================================
# auto_main.py --voice
# ============================================================

class AutoMainTest(unittest.TestCase):
    def test_args(self):
        import auto_main
        args = auto_main.parse_args(["--voice"])
        self.assertFalse(args.no_gemini_live or args.no_voicevox)
        args = auto_main.parse_args(["--voice", "--no-gemini-live", "--no-voicevox"])
        self.assertTrue(args.no_gemini_live and args.no_voicevox)

    def test_screen_lines(self):
        import auto_main
        from voice.assistant import AssistantStatus
        st = AssistantStatus(mode=FALLBACK, mode_label="安全策", reason="接続が切れました(x)",
                             live=LiveStatus(state="つなぎ直し待ち", model="m"), last_heard="始めて",
                             last_reply="始めます", last_reply_latency=1.25, tts_error="VOICEVOX を使えません(x)")
        text = "\n".join(t for t, _ in auto_main.assistant_screen_lines(st))
        self.assertIn("会話: [声は送っていません] 安全策", text)
        self.assertIn("接続が切れました", text)
        self.assertIn("返事まで 1.2 秒", text)
        self.assertIn("VOICEVOX を使えません", text)
        self.assertEqual(auto_main.assistant_screen_lines(None), [])

    def test_imu_screen_line_and_practice_args(self):
        import auto_main
        from imu_sync import ImuSyncStatus
        self.assertIn("使っていません", auto_main.imu_screen_line(None)[0])
        self.assertIn("受信なし", auto_main.imu_screen_line(ImuSyncStatus(False, 0.0, None, False))[0])
        text = auto_main.imu_screen_line(ImuSyncStatus(True, 99.0, 12.3, True, count=500))[0]
        self.assertIn("受信中 99/秒", text)
        self.assertIn("遅れの推定 12ms", text)
        self.assertIn("準備中", auto_main.imu_screen_line(ImuSyncStatus(True, 99.0, 12.3, False))[0])
        args = auto_main.parse_args([])
        self.assertFalse(args.no_practice_log)
        self.assertTrue(auto_main.parse_args(["--no-practice-log"]).no_practice_log)
        self.assertIsNone(auto_main.start_practice_log(auto_main.parse_args(["--no-practice-log"]), "s"))


if __name__ == "__main__":
    unittest.main()
