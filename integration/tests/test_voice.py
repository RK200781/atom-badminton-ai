# -*- coding: utf-8 -*-
"""音声テスト版(voice/)のテスト。StickS3・マイク・Whisper は使わない(faster-whisper があれば本物も試す)。"""

import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice import settings  # noqa: E402
from voice.commands import NONE, START, STOP, classify, normalize, parse_label  # noqa: E402
from voice.pipeline import VoicePipeline, judge  # noqa: E402
from voice.protocol import HEADER_SIZE, PacketReader, ProtocolError, encode_packet  # noqa: E402
from voice.records import COLUMNS, ResultLog, read_rows  # noqa: E402
from voice.segmenter import Segmenter, SegmenterConfig, dbfs  # noqa: E402
from voice.sender import send_samples  # noqa: E402
from voice.transcriber import EngineOutput, STATE_ERROR, STATE_READY  # noqa: E402
from voice.wav_io import read_wav, write_wav  # noqa: E402

RATE = settings.SAMPLE_RATE


def tone(sec, amplitude=8000, freq=440.0):
    t = np.arange(int(sec * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def silence(sec):
    return np.zeros(int(sec * RATE), np.int16)


# ============================================================
# コマンドの判定
# ============================================================

class CommandTest(unittest.TestCase):
    def test_start_variants(self):
        for text in ("スタート", "スタート。", "スタート!", "スタート！", " スタート ", "すたーと", "ｽﾀｰﾄ",
                     "Start", "start.", "START!", "スタ〜ト", "スターート", "スタート、スタート"):
            with self.subTest(text=text):
                r = classify(text)
                self.assertEqual(r.kind, START)
                self.assertIn(r.matched, settings.START_WORDS)

    def test_start_is_strict(self):
        for text in ("スタートダッシュ", "スタートします", "じゃあスタート", "スタートしてください",
                     "スタートスタートスタート", "ナイススタート", "starting", "スタ", "スタッフ"):
            with self.subTest(text=text):
                self.assertEqual(classify(text).kind, NONE)

    def test_stop_is_loose(self):
        cases = {"ストップ": "ストップ", "ストップ!": "ストップ", "ちょっとストップして": "ストップ",
                 "止まれ": "止まれ", "とまれー": "とまれ", "トマレ": "とまれ", "一回止めて": "止めて",
                 "とめてください": "とめて", "停止": "停止", "もうやめて": "やめて", "ヤメテ": "やめて",
                 "Stop!": "stop", "please stop it": "stop"}
        for text, word in cases.items():
            with self.subTest(text=text):
                r = classify(text)
                self.assertEqual(r.kind, STOP)
                self.assertEqual(r.matched, word)

    def test_stop_wins_over_start(self):
        for text in ("スタートストップ", "ストップ、スタート", "スタート止めて"):
            with self.subTest(text=text):
                self.assertEqual(classify(text).kind, STOP)

    def test_mode_words(self):
        for text, kind in (("初心者モード", "beginner"), ("初心者モードにして。", "beginner"), ("通常モード!", "normal"),
                           ("通常モードに切り替えて", "normal"), ("ノーマルモードでお願いします", "normal"),
                           ("初心者モードって何", NONE), ("初心者モードにしました。", NONE), ("初心者", NONE),
                           ("モード", NONE), ("初心者モード、通常モード", NONE), ("初心者モードをやめて", STOP)):
            self.assertEqual(classify(text).kind, kind, text)

    def test_unrelated(self):
        for text in ("", "。", "ナイス", "はい", "もう一本", "いいね", "ナイスショット", "こんにちは"):
            with self.subTest(text=text):
                r = classify(text)
                self.assertEqual(r.kind, NONE)
                self.assertEqual(r.matched, "")

    def test_result_fields(self):
        r = classify("スタート！")
        self.assertEqual((r.label, r.method, r.normalized), ("スタート", "ルール", "スタート"))
        self.assertEqual(normalize("すたーと〜!"), "スタート")

    def test_hallucination_dropped_but_stop_kept(self):
        cmd, reason = judge("ご視聴ありがとうございました")
        self.assertEqual(cmd.kind, NONE)
        self.assertTrue(reason)
        cmd, reason = judge("ご視聴ありがとうございました。ストップ")
        self.assertEqual(cmd.kind, STOP)
        self.assertEqual(reason, "")
        self.assertTrue(judge("")[1])
        self.assertEqual(judge("スタート"), (classify("スタート"), ""))

    def test_parse_label(self):
        self.assertEqual(parse_label("スタート"), START)
        self.assertEqual(parse_label(" STOP "), STOP)
        self.assertEqual(parse_label("なし"), NONE)
        self.assertIsNone(parse_label(""))
        self.assertIsNone(parse_label("わからない"))


# ============================================================
# TCP の形式
# ============================================================

class ProtocolTest(unittest.TestCase):
    def test_header(self):
        data = encode_packet(1, 123456, b"\x01\x02\x03\x04")
        self.assertEqual(HEADER_SIZE, 7)
        self.assertEqual(data[:7], bytes([1, 4, 0, 0x40, 0xE2, 0x01, 0x00]))  # 種類、長さ(LE)、時刻(LE)
        packets = PacketReader().feed(data)
        self.assertEqual(len(packets), 1)
        self.assertEqual((packets[0].kind, packets[0].stick_ms, packets[0].payload), (1, 123456, b"\x01\x02\x03\x04"))

    def test_split_and_joined(self):
        stream = b"".join(encode_packet(1, i * 20, bytes([i]) * 640) for i in range(5))
        reader = PacketReader()
        got = []
        for i in range(len(stream)):    # 1 バイトずつ届いても
            got += reader.feed(stream[i:i + 1])
        self.assertEqual([p.stick_ms for p in got], [0, 20, 40, 60, 80])
        self.assertEqual(got[3].payload, bytes([3]) * 640)
        self.assertEqual(reader.pending_bytes(), 0)
        # まとめて届いても
        self.assertEqual(len(PacketReader().feed(stream)), 5)

    def test_unknown_kind_skipped(self):
        stream = encode_packet(2, 0, b"imu-data") + encode_packet(1, 5, b"\x00\x00") + encode_packet(9, 6, b"")
        reader = PacketReader()
        packets = reader.feed(stream)
        self.assertEqual([p.kind for p in packets], [1])
        self.assertEqual(reader.skipped, 2)

    def test_broken(self):
        with self.assertRaises(ProtocolError):
            PacketReader().feed(b"\x00\x02\x00\x00\x00\x00\x00ab")
        with self.assertRaises(ProtocolError):
            PacketReader().feed(encode_packet(1, 0, b"abc"))   # 音声が奇数バイト
        with self.assertRaises(ValueError):
            encode_packet(1, 0, b"x" * 70000)


# ============================================================
# 発話の区切り
# ============================================================

class SegmenterTest(unittest.TestCase):
    def feed_in_chunks(self, seg, audio, chunk=320):
        out = []
        for i in range(0, len(audio), chunk):
            out += seg.feed(audio[i:i + chunk], recv_time=i / RATE)
        return out

    def test_one_utterance(self):
        audio = np.concatenate([silence(1.0), tone(1.0), silence(1.5)])
        seg = Segmenter()
        utts = self.feed_in_chunks(seg, audio, chunk=333)   # フレームと合わない大きさで入れても
        self.assertEqual(len(utts), 1)
        u = utts[0]
        self.assertAlmostEqual(u.speech_sec, 1.0, delta=0.03)
        # 前に 0.3 秒、後ろに 0.2 秒を含む
        self.assertAlmostEqual(u.duration_sec, 1.0 + settings.SEG_PREROLL_SEC + settings.SEG_TAIL_SEC, delta=0.05)
        self.assertAlmostEqual(u.speech_end_time, 2.0, delta=0.05)
        # 静かになってから 0.8 秒で終わりと判断する
        self.assertAlmostEqual(u.finalized_time - u.speech_end_time, settings.SEG_END_SILENCE_SEC, delta=0.05)
        self.assertGreater(u.peak_dbfs, -20)
        self.assertFalse(u.forced)
        self.assertFalse(seg.active)

    def test_short_gap_keeps_one_utterance(self):
        audio = np.concatenate([silence(0.5), tone(0.5), silence(0.4), tone(0.5), silence(1.5)])
        utts = self.feed_in_chunks(Segmenter(), audio)
        self.assertEqual(len(utts), 1)
        self.assertAlmostEqual(utts[0].speech_sec, 1.4, delta=0.05)

    def test_too_short_is_dropped(self):
        seg = Segmenter()
        audio = np.concatenate([silence(0.5), tone(0.2), silence(1.5), tone(0.1, 20000), silence(1.5)])
        self.assertEqual(self.feed_in_chunks(seg, audio), [])
        self.assertEqual(seg.discarded, 2)

    def test_quiet_sound_is_ignored(self):
        audio = np.concatenate([silence(0.5), tone(1.0, amplitude=200), silence(1.5)])  # 約 -47dBFS
        self.assertLess(dbfs(tone(1.0, amplitude=200)), settings.SEG_START_DBFS)
        self.assertEqual(self.feed_in_chunks(Segmenter(), audio), [])

    def test_max_length(self):
        seg = Segmenter(SegmenterConfig(max_sec=2.0))
        utts = self.feed_in_chunks(seg, np.concatenate([tone(5.0), silence(1.5)]))
        self.assertEqual(len(utts), 3)
        self.assertTrue(utts[0].forced and utts[1].forced)
        self.assertFalse(utts[2].forced)

    def noise(self, sec, amplitude=400, seed=0):
        """周りの音(白色雑音。amplitude 400 で約 -38dBFS:固定の CONTINUE -41 より大きい)。"""
        rng = np.random.default_rng(seed)
        return (rng.standard_normal(int(sec * RATE)) * amplitude).astype(np.int16)

    def test_loud_room_still_ends_on_silence(self):
        """2026-12-19:周りの音が CONTINUE より大きいと、静かになったと判定されず 15 秒で区切られていた。"""
        room = self.noise(20.0)
        self.assertGreater(dbfs(room), settings.SEG_CONTINUE_DBFS)
        speech = room.copy()
        speech[int(5 * RATE):int(6.5 * RATE)] += tone(1.5)          # 5〜6.5 秒に声
        seg = Segmenter()
        utts = self.feed_in_chunks(seg, speech)
        self.assertEqual(len(utts), 1)
        self.assertFalse(utts[0].forced)
        self.assertAlmostEqual(utts[0].speech_sec, 1.5, delta=0.1)
        self.assertAlmostEqual(utts[0].finalized_time, 6.5 + settings.SEG_END_SILENCE_SEC, delta=0.1)
        self.assertAlmostEqual(seg.noise_floor_dbfs, dbfs(room), delta=3.0)
        self.assertGreater(seg.continue_dbfs, dbfs(room))
        # 固定のしきい値だけなら、15 秒で区切られる(以前の動き)
        fixed = self.feed_in_chunks(Segmenter(SegmenterConfig(adaptive=False)), speech)
        self.assertTrue(fixed[0].forced)

    def test_noise_as_loud_as_start_cap_still_ends(self):
        """2026-12-21 の会場:周りの音が -25dBFS。続きのしきい値がそれより低く、全部 15 秒で区切られていた。"""
        rng = np.random.default_rng(0)
        seg = Segmenter(SegmenterConfig())
        noise = lambda sec: rng.normal(0, 32768 * 10 ** (-25 / 20), int(sec * 16000))            # noqa: E731
        voice = noise(1.0) + 12000 * np.sin(np.arange(16000) / 5)
        x = np.concatenate([noise(12.0), voice, noise(6.0), voice, noise(3.0)]).clip(-32768, 32767).astype(np.int16)
        out = []
        for k in range(len(x) // 320):
            out += [(u, k * 0.02) for u in seg.feed(x[k * 320:(k + 1) * 320], k * 0.02)]
        out = [o for o in out if o[1] > 12.5]               # 始めの 10 秒(周りの音を測っている間)の分は除く
        self.assertEqual(len(out), 2)
        for (u, at), end in zip(out, (13.0, 20.0)):
            self.assertFalse(u.forced)
            self.assertLess(at - end, 1.2)                  # 話し終わって約 1 秒で区切れる
            self.assertLess(u.speech_sec, 2.5)

    def test_quiet_room_keeps_fixed_thresholds(self):
        seg = Segmenter()
        self.feed_in_chunks(seg, self.noise(3.0, amplitude=20))        # 約 -64dBFS
        self.assertEqual((seg.start_dbfs, seg.continue_dbfs), (settings.SEG_START_DBFS, settings.SEG_CONTINUE_DBFS))

    def test_very_loud_room_start_threshold_capped(self):
        seg = Segmenter()
        self.feed_in_chunks(seg, self.noise(3.0, amplitude=2000))      # 約 -24dBFS
        self.assertEqual(seg.start_dbfs, settings.SEG_START_MAX_DBFS)  # 声で始まるよう、上げすぎない
        self.assertLessEqual(seg.continue_dbfs, seg.start_dbfs)

    def test_filled_silence_not_counted_as_room(self):
        seg = Segmenter()
        self.feed_in_chunks(seg, np.concatenate([self.noise(2.0), silence(8.0)]))   # 抜けを埋めた無音
        self.assertAlmostEqual(seg.noise_floor_dbfs, dbfs(self.noise(2.0)), delta=3.0)

    def test_reset_drops_partial(self):
        seg = Segmenter()
        self.feed_in_chunks(seg, tone(0.6))
        self.assertTrue(seg.active)
        seg.reset()
        self.assertEqual(self.feed_in_chunks(seg, silence(1.5)), [])


# ============================================================
# wav・CSV
# ============================================================

class RecordsTest(unittest.TestCase):
    def test_wav_roundtrip_and_resample(self):
        with tempfile.TemporaryDirectory() as d:
            audio = tone(0.5)
            write_wav(Path(d) / "a.wav", audio)
            np.testing.assert_array_equal(read_wav(Path(d) / "a.wav"), audio)
            # 48kHz・ステレオ → 16kHz・モノラル
            import wave
            st = np.repeat(tone(0.5, freq=100)[:, None], 2, axis=1)
            st48 = np.repeat(st, 3, axis=0)
            with wave.open(str(Path(d) / "b.wav"), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(st48.astype("<i2").tobytes())
            self.assertAlmostEqual(len(read_wav(Path(d) / "b.wav")), len(audio), delta=2)

    def test_csv_columns(self):
        for col in ("判定", "一致した言葉", "判定の方法", "Geminiの出力", "遅れ_秒", "発話の長さ_秒",
                    "音量の最大_dBFS", "モデル", "音声ファイル", "正解"):
            self.assertIn(col, COLUMNS)


# ============================================================
# 受信から判定までの通し(偽物の文字起こし)
# ============================================================

class FakeEngine:
    """音の長さで文を決める偽物(1 秒より長ければ「ストップ」、短ければ「スタート」)。"""
    model_name = "fake"

    def __init__(self, fail=False, delay=0.0):
        self.device = None
        self.fail, self.delay = fail, delay
        self.calls = 0

    def load(self):
        if self.fail:
            raise RuntimeError("読み込めない")
        self.device = "cpu"

    def transcribe(self, audio):
        self.calls += 1
        time.sleep(self.delay)
        return EngineOutput("ストップ!" if len(audio) / RATE > 1.6 else "スタート。")


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


class PipelineTest(unittest.TestCase):
    def make(self, engine):
        p = VoicePipeline(port=0, host="127.0.0.1", engine=engine, protocol="tcp")
        p.start()
        self.addCleanup(p.stop)
        self.assertTrue(wait_for(lambda: p.status().whisper.state in (STATE_READY, STATE_ERROR)))
        return p

    def test_end_to_end(self):
        p = self.make(FakeEngine())
        audio = np.concatenate([silence(0.3), tone(0.6), silence(1.2), tone(1.5), silence(0.3)])
        # IMU など、音声以外のパケットも混ぜて送る
        import socket
        with socket.create_connection(("127.0.0.1", p.port)) as s:
            s.sendall(encode_packet(2, 0, b"imu"))
        send_samples("127.0.0.1", p.port, audio, realtime=False)
        results = []
        self.assertTrue(wait_for(lambda: results.extend(p.results()) or len(results) >= 2))
        self.assertEqual([r.command.kind for r in results], [START, STOP])
        self.assertEqual(results[1].command.matched, "ストップ")
        for r in results:
            self.assertGreaterEqual(r.latency_sec, r.silence_wait_sec)
            self.assertEqual((r.model_name, r.device), ("fake", "cpu"))
        st = p.status()
        self.assertEqual(st.receiver.connections, 2)
        self.assertEqual(st.whisper.done, 2)

        # CSV に書ける(wav も)
        with tempfile.TemporaryDirectory() as d:
            rl = ResultLog(Path(d), "test", save_audio=True)
            for r in results:
                rl.write(r)
            rl.close()
            rows = read_rows(rl.path)
            self.assertEqual([row["判定"] for row in rows], ["スタート", "ストップ"])
            self.assertEqual(rows[1]["一致した言葉"], "ストップ")
            self.assertEqual(rows[0]["判定の方法"], "ルール")
            self.assertEqual((rows[0]["Geminiの出力"], rows[0]["正解"]), ("", ""))
            self.assertTrue((Path(d) / rows[0]["音声ファイル"]).exists())

    def test_disconnect_drops_partial(self):
        p = self.make(FakeEngine())
        send_samples("127.0.0.1", p.port, tone(0.8), realtime=False, tail_silence_sec=0)
        self.assertTrue(wait_for(lambda: not p.status().receiver.connected))
        time.sleep(0.2)
        self.assertEqual(list(p.results()), [])
        self.assertFalse(p.status().segment_active)

    def test_engine_error(self):
        p = self.make(FakeEngine(fail=True))
        self.assertEqual(p.status().whisper.state, STATE_ERROR)
        self.assertIn("読み込めない", p.status().whisper.error)

    def test_queue_overflow_drops_old(self):
        from voice.transcriber import Transcriber
        got = []
        engine = FakeEngine(delay=0.2)
        t = Transcriber(engine, got.append, queue_max=2)
        seg = Segmenter()
        utts = seg.feed(np.concatenate([tone(0.6), silence(1.2)] * 6), 0.0)
        self.assertEqual(len(utts), 6)
        for u in utts:     # まだ読み込み前なので、すべてキューに入る
            t.submit(u)
        self.assertEqual(t.status().dropped, 4)
        t.start()
        self.assertTrue(wait_for(lambda: len(got) == 2))
        t.stop()


# ============================================================
# UDP(今の StickS3 のファームウェアの形式)
# ============================================================

from voice import llm  # noqa: E402
from voice.records import IMU_COLUMNS, ImuLog  # noqa: E402
from voice.sender import send_samples_udp  # noqa: E402
from voice.udp_protocol import (  # noqa: E402
    ACCEPT, AUDIO_HEADER_SIZE, AUDIO_PACKET_SIZE, DROP, FILL, RESTART, U32, BadPacket, ButtonCommand, ImuSample,
    SequenceTracker, Unwrapper, encode_audio_packet, encode_command_line, encode_imu_line, parse_audio_packet,
    parse_text_line, parse_text_packet, u32_diff)


class UdpAudioPacketTest(unittest.TestCase):
    def test_roundtrip_and_sizes(self):
        self.assertEqual((AUDIO_HEADER_SIZE, AUDIO_PACKET_SIZE), (18, 658))
        samples = (np.arange(320) - 160).astype(np.int16)
        data = encode_audio_packet("RACKET2", 7, 123456, samples)
        self.assertEqual(len(data), 658)
        p = parse_audio_packet(data)
        self.assertEqual((p.device_id, p.seq, p.stick_us), ("RACKET2", 7, 123456))
        np.testing.assert_array_equal(p.samples, samples)

    def test_header_matches_firmware_layout(self):
        # struct "<8sIIH":装置ID は後ろを \0 で埋める
        import struct
        data = struct.pack("<8sIIH", b"RACKET2", 1, 2, 320) + bytes(640)
        self.assertEqual(data[:8], b"RACKET2\0")
        self.assertEqual(parse_audio_packet(data).device_id, "RACKET2")
        # 8 文字ちょうど(\0 なし)、途中に \0 があってもその前まで
        self.assertEqual(parse_audio_packet(struct.pack("<8sIIH", b"ABCDEFGH", 1, 2, 320) + bytes(640)).device_id,
                         "ABCDEFGH")
        self.assertEqual(parse_audio_packet(struct.pack("<8sIIH", b"AB\0CD", 1, 2, 320) + bytes(640)).device_id, "AB")

    def test_bad_packets(self):
        import struct
        good = encode_audio_packet("RACKET2", 1, 2, np.zeros(320, np.int16))
        for data in (b"", good[:17], good[:-2], good + b"\0\0",
                     struct.pack("<8sIIH", b"RACKET2", 1, 2, 160) + bytes(320),     # サンプル数が 320 でない
                     struct.pack("<8sIIH", b"RACKET2", 1, 2, 160) + bytes(640)):
            with self.subTest(n=len(data)):
                with self.assertRaises(BadPacket):
                    parse_audio_packet(data)


class UdpTextLineTest(unittest.TestCase):
    def test_imu_line(self):
        item = parse_text_line("RACKET2,5560,123456789,0.460,0.696,0.529,-0.2,-0.1,0.2\r\n")
        self.assertIsInstance(item, ImuSample)
        self.assertEqual((item.device_id, item.seq, item.stick_us), ("RACKET2", 5560, 123456789))
        self.assertAlmostEqual(item.ax, 0.46)
        self.assertAlmostEqual(item.accel_mag, (0.46 ** 2 + 0.696 ** 2 + 0.529 ** 2) ** 0.5)
        self.assertAlmostEqual(item.gyro_mag, (0.04 + 0.01 + 0.04) ** 0.5)
        line = encode_imu_line("RACKET2", 1, 2, 0.1, 0.2, 1.0, 3.0, 4.0, 5.0).decode()
        self.assertEqual(parse_text_line(line).gz, 5.0)

    def test_command_line(self):
        for command in ("START", "STOP"):
            item = parse_text_line(encode_command_line("RACKET2", command).decode() + "\n")
            self.assertIsInstance(item, ButtonCommand)
            self.assertEqual((item.device_id, item.command, item.source), ("RACKET2", command, "ボタン"))

    def test_bad_lines(self):
        for line in ("RACKET2,1,2,0.1,0.2,0.3,1,2",            # 8 項目
                     "RACKET2,1,2,0.1,0.2,0.3,1,2,3,4",        # 10 項目
                     "RACKET2,1,2,0.1,abc,0.3,1,2,3",          # 数字でない
                     "RACKET2,x,2,0.1,0.2,0.3,1,2,3",          # 連番が数字でない
                     "RACKET2,1,2,nan,0.2,0.3,1,2,3",
                     "RACKET2,CMD", "RACKET2,CMD,", "", "hello"):
            with self.subTest(line=line):
                with self.assertRaises(BadPacket):
                    parse_text_line(line)

    def test_packet_with_several_lines(self):
        data = b"RACKET2,1,2,0,0,1,0,0,0\nRACKET2,CMD,START\nbroken\n"
        items, bad = parse_text_packet(data)
        self.assertEqual([type(i).__name__ for i in items], ["ImuSample", "ButtonCommand"])
        self.assertEqual(bad, 1)
        self.assertEqual(parse_text_packet(b"\xff\xfe"), ([], 1))
        self.assertEqual(parse_text_packet(b""), ([], 1))


class TimeWrapTest(unittest.TestCase):
    def test_u32_diff(self):
        self.assertEqual(u32_diff(10, 3), 7)
        self.assertEqual(u32_diff(3, 10), -7)
        self.assertEqual(u32_diff(5, U32 - 15), 20)          # 一周をまたぐ
        self.assertEqual(u32_diff(U32 - 15, 5), -20)

    def test_unwrapper(self):
        u = Unwrapper()
        values = [u(v % U32) for v in range(U32 - 40_000, U32 + 60_000, 20_000)]
        self.assertEqual([b - a for a, b in zip(values, values[1:])], [20_000] * 4)
        self.assertGreater(values[-1], values[0])
        u.reset()
        self.assertEqual(u(5), 5)


class SequenceTrackerTest(unittest.TestCase):
    def setUp(self):
        self.t = SequenceTracker(fill_max_packets=25, restart_back_packets=50, alive_sec=1.0)
        self.now = 0.0

    def check(self, seq, dt=0.02):
        self.now += dt
        return self.t.check(seq, self.now)

    def test_in_order_and_fill(self):
        self.assertEqual(self.check(100).action, RESTART)      # 最初
        self.assertEqual(self.check(101).action, ACCEPT)
        d = self.check(104)
        self.assertEqual((d.action, d.missing), (FILL, 2))
        d = self.check(130)                                    # 25 個抜け(0.5 秒)まで埋める
        self.assertEqual((d.action, d.missing), (FILL, 25))
        self.assertEqual(self.t.filled, 27)

    def test_big_gap_restarts(self):
        self.check(0)
        d = self.check(27)                                     # 26 個抜け
        self.assertEqual(d.action, RESTART)
        self.assertEqual((self.t.big_gaps, self.t.lost_in_big_gaps, self.t.filled), (1, 26, 0))
        self.assertEqual(self.check(28).action, ACCEPT)

    def test_reorder_and_duplicate_dropped(self):
        for seq in (10, 11, 13):
            self.check(seq)
        self.assertEqual(self.check(12).action, DROP)          # 遅れて届いた
        self.assertEqual(self.check(13).action, DROP)          # 重複
        self.assertEqual(self.check(14).action, ACCEPT)
        self.assertEqual(self.t.dropped_old, 2)

    def test_reboot_accepted(self):
        for seq in range(5000, 5010):
            self.check(seq)
        self.assertEqual(self.check(4960).action, DROP)        # 49 個戻った:順番違い
        d = self.check(0)                                      # 大きく戻った:再起動
        self.assertEqual(d.action, RESTART)
        self.assertEqual(self.t.restarts, 1)
        self.assertEqual(self.check(1).action, ACCEPT)

    def test_after_silence_accepted(self):
        self.check(500)
        self.assertEqual(self.check(3, dt=1.5).action, RESTART)   # しばらく届かなかった後は何番でも受け付け直す
        self.assertEqual(self.t.dropped_old, 0)

    def test_sequence_wrap(self):
        self.check(U32 - 2)
        self.assertEqual(self.check(U32 - 1).action, ACCEPT)
        self.assertEqual(self.check(0).action, ACCEPT)
        d = self.check(2)
        self.assertEqual((d.action, d.missing), (FILL, 1))


def udp_packets(samples, seq_start=0, device_id="RACKET2"):
    samples = np.asarray(samples, np.int16)
    samples = np.concatenate([samples, np.zeros((-len(samples)) % 320, np.int16)])
    return [encode_audio_packet(device_id, seq_start + k, k * 20_000, samples[k * 320:(k + 1) * 320])
            for k in range(len(samples) // 320)]


class UdpDeviceSwitchTest(unittest.TestCase):
    """RACKET2・RACKET1 を受け付けて、1 本ずつ使う(パケットを直接渡す。ソケットは使わない)。"""

    def setUp(self):
        from voice.udp_receiver import UdpReceiver
        self.audio, self.imu, self.resets = [], [], []
        self.r = UdpReceiver(audio_port=0, imu_port=0, device_id="RACKET2,RACKET1",
                             on_audio=lambda samples, now, ms: self.audio.append(now),
                             on_reset=self.resets.append, on_imu=self.imu.append)

    def send_audio(self, device, seq, now):
        data = encode_audio_packet(device, seq, seq * 20_000, np.zeros(320, np.int16))
        self.r._handle_audio(data, ("192.168.0.2", 1), now)

    def send_imu(self, device, seq, now):
        self.r._handle_text(encode_imu_line(device, seq, seq * 10_000, 0, 0, 1, 0, 0, 0), ("192.168.0.2", 1), now)

    def test_default_accepts_racket1_to_10(self):
        from voice import settings
        from voice.udp_receiver import parse_device_ids
        ids = parse_device_ids(settings.DEVICE_IDS)
        self.assertEqual(ids, tuple(f"RACKET{i}" for i in range(1, 11)))
        self.assertTrue(all(len(d) <= 8 for d in ids))      # 装置ID は 8 バイトまで(RACKET10 でちょうど 8)
        self.assertEqual(parse_device_ids(" A , B,A,"), ("A", "B"))
        self.assertEqual(parse_device_ids(["X"]), ("X",))
        with self.assertRaises(ValueError):
            parse_device_ids(" , ")

    def test_first_device_wins_then_switches_when_quiet(self):
        self.send_audio("RACKET1", 0, 10.00)            # RACKET1 が先
        self.send_imu("RACKET1", 0, 10.01)
        self.send_audio("RACKET2", 0, 10.02)            # 同時に来た RACKET2 は捨てる
        self.send_imu("RACKET2", 0, 10.02)
        self.send_audio("RACKET1", 1, 10.50)
        st = self.r.status()
        self.assertEqual((st.device_id, st.active_device), ("RACKET2,RACKET1", "RACKET1"))
        self.assertEqual((st.audio_packets, st.imu_packets, st.other_device_packets), (2, 1, 2))
        self.assertEqual([i.device_id for i in self.imu], ["RACKET1"])
        self.assertEqual(self.resets, [])
        # RACKET1 が 1 秒以上届かない → RACKET2 に切り替える(連番は最初から数え直すので、抜けにしない)
        self.send_audio("RACKET2", 500, 12.00)
        self.send_audio("RACKET2", 501, 12.02)
        st = self.r.status()
        self.assertEqual((st.active_device, st.device_switches), ("RACKET2", 1))
        self.assertEqual((st.audio_packets, st.filled_packets, st.dropped_old), (4, 0, 0))
        self.assertEqual(len(self.resets), 1)
        # 今度は RACKET1 が捨てられる
        self.send_audio("RACKET1", 2, 12.04)
        self.assertEqual(self.r.status().audio_packets, 4)

    def test_imu_alone_keeps_device(self):
        """音声が止まっても IMU が届いている間は切り替えない。"""
        self.send_audio("RACKET2", 0, 10.0)
        for k in range(30):
            self.send_imu("RACKET2", k, 10.1 + k * 0.1)
        self.send_audio("RACKET1", 0, 13.0)
        self.assertEqual(self.r.status().active_device, "RACKET2")

    def test_select_device_by_button(self):
        """ボタン(T キー)で 1 本に決めたら、もう 1 本は届いていても使わない。すぐ切り替わる。"""
        self.send_audio("RACKET2", 0, 10.00)
        self.assertEqual(self.r.next_device(), "RACKET1")
        self.r.select_device("RACKET1")
        st = self.r.status()
        self.assertEqual((st.selected_device, st.active_device, st.device_switches), ("RACKET1", "", 1))
        self.assertEqual(len(self.resets), 1)           # 区切り中の発話を捨てる
        self.send_audio("RACKET2", 1, 10.02)            # 選んでいない方は捨てる(まだ届いていても)
        self.send_audio("RACKET1", 900, 10.03)          # 選んだ方はすぐ使う(1 秒待たない)
        self.send_imu("RACKET1", 0, 10.03)
        st = self.r.status()
        self.assertEqual((st.active_device, st.audio_packets, st.imu_packets), ("RACKET1", 2, 1))
        self.assertEqual((st.filled_packets, st.dropped_old), (0, 0))
        # RACKET1 が止まっても、自動では RACKET2 に戻らない
        self.send_audio("RACKET2", 2, 20.0)
        self.assertEqual(self.r.status().active_device, "RACKET1")
        # もう一度押すと RACKET2
        self.assertEqual(self.r.next_device(), "RACKET2")
        self.r.select_device("RACKET2")
        self.send_audio("RACKET2", 3, 20.1)
        self.assertEqual(self.r.status().active_device, "RACKET2")
        with self.assertRaises(ValueError):
            self.r.select_device("RACKET9")

    def test_next_device_before_anything_arrives(self):
        self.assertEqual(self.r.next_device(), "RACKET2")      # まだ何も届いていなければ 1 つ目
        self.r.select_device("RACKET2")
        self.assertEqual(self.r.status().device_switches, 0)  # 使っていた装置がないので、切り替えに数えない
        self.assertEqual(self.resets, [])

    def test_unknown_device_never_used(self):
        self.send_audio("RACKET9", 0, 10.0)
        st = self.r.status()
        self.assertEqual((st.active_device, st.audio_packets, st.other_devices), ("", 0, ("RACKET9",)))


class UdpPipelineTest(unittest.TestCase):
    def make(self, engine=None, device_id="RACKET2"):
        p = VoicePipeline(host="127.0.0.1", engine=engine or FakeEngine(), protocol="udp",
                          audio_port=0, imu_port=0, device_id=device_id)
        p.start()
        self.addCleanup(p.stop)
        self.assertTrue(wait_for(lambda: p.status().whisper.state in (STATE_READY, STATE_ERROR)))
        return p

    def collect(self, p, n, timeout=10.0):
        results = []
        self.assertTrue(wait_for(lambda: results.extend(p.results()) or len(results) >= n, timeout),
                        f"{n} 件の結果が届きません({len(results)} 件)")
        return results

    def test_end_to_end_with_imu_and_button(self):
        p = self.make()
        audio = np.concatenate([silence(0.3), tone(0.6), silence(1.2), tone(1.5), silence(0.3)])
        stats = send_samples_udp("127.0.0.1", p.audio_port, audio, realtime=False, imu_port=p.imu_port,
                                 commands=["START"], stick_us_start=U32 - 1_000_000)   # 1 秒後に時刻が一周する
        results = self.collect(p, 2)
        self.assertEqual([r.command.kind for r in results], [START, STOP])
        self.assertEqual([r.utterance.extra["lost_packets"] for r in results], [0, 0])
        for r in results:
            self.assertGreaterEqual(r.latency_sec, r.silence_wait_sec)
        self.assertTrue(wait_for(lambda: p.status().receiver.audio_packets == stats.sent))
        st = p.status().receiver
        self.assertEqual((st.filled_packets, st.dropped_old, st.bad_packets), (0, 0, 0))
        self.assertEqual((st.peer, st.device_id), ("127.0.0.1", "RACKET2"))
        self.assertGreater(st.stick_us, U32)       # 一周しても時刻が戻らない
        # IMU とボタン
        self.assertTrue(wait_for(lambda: p.status().receiver.imu_packets == stats.imu_sent))
        imus = list(p.imu_samples())
        self.assertEqual(len(imus), stats.imu_sent)
        self.assertEqual([i.seq for i in imus[:3]], [0, 1, 2])
        self.assertAlmostEqual(imus[0].az, 1.0, places=2)
        self.assertEqual(list(p.imu_samples()), [])     # 取り出したら空
        buttons = list(p.button_commands())
        self.assertEqual([(b.command, b.source) for b in buttons], [("START", "ボタン")])
        self.assertEqual(p.status().receiver.last_button.command, "START")
        # CSV に「抜けたパケット」の列が出る
        with tempfile.TemporaryDirectory() as d:
            rl = ResultLog(Path(d), "test")
            for r in results:
                rl.write(r)
            rl.close()
            rows = read_rows(rl.path)
            self.assertEqual([row["抜けたパケット"] for row in rows], ["0", "0"])
            self.assertEqual(COLUMNS[-1], "正解")

    def test_dropped_and_reordered_packets(self):
        p = self.make()
        audio = np.concatenate([silence(0.3), tone(0.6), silence(1.2), tone(1.5), silence(0.3)])
        stats = send_samples_udp("127.0.0.1", p.audio_port, audio, realtime=False, drop=0.05, reorder=0.03, seed=3)
        self.assertGreater(stats.dropped, 0)
        self.assertGreater(stats.reordered, 0)
        results = self.collect(p, 2)
        self.assertEqual([r.command.kind for r in results], [START, STOP])
        # 音声の長さがずれない:埋めた分も含めて、送った長さと同じだけ区切りに入る
        self.assertTrue(wait_for(lambda: (lambda st: st.audio_packets + st.filled_packets)(p.status().receiver)
                                 == stats.sent + stats.dropped))
        st = p.status().receiver
        self.assertEqual(st.dropped_old, stats.reordered)      # 遅れて届いた分は捨てる
        self.assertGreaterEqual(st.filled_packets, stats.dropped)
        self.assertGreater(sum(r.utterance.extra["lost_packets"] for r in results), 0)

    def test_big_gap_drops_partial_utterance(self):
        p = self.make()
        import socket
        packets = udp_packets(np.concatenate([tone(0.6), silence(1.2)]))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for data in packets[:20]:                     # 話している途中で
                s.sendto(data, ("127.0.0.1", p.audio_port))
            self.assertTrue(wait_for(lambda: p.status().segment_active))
            for data in udp_packets(silence(1.2), seq_start=100):     # 80 個飛んだ
                s.sendto(data, ("127.0.0.1", p.audio_port))
        self.assertTrue(wait_for(lambda: p.status().receiver.big_gaps == 1))
        time.sleep(0.3)
        self.assertEqual(list(p.results()), [])
        self.assertFalse(p.status().segment_active)

    def test_silence_drops_partial_utterance(self):
        p = self.make()
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for data in udp_packets(tone(0.8)):
                s.sendto(data, ("127.0.0.1", p.audio_port))
        self.assertTrue(wait_for(lambda: p.status().segment_active))
        self.assertTrue(wait_for(lambda: not p.status().receiver.receiving, timeout=3.0))   # 1 秒届かない
        self.assertTrue(wait_for(lambda: not p.status().segment_active))
        self.assertEqual(list(p.results()), [])

    def test_other_device_and_broken_packets_counted(self):
        p = self.make()
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for data in udp_packets(tone(1.0), device_id="RACKET9"):
                s.sendto(data, ("127.0.0.1", p.audio_port))
            s.sendto(b"\x00" * 30, ("127.0.0.1", p.audio_port))
            s.sendto(b"RACKET2,1,2,3", ("127.0.0.1", p.imu_port))
            s.sendto(b"RACKET9,CMD,STOP", ("127.0.0.1", p.imu_port))
        self.assertTrue(wait_for(lambda: p.status().receiver.other_device_packets == 51))
        st = p.status().receiver
        self.assertEqual(st.bad_packets, 2)
        self.assertEqual(st.other_devices, ("RACKET9",))
        self.assertEqual((st.audio_packets, st.imu_packets, st.buttons), (0, 0, 0))
        self.assertFalse(st.receiving)
        self.assertEqual(list(p.button_commands()), [])

    def test_imu_log(self):
        with tempfile.TemporaryDirectory() as d:
            log_ = ImuLog(Path(d), "test")
            log_.write(parse_text_line("RACKET2,5,6,0.0,0.6,0.8,3,4,0"))
            log_.close()
            rows = read_rows(log_.path)
        self.assertEqual(list(rows[0].keys()), IMU_COLUMNS)
        self.assertEqual((rows[0]["装置ID"], rows[0]["連番"], rows[0]["時刻_us"]), ("RACKET2", "5", "6"))
        self.assertEqual((rows[0]["加速度の大きさ"], rows[0]["角速度の大きさ"]), ("1.0000", "5.00"))


class UdpScreenTest(unittest.TestCase):
    def test_lines(self):
        import voice_test
        from voice.udp_receiver import UdpReceiverStatus
        from voice.pipeline import VoiceStatus
        from voice.transcriber import TranscriberStatus

        def TS():
            return TranscriberStatus(state=STATE_READY, model_name="m", device="cpu", error="", queued=0, dropped=0,
                                     done=0)
        args = voice_test.parse_args([])
        self.assertEqual((args.protocol, args.audio_port, args.imu_port, args.device_id),
                         ("udp", 5004, 5001, "RACKET1,RACKET2,RACKET3,RACKET4,RACKET5,RACKET6,RACKET7,RACKET8,RACKET9,RACKET10"))
        imu = parse_text_line("RACKET2,1,2,0.0,0.6,0.8,3,4,0")
        imu.pc_time = time.monotonic()
        rs = UdpReceiverStatus(receiving=True, peer="192.168.11.8", device_id="RACKET2,RACKET1",
                               active_device="RACKET2", audio_packets=10,
                               filled_packets=2, imu_receiving=True, latest_imu=imu)
        st = VoiceStatus(rs, TS(), False, 0)
        lines, _ = voice_test.build_lines(st, [], voice_test.Tally(), [], args, "x.csv", "", "Gemini:キーなし")
        text = "\n".join(t for t, _ in lines)
        self.assertIn("受信中 192.168.11.8 装置 RACKET2", text)
        self.assertIn("抜け 2", text)
        self.assertIn("大きさ 1.00G", text)
        self.assertIn("Gemini:キーなし", text)
        rs = UdpReceiverStatus(audio_port=5004, imu_port=5001, device_id="RACKET2")
        lines, _ = voice_test.build_lines(VoiceStatus(rs, TS(), False, 0), [], voice_test.Tally(), [],
                                          args, "x.csv", "")
        self.assertIn("受信なし", lines[1][0])


# ============================================================
# Gemini の API キー(実際の通信はしない)
# ============================================================

FAKE_KEY = "AQ.FakeKeyForTests_1234567890abcdefXYZ"


class FakeGeminiError(Exception):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class FakeClient:
    def __init__(self, reply="OK", error=None):
        self.reply, self.error, self.calls = reply, error, []
        self.interactions = self

    def create(self, model, input):
        self.calls.append((model, input))
        if self.error is not None:
            raise self.error
        return type("R", (), {"output_text": self.reply, "id": "x"})()


class GeminiKeyTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.env = Path(self.dir.name) / ".env"

    def test_from_dotenv(self):
        self.env.write_text(f"GEMINI_API_KEY={FAKE_KEY}\nGEMINI_MODEL=model-x\n", encoding="utf-8")
        cfg = llm.load_gemini_config(self.env, environ={"GEMINI_API_KEY": "other"})
        self.assertEqual((cfg.api_key, cfg.model, cfg.source), (FAKE_KEY, "model-x", ".env"))

    def test_from_environment(self):
        cfg = llm.load_gemini_config(self.env, environ={"GEMINI_API_KEY": FAKE_KEY})   # .env が無い
        self.assertEqual((cfg.api_key, cfg.source), (FAKE_KEY, "環境変数"))
        self.assertEqual(cfg.model, settings.GEMINI_DEFAULT_MODEL)
        self.env.write_text("GEMINI_API_KEY=\nGEMINI_MODEL=\n", encoding="utf-8")       # .env はあるが空
        self.assertEqual(llm.load_gemini_config(self.env, environ={"GEMINI_API_KEY": FAKE_KEY}).source, "環境変数")

    def test_no_key(self):
        cfg = llm.load_gemini_config(self.env, environ={})
        self.assertFalse(cfg.has_key)
        self.assertEqual(llm.status_text(cfg), "Gemini:キーなし")
        result = llm.check_gemini(cfg, client_factory=lambda key: self.fail("通信してはいけない"))
        self.assertEqual((result.ok, result.kind), (False, llm.NO_KEY))

    def test_key_never_shown(self):
        cfg = llm.GeminiConfig(api_key=FAKE_KEY, model="m", source=".env")
        shown = [llm.status_text(cfg), str(cfg), repr(cfg)]
        errors = [FakeGeminiError(f"API key not valid: {FAKE_KEY}", code=400),
                  FakeGeminiError(f"503 UNAVAILABLE key={FAKE_KEY}", code=503),
                  ConnectionError(f"cannot connect with {FAKE_KEY}"),
                  RuntimeError(FAKE_KEY)]
        kinds = []
        import logging
        with self.assertLogs("voice", level="DEBUG") as logs:
            logging.getLogger("voice.test").info("(ログが空にならないように)")
            for e in errors:
                r = llm.check_gemini(cfg, client_factory=lambda key, e=e: FakeClient(error=e))
                kinds.append(r.kind)
                shown += [r.text(), r.message]
            r = llm.check_gemini(cfg, client_factory=lambda key: FakeClient(reply=f"echo {FAKE_KEY}"))
            shown.append(r.text())
        self.assertEqual(kinds, [llm.AUTH, llm.BUSY, llm.NETWORK, llm.OTHER])
        self.assertTrue(r.ok)
        for text in shown + logs.output:
            self.assertNotIn(FAKE_KEY, text)
            self.assertNotIn(FAKE_KEY[:10], text)
            self.assertNotIn(FAKE_KEY[-6:], text)

    def test_success_uses_interactions(self):
        client = FakeClient(reply="OK")
        cfg = llm.GeminiConfig(api_key=FAKE_KEY, model="gemini-x", source="環境変数")
        result = llm.check_gemini(cfg, client_factory=lambda key: client)
        self.assertTrue(result.ok)
        self.assertEqual(result.reply, "OK")
        self.assertEqual(client.calls[0][0], "gemini-x")
        self.assertIn("成功", result.text())

    def test_missing_library(self):
        def factory(key):
            raise ImportError("No module named 'google'")
        r = llm.check_gemini(llm.GeminiConfig(api_key=FAKE_KEY), client_factory=factory)
        self.assertEqual(r.kind, llm.NO_LIBRARY)


# ============================================================
# 本物の faster-whisper(入っていてモデルがあるときだけ)
# ============================================================

@unittest.skipUnless(importlib.util.find_spec("faster_whisper"), "faster-whisper が入っていないので飛ばす")
class RealWhisperTest(unittest.TestCase):
    """モデルはダウンロードしない。既にダウンロード済みのとき(voice_test.py を一度動かした後など)だけ試す。
    モデルは環境変数 VOICE_TEST_WHISPER_MODEL で変えられる(既定は settings.WHISPER_MODEL)。"""

    def test_load_and_transcribe_silence(self):
        from voice.transcriber import WhisperEngine
        name = os.environ.get("VOICE_TEST_WHISPER_MODEL", settings.WHISPER_MODEL)
        engine = WhisperEngine(model_name=name, device="auto", local_files_only=True)
        try:
            engine.load()
        except Exception as e:
            self.skipTest(f"モデル {name} を読み込めないので飛ばす({type(e).__name__})")
        self.assertIn(engine.device, ("cuda", "cpu"))
        out = engine.transcribe(np.zeros(RATE, np.float32))
        self.assertIsInstance(out.text, str)
        # 無音から作られた文は、捨てられるか、コマンドなしになる
        cmd, _ = judge(out.text)
        self.assertEqual(cmd.kind, NONE)


if __name__ == "__main__":
    unittest.main()
