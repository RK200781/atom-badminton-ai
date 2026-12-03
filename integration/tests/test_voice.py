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
        p = VoicePipeline(port=0, host="127.0.0.1", engine=engine)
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
