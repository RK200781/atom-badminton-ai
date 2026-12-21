# -*- coding: utf-8 -*-
"""打球音の判定(impact_sound.py)のテスト。合成した音だけを使う(本物の打球音で見分けられるかは確かめていない)。"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from impact_sound import RATE, SoundJudge, SoundRing, features, load_examples, main, train  # noqa: E402
from rally_result import HIT, NO_SWING, SWING_MISS, UNKNOWN, RallyEvidence, RallyJudge, RallyResult  # noqa: E402

BASE = 1000.0       # PC の時刻 − StickS3 の時刻


def sound(rng, hit, sec=1.0, at=0.5):
    """ざわつき + 振り切れるほど大きい風切り音。hit なら、その後にガットの響き(決まった高さの音)が残る。"""
    n = int(sec * RATE)
    t = np.arange(n) / RATE
    x = rng.normal(0, 800, n) + rng.normal(0, 60000, n) * np.exp(-((t - at) / 0.03) ** 2)
    if hit:
        d = np.maximum(t - at, 0)
        x += np.where(t >= at, rng.uniform(15000, 30000) * np.exp(-d / 0.08), 0) * np.sin(2 * np.pi * rng.uniform(1200, 1700) * t)
    return np.clip(x, -32768, 32767).astype(np.int16)


def feed(ring, x, t0, rng=None, skip=()):
    """PC の時刻 t0 から始まる音 x を、20ms ずつ、Wi-Fi の遅れを付けて入れる。"""
    for k in range(len(x) // 320):
        t = t0 + k * 0.02
        late = 0.0 if rng is None or k % 7 == 0 else rng.uniform(0, 0.08)
        s = np.zeros(320, np.int16) if k in skip else x[k * 320:(k + 1) * 320]
        ring.feed(s, t + late, (t - BASE) * 1000)


def result(sid, peak, res=UNKNOWN):
    return RallyResult(sid, peak - 1.0, res, "カメラでは決められない", RallyEvidence(swing_peak_t=peak))


class RingTest(unittest.TestCase):
    def test_clip_is_aligned_despite_delay(self):
        rng = np.random.default_rng(0)
        ring, x = SoundRing(), sound(rng, False, 3.0)
        x[x == 0] = 1
        feed(ring, x, 2000.0, rng)
        c = ring.clip(2001.0, 2002.0)
        np.testing.assert_array_equal(c, x[RATE:2 * RATE])

    def test_missing_audio_is_not_used(self):
        ring = SoundRing()
        self.assertIsNone(ring.clip(0.0, 1.0))
        feed(ring, sound(np.random.default_rng(0), True, 3.0), 2000.0, skip=(75,))     # 2001.5 秒のパケットが抜けた
        self.assertIsNone(ring.clip(2001.0, 2002.0))
        self.assertIsNotNone(ring.clip(2000.2, 2001.2))
        self.assertIsNone(ring.clip(2002.5, 2003.5))                                   # まだ届いていない

    def test_restart_clears_and_old_is_dropped(self):
        ring = SoundRing(seconds=1.0)
        feed(ring, sound(np.random.default_rng(0), False, 3.0), 2000.0)
        self.assertLess(len(ring._blocks), 55)
        ring.feed(np.ones(320, np.int16), 2003.0, 5.0)
        self.assertEqual(len(ring._blocks), 1)


class LearnTest(unittest.TestCase):
    def examples(self, n, seed=1, same=False):
        rng = np.random.default_rng(seed)
        return [(features(sound(rng, (not same) and k < n)), HIT if k < n else SWING_MISS) for k in range(2 * n)]

    def test_learns_clear_difference(self):
        model, check = train(self.examples(config.SOUND_MIN_EACH))
        self.assertIsNotNone(model)
        self.assertTrue(check.usable, check.describe())

    def test_not_used_when_too_few_or_not_separable(self):
        model, check = train(self.examples(config.SOUND_MIN_EACH - 1))
        self.assertIsNone(model)
        self.assertIn("仮の基準", check.describe())
        n = 2 * (config.SOUND_MIN_EACH - 1)
        self.assertEqual((check.default_right, check.default_said), (n, n))
        model, check = train(self.examples(30, same=True))          # 当たりも空振りも同じ音
        self.assertIsNone(model)
        self.assertIn("判定に使いません", check.describe())
        self.assertIsNone(train([])[0])


class JudgeTest(unittest.TestCase):
    def play(self, judge, ring, rng, sid, hit, res=UNKNOWN):
        t0 = 2000.0 + sid * 7.0
        feed(ring, sound(rng, hit, 2.0, at=1.0), t0, rng)
        return judge.refine(result(sid, t0 + 1.0, res))

    def test_collects_then_judges_and_reloads(self):
        rng, ring = np.random.default_rng(2), SoundRing()
        with tempfile.TemporaryDirectory() as d:
            session = Path(d) / "s1"
            session.mkdir()
            j = SoundJudge(ring, session)
            n = config.SOUND_MIN_EACH
            with open(session / "rally.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["発射番号", "出どころ", "結果"])
                for sid in range(1, 2 * n + 1):
                    hit = sid % 2 == 0
                    if sid % 3 == 0:                                    # J/K が音の処理より先のこともある
                        j.set_label(sid, HIT if hit else SWING_MISS)
                    r = self.play(j, ring, rng, sid, hit)                # 集めている間は、仮の基準で決める
                    self.assertEqual((r.result, r.provisional), (HIT if hit else SWING_MISS, True))
                    j.set_label(sid, HIT if hit else SWING_MISS)
                    w.writerow([sid, "人", HIT if hit else SWING_MISS])
            self.assertTrue(j.check.usable, j.check.describe())
            r = self.play(j, ring, rng, 90, True)
            self.assertEqual(r.result, HIT)
            self.assertIn("当たりらしさ", r.reason)
            self.assertFalse(r.provisional)
            self.assertEqual(self.play(j, ring, rng, 91, False).result, SWING_MISS)
            self.assertEqual(self.play(j, ring, rng, 92, False, HIT).result, HIT)          # カメラで決まった球は変えない
            self.assertEqual(len(list((session / "sounds").glob("*.wav"))), 2 * n + 3)
            again = SoundJudge(SoundRing(), None, load_examples(Path(d)))                  # 次の起動でも覚えている
            self.assertTrue(again.check.usable)
            self.assertEqual((again.check.hits, again.check.misses), (n, n))
            self.assertEqual(main(["--practice-dir", d]), 0)

    def test_inseparable_labels_stop_sound(self):
        """正解を集めても見分けられなければ、仮の基準にも戻さない。"""
        rng = np.random.default_rng(3)
        ex = [(features(sound(rng, True)), HIT if k % 2 else SWING_MISS) for k in range(40)]
        ring = SoundRing()
        self.assertEqual(self.play(SoundJudge(ring, None, ex), ring, rng, 1, True).result, UNKNOWN)

    def test_no_swing_and_errors_keep_camera_result(self):
        j = SoundJudge(SoundRing())
        r = RallyResult(1, 0.0, NO_SWING, "")
        self.assertIs(j.refine(r), r)
        r = result(2, 5.0)
        self.assertIs(j.refine(r), r)                       # 音がない
        j.ring = SimpleNamespace(clip=lambda a, b: 1 / 0)
        self.assertIs(j.refine(r), r)
        self.assertIn("使えなくなりました", j.screen_text())

    def test_rally_judge_uses_sound(self):
        calls = []
        rj = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
        rj.sound = SimpleNamespace(refine=lambda r: RallyResult(r.shot_id, r.fire_t, HIT, "音", r.evidence),
                                   set_label=lambda *a: calls.append(a))
        rj.add_match(SimpleNamespace(shot_id=1, fire_t=0.0, reason="",
                                     swing=SimpleNamespace(peak_t=1.0, peak_gyro_dps=1500.0)), 1.0)
        [r] = rj.poll(10.0)
        self.assertEqual((r.result, rj.final(1)), (HIT, HIT))
        rj.set_human(1, SWING_MISS)
        self.assertEqual(calls, [(1, SWING_MISS)])


class VoiceLabelTest(unittest.TestCase):
    def judge(self):
        rj = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
        for sid, t in ((1, 10.0), (2, 17.0)):
            rj.on_event("発射", sid, "", t)
        return rj

    def test_label_goes_to_shot_before_speech(self):
        import auto_main
        rj, beeps = self.judge(), []
        voice = SimpleNamespace(beep=beeps.append)
        say = lambda label, t: auto_main.handle_rally_voice(                                    # noqa: E731
            rj, SimpleNamespace(rally=label, said_t=t, whisper=SimpleNamespace(text="x")), voice)
        say(SWING_MISS, 16.5)                       # 認識が終わるのは次の発射の後でも、言ったのは 1 球目の後
        say(HIT, 19.0)
        say(HIT, 5.0)                               # まだ発射していない
        say("", 19.0)
        self.assertEqual(rj.human, {1: SWING_MISS, 2: HIT})
        self.assertEqual(beeps, [2, 1])
        rj.reset_user(2)
        say(HIT, 19.0)                              # 前の利用者の球には付けない
        self.assertEqual(rj.human, {})

    def test_provisional_is_not_used_for_advice(self):
        rj = self.judge()
        rj.auto[1] = RallyResult(1, 10.0, HIT, "音", provisional=True)
        rj.auto[2] = RallyResult(2, 17.0, HIT, "音")
        self.assertEqual((rj.final(1), rj.trusted(1), rj.trusted(2)), (HIT, UNKNOWN, HIT))
        rj.set_human(1, HIT)
        self.assertEqual(rj.trusted(1), HIT)

    def test_words(self):
        from voice.commands import NONE, classify, rally_label
        for text, want in (("当たり。", HIT), ("あたり!", HIT), ("空振り", SWING_MISS), ("空振り、空振り", SWING_MISS),
                           ("見送り", NO_SWING), ("空振りはどう直すの", ""), ("当たり前", ""), ("", "")):
            self.assertEqual(rally_label(text), want, text)
            self.assertEqual(classify(text).kind, NONE)

    def test_assistant_passes_label_but_not_echo_or_ptt(self):
        from test_voice_live import FakePipeline, FakePlayer, whisper
        from voice.assistant import VoiceAssistant
        player = FakePlayer()
        a = VoiceAssistant(FakePipeline(), player=player)
        w = whisper("none", "空振り", end=20.0, sec=1.0)
        item = a._on_whisper(w)
        self.assertEqual((item.rally, item.said_t), (SWING_MISS, 19.0))
        self.assertEqual(a._on_whisper(whisper("none", "当たり当たり", end=20.0, sec=15.0)).rally, "")  # どの球か分からない
        player.sound_between = lambda t0, t1: True          # Gemini の「空振り」をマイクが拾った
        self.assertEqual(a._on_whisper(w).rally, "")
        player.sound_between = lambda t0, t1: False
        a._ptt_open_t = 1.0                                 # Gemini に話しかけている途中
        self.assertEqual(a._on_whisper(w).rally, "")


class PipelineTest(unittest.TestCase):
    def test_sound_listener_error_does_not_stop_voice(self):
        from voice.pipeline import VoicePipeline
        p = VoicePipeline(engine=SimpleNamespace(model_name="fake", device=None), protocol="tcp", port=0, host="127.0.0.1")
        got = []
        p.sound_listener = lambda *a: got.append(a)
        p._on_audio(np.zeros(320, np.int16), 1.0, 20)
        self.assertEqual(got[0][1:], (1.0, 20))
        p.sound_listener = lambda *a: 1 / 0
        with self.assertLogs("voice.pipeline", level="WARNING"):
            p._on_audio(np.zeros(320, np.int16), 1.0, 20)
        self.assertIsNone(p.sound_listener)


if __name__ == "__main__":
    unittest.main()
