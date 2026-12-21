# -*- coding: utf-8 -*-
"""打球音による「当たった / 空振り」の判定。ラケットの StickS3 のマイクの音を使う(ファームウェアの変更はいらない)。

    ring = SoundRing();  pipeline.sound_listener = ring.feed       # 受信スレッドから、届いた音をためる
    sound = SoundJudge(ring, session_dir, load_examples(practice_dir))
    result = sound.refine(result)        # RallyJudge から:カメラで「判定できない」だった球を、音で決める
    sound.set_label(shot_id, "hit")      # J/K:人の正解から見分け方を覚える

**最初は仮の基準(default_rule)で判定する。** 6 球の音から決めた値なので、間違うことがある(結果に provisional を付け、
アドバイスの数字には入れない)。スイングのピークの前後の音を残し、正解(声の「当たり」「空振り」か、J・K キー)が
それぞれ SOUND_MIN_EACH 球集まったら、正解から覚えた見分け方に替える。覚えた見分け方を使うのは、次のときだけ
(足りなければ、音では判定しない。仮の基準にも戻さない):
    ・1 球ずつ抜いて当てる確かめで、「当たり」「空振り」と言ったもののうち SOUND_MIN_PRECISION 以上が正しく、
      SOUND_MIN_DECIDED 以上の球に答えられる
覚えた後も、自信のない球(SOUND_SURE 未満)は「判定できない」のまま。

分かるのは「当たったか」まで。前に飛んだか、コートに入ったかは分からない。
音は 1 球につき約 1 秒だけ、この PC の practice_logs/<セッション>/sounds/ に残す(Git の管理外。外部には送らない)。

    python impact_sound.py               # 集まった数と、確かめの成績を出す
"""

import argparse
import collections
import csv
import logging
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from rally_result import HIT, SWING_MISS, UNKNOWN

log = logging.getLogger("launcher.sound")

RATE = 16000
FRAME, HOP = 512, 80                # 32ms の枠を 5ms ずつずらす(響きの高さを見分けられる長さ)
FEATURES = ("余韻_dB", "当たり直後_dB", "響きの鋭さ_dB", "突き出し_dB", "高い音の割合_dB")
CSV_NAME = "sound.csv"
COLUMNS = ["発射番号", "スイングのピーク", *FEATURES, "推定"]


# ============================================================
# 音をためる
# ============================================================

class SoundRing:
    """届いた音を数秒ためる。StickS3 の時刻で並べ、IMU と同じく「遅れが一番小さかったパケット」で PC の時刻に直す。"""

    def __init__(self, seconds: float = config.SOUND_BUFFER_SEC):
        self.seconds = seconds
        self._lock = threading.Lock()
        self._blocks = collections.deque()      # (StickS3 の時刻 [秒]、受け取った時刻 − StickS3 の時刻、音)

    def feed(self, samples, recv_time: float, stick_ms: float) -> None:
        t, off = stick_ms / 1000.0, recv_time - stick_ms / 1000.0
        with self._lock:
            if self._blocks:
                last_t, last_off, _ = self._blocks[-1]
                if t < last_t - 0.5 or abs(off - last_off) > 2.0:      # 再起動・別のラケット・長い途切れ
                    self._blocks.clear()
            self._blocks.append((t, off, np.asarray(samples, np.int16)))
            while self._blocks[0][0] < t - self.seconds:
                self._blocks.popleft()

    def clip(self, t0: float, t1: float) -> Optional[np.ndarray]:
        """PC の時刻 t0〜t1 の音。途中が抜けていれば None(抜けた所に打球音があったかもしれないため)。"""
        with self._lock:
            blocks = list(self._blocks)
        if not blocks:
            return None
        offset = min(off for _, off, _ in blocks)
        n = int(round((t1 - t0) * RATE))
        out, have = np.zeros(n, np.int16), np.zeros(n, bool)
        for t, _, s in blocks:
            i = int(round((t + offset - t0) * RATE))
            a, b = max(i, 0), min(i + len(s), n)
            if a < b and s.any():               # 全部 0 は、抜けを無音で埋めたもの
                out[a:b], have[a:b] = s[a - i:b - i], True
        # パケットの時刻の揺れで空く、数 ms のすき間は許す
        gaps = np.flatnonzero(np.diff(np.concatenate(([True], have, [True])).astype(int)))
        if any(e - s > RATE * 0.015 for s, e in zip(gaps[::2], gaps[1::2])):
            return None
        return out


# ============================================================
# 音の特徴
# ============================================================

def features(clip: np.ndarray, center_sec: float = config.SOUND_CLIP_SEC) -> List[float]:
    """スイングのピーク(clip の頭から center_sec)の前後の音の特徴。

    当たると、ガットの響き(決まった高さの音)が 0.2 秒ほど残る。空振りでも、振った瞬間は風切り音でマイクが振り切れるので、
    瞬間の大きさでは見分けられない。**振った後に響きが残るか**を主に見る(振る前の静かなときとの差)。
    """
    x = np.asarray(clip, float) / 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP] * np.hanning(FRAME)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freq = np.fft.rfftfreq(FRAME, 1 / RATE)
    t = (np.arange(len(power)) * HOP + FRAME / 2) / RATE - center_sec
    ring = (freq >= 700) & (freq < 4000)
    mid = 10 * np.log10(power[:, ring].sum(axis=1) + 1e-7)
    hi = 10 * np.log10(power[:, freq >= 2000].sum(axis=1) + 1e-7)
    lo = 10 * np.log10(power[:, (freq >= 200) & (freq < 700)].sum(axis=1) + 1e-7)
    before = t < -0.15
    tail = (t >= 0.10) & (t < 0.20)
    near = np.flatnonzero(np.abs(t) <= config.SOUND_SEARCH_SEC)
    i = near[np.argmax(hi[near])]
    spectrum = power[tail][:, ring].mean(axis=0) + 1e-12
    quiet = np.median(mid[before])
    return [float(v) for v in (np.median(mid[tail]) - quiet, np.median(mid[(t >= 0.05) & (t < 0.10)]) - quiet,
                               10 * np.log10(spectrum.max() / np.median(spectrum)),
                               hi[i] - np.median(hi[before]), hi[i] - lo[i])]


# ============================================================
# 見分け方(正解から覚える)
# ============================================================

def _fit(x: np.ndarray, y: np.ndarray):
    """ロジスティック回帰(重みを小さく保つ。当たり・空振りの数の偏りはならす)。"""
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = np.column_stack([(x - mean) / std, np.ones(len(x))])
    weight = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    ridge = np.diag([1.0] * x.shape[1] + [1e-3])
    w = np.zeros(z.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        grad = z.T @ (weight * (p - y)) + ridge @ w
        w = w - np.linalg.solve((z * (weight * p * (1 - p))[:, None]).T @ z + ridge, grad)
    return mean, std, w


def _prob(model, f) -> float:
    mean, std, w = model
    s = float(np.dot((np.asarray(f) - mean) / std, w[:-1]) + w[-1])
    return float(1 / (1 + np.exp(-np.clip(s, -30, 30))))


def decide(p: float) -> str:
    if p >= config.SOUND_SURE:
        return HIT
    return SWING_MISS if p <= 1 - config.SOUND_SURE else UNKNOWN


def default_rule(f) -> str:
    """正解が集まるまでの仮の基準。振った後に、ガットの響きが残れば当たり、残らなければ空振り。"""
    tail, _, tone, _, _ = f
    if tail >= config.SOUND_DEFAULT_HIT_DB and tone >= config.SOUND_DEFAULT_TONE_DB:
        return HIT
    return SWING_MISS if tail <= config.SOUND_DEFAULT_MISS_DB else UNKNOWN


@dataclass
class Check:
    """集まった数と、1 球ずつ抜いて当てる確かめの成績。"""
    hits: int = 0
    misses: int = 0
    decided: float = 0.0            # 答えられた割合
    hit_precision: float = 0.0      # 「当たり」と言ったもののうち、正しかった割合
    miss_precision: float = 0.0
    default_right: int = 0          # 仮の基準で答えて、正解と合っていた数
    default_said: int = 0           # 仮の基準で答えた数(正解のある球だけ)

    @property
    def enough(self) -> bool:
        return min(self.hits, self.misses) >= config.SOUND_MIN_EACH

    @property
    def usable(self) -> bool:
        return (self.enough and self.decided >= config.SOUND_MIN_DECIDED
                and min(self.hit_precision, self.miss_precision) >= config.SOUND_MIN_PRECISION)

    def describe(self) -> str:
        count = f"当たり {self.hits}・空振り {self.misses}"
        if not self.enough:
            score = f"、正解と合った {self.default_right}/{self.default_said}" if self.default_said else ""
            return (f"仮の基準で判定中(正解 {count}{score}。それぞれ {config.SOUND_MIN_EACH} 球で覚え直す。"
                    "「当たり」「空振り」と言うか J/K)")
        score = (f"{count}、確かめ:当たりの正しさ {self.hit_precision:.0%}・空振りの正しさ {self.miss_precision:.0%}"
                 f"・答えられた球 {self.decided:.0%}")
        return f"判定に使っています({score})" if self.usable else f"まだ見分けられないので、判定に使いません({score})"


def train(examples: List[Tuple[List[float], str]]):
    """[(特徴, "hit"/"swing_miss")] → (見分け方 or None, Check)。成績が足りなければ見分け方は None。"""
    y = np.array([1.0 if label == HIT else 0.0 for _, label in examples])
    check = Check(int(y.sum()), int(len(y) - y.sum()))
    if not check.enough:
        said = [(default_rule(f), label) for f, label in examples]
        check.default_said = sum(s != UNKNOWN for s, _ in said)
        check.default_right = sum(s == label for s, label in said)
        return None, check
    x = np.array([f for f, _ in examples], float)
    said = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        said.append(decide(_prob(_fit(x[keep], y[keep]), x[i])))
    right = {k: [y[i] == (k == HIT) for i, s in enumerate(said) if s == k] for k in (HIT, SWING_MISS)}
    check.decided = sum(s != UNKNOWN for s in said) / len(said)
    check.hit_precision = float(np.mean(right[HIT])) if right[HIT] else 0.0
    check.miss_precision = float(np.mean(right[SWING_MISS])) if right[SWING_MISS] else 0.0
    return (_fit(x, y) if check.usable else None), check


def load_examples(practice_dir: Path) -> List[Tuple[List[float], str]]:
    """これまでの練習の、音の特徴と人の正解(J/K)。読めない記録は飛ばす。"""
    out = []
    for path in sorted(Path(practice_dir).glob(f"*/{CSV_NAME}")):
        try:
            with open(path.parent / "rally.csv", newline="", encoding="utf-8-sig") as f:
                labels = {r["発射番号"]: r["結果"] for r in csv.DictReader(f) if r["出どころ"] == "人"}
            with open(path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if FEATURES[0] in r and labels.get(r["発射番号"]) in (HIT, SWING_MISS):   # 特徴が古い版の記録は使わない
                        out.append(([float(r[k]) for k in FEATURES], labels[r["発射番号"]]))
        except (OSError, KeyError, ValueError, TypeError) as e:
            log.warning("打球音の記録を読めませんでした(%s): %s", path, e)
    return out


# ============================================================
# 自動版から使う
# ============================================================

class SoundJudge:
    def __init__(self, ring: SoundRing, directory: Optional[Path] = None, examples=()):
        """directory:このセッションの記録のフォルダ(None なら残さない)。examples:これまでの正解(load_examples)。"""
        self.ring = ring
        self.dir = None if directory is None else Path(directory)
        self._past = list(examples)
        self._features: Dict[int, List[float]] = {}
        self._labels: Dict[int, str] = {}
        self.error = ""
        self.model, self.check = train(self._past)
        self.last_note = ""

    def set_label(self, shot_id: int, result: str) -> None:
        self._labels[shot_id] = result
        if shot_id in self._features:
            self._retrain()

    def refine(self, result):
        """RallyResult を受け取り、カメラで判定できず、音ではっきりしていれば、音の判定にして返す。"""
        if self.error:
            return result
        try:
            return self._refine(result)
        except Exception as e:      # 音の不具合で、カメラの判定を止めない
            self.error = f"{type(e).__name__}: {e}"
            log.error("打球音の判定でエラー(%s)。打球音を使うのをやめます。", self.error)
            return result

    def _refine(self, result):
        peak, sid = result.evidence.swing_peak_t, result.shot_id
        if peak is None:
            return result
        sec = config.SOUND_CLIP_SEC
        clip = self.ring.clip(peak - sec, peak + sec)
        if clip is None:
            self.last_note = f"#{sid} 音が途切れていた"
            log.info("打球音 #%d: 音が途切れていたので使いません。", sid)
            return result
        f = features(clip)
        self._features[sid] = f
        p = None if self.model is None else _prob(self.model, f)
        self._save(sid, peak, clip, f, p)
        self.last_note = f"#{sid} 余韻 {f[0]:.0f}dB・鋭さ {f[2]:.0f}dB" + ("" if p is None else f"・当たりらしさ {p:.0%}")
        log.info("打球音 %s", self.last_note)
        if sid in self._labels:
            self._retrain()         # 音より先に J/K が押されていた
        provisional = not self.check.enough
        if result.result != UNKNOWN or (p is None and not provisional):
            return result
        said = default_rule(f) if provisional else decide(p)
        if said == UNKNOWN:
            return result
        why = "打球音があった" if said == HIT else "スイングのときに打球音がなかった"
        return replace(result, result=said, provisional=provisional,
                       reason=f"{why}(音。" + ("仮の基準)" if provisional else f"当たりらしさ {p:.0%})"))

    def _retrain(self) -> None:
        now = [(f, self._labels[s]) for s, f in self._features.items() if self._labels.get(s) in (HIT, SWING_MISS)]
        was = (self.check.enough, self.check.usable)
        self.model, self.check = train(self._past + now)
        if (self.check.enough, self.check.usable) != was:
            log.warning("打球音: %s", self.check.describe())

    def _save(self, sid, peak, clip, f, p) -> None:
        if self.dir is None:
            return
        try:
            from voice.wav_io import write_wav
            (self.dir / "sounds").mkdir(parents=True, exist_ok=True)
            write_wav(self.dir / "sounds" / f"shot{sid:03d}.wav", clip)
            path = self.dir / CSV_NAME
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as out:
                w = csv.writer(out)
                if new:
                    w.writerow(COLUMNS)
                w.writerow([sid, f"{peak:.6f}", *(f"{v:.2f}" for v in f), "" if p is None else f"{p:.3f}"])
        except OSError as e:
            log.error("打球音を保存できませんでした: %s(判定は続けます)", e)
            self.dir = None

    def screen_text(self) -> str:
        if self.error:
            return f"打球音: 使えなくなりました({self.error})"
        return f"打球音: {self.check.describe()}" + (f"  {self.last_note}" if self.last_note else "")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="打球音の見分け方の成績(何も書き換えない)")
    p.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR)
    examples = load_examples(p.parse_args(argv).practice_dir)
    print(train(examples)[1].describe())
    for k, name in enumerate(FEATURES):
        meds = [np.median([f[k] for f, label in examples if label == want]) if any(l == want for _, l in examples)
                else float("nan") for want in (HIT, SWING_MISS)]
        print(f"  {name}: 当たりの中央値 {meds[0]:.1f} / 空振りの中央値 {meds[1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
