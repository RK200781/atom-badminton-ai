# -*- coding: utf-8 -*-
"""声かけ(段階4):発射の結果などを、いつ Gemini Live に知らせるかを決める。どう言うかは Gemini Live に任せる。

    coach = Coach()
    coach.on_rally(result_str, now)                  # 段階3の判定(hit / swing_miss / no_swing / unknown)
    coach.on_fire(now)
    coach.on_feeder(shuttle_detected, auto_firing, now)
    notice = coach.next_notice(now, can_send)        # 送ってよいときに、送る知らせ(なければ None)

知らせること:
    ・hit(打ち返せた)、swing_miss(空振り)。続けて打ち返せた回数が 3・5・10…になったら、その数も入れる
    ・自動発射の間、発射の後にシャトルの検知なしが COACH_REFILL_AFTER_SEC 続いた → 補充が必要(1 回知らせたら、
      補充されるまで COACH_REFILL_REPEAT_SEC 空ける。選手や Gemini が話している間は、終わるのを待って送る)
    ・no_swing と unknown は知らせない(no_swing は連続を切る。unknown は連続を変えない)
言いすぎを防ぐ:知らせの間を COACH_MIN_INTERVAL_SEC 空ける。COACH_MAX_AGE_SEC より古い結果は送らない(捨てる)。
COACH_BATCH_SHOTS が 2 以上なら、その球数ごとにまとめて知らせる。

文は決まった形(例:「[システム通知] 結果=打ち返し成功 連続=3」)。通信・時計には触らない(時刻は引数で渡す)。
"""

from dataclasses import dataclass
from typing import List, Optional

import config
from voice import settings as voice_settings

HIT, SWING_MISS, NO_SWING, UNKNOWN = "hit", "swing_miss", "no_swing", "unknown"
KIND_RESULT = "result"
KIND_REFILL = "refill"


@dataclass
class CoachNotice:
    kind: str           # KIND_RESULT / KIND_REFILL
    text: str
    created_t: float


def notice_text(body: str) -> str:
    return f"{voice_settings.NOTICE_PREFIX} {body}"


class Coach:
    def __init__(self, min_interval_sec: float = config.COACH_MIN_INTERVAL_SEC,
                 max_age_sec: float = config.COACH_MAX_AGE_SEC, streaks=config.COACH_STREAKS,
                 batch_shots: int = config.COACH_BATCH_SHOTS, refill_after_sec: float = config.COACH_REFILL_AFTER_SEC,
                 refill_repeat_sec: float = config.COACH_REFILL_REPEAT_SEC):
        self.min_interval_sec = min_interval_sec
        self.max_age_sec = max_age_sec
        self.streaks = tuple(streaks)
        self.batch_shots = max(1, int(batch_shots))
        self.refill_after_sec = refill_after_sec
        self.refill_repeat_sec = refill_repeat_sec
        self.streak = 0
        self.best_streak = 0
        self._batch: List[str] = []
        self._pending: List[CoachNotice] = []
        self._last_sent = None
        self._last_fire = None
        self._absent_since = None
        self._refill_sent_at = None
        self.sent = 0
        self.dropped = 0

    # ---- 出来事 ----

    def on_rally(self, result: str, now: float) -> None:
        if result == HIT:
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
        elif result in (SWING_MISS, NO_SWING):
            self.streak = 0
        if result not in (HIT, SWING_MISS):
            return
        if self.batch_shots > 1:
            self._batch.append(result)
            if len(self._batch) < self.batch_shots:
                return
            hits, misses = self._batch.count(HIT), self._batch.count(SWING_MISS)
            self._batch = []
            body = f"直近{hits + misses}球 打ち返し成功={hits} 空振り={misses}"
        else:
            body = "結果=打ち返し成功" if result == HIT else "結果=空振り"
        if result == HIT and self._is_milestone(self.streak):
            body += f" 連続={self.streak}"
        self._pending = [n for n in self._pending if n.kind != KIND_RESULT]    # 新しい結果だけを残す
        self._pending.append(CoachNotice(KIND_RESULT, notice_text(body), now))

    def on_fire(self, now: float) -> None:
        self._last_fire = now

    def on_feeder(self, shuttle_detected: Optional[bool], auto_firing: bool, now: float) -> None:
        if shuttle_detected:
            self._absent_since = None
            self._refill_sent_at = None             # 補充された
            self._pending = [n for n in self._pending if n.kind != KIND_REFILL]
            return
        if not auto_firing or shuttle_detected is None or self._last_fire is None:
            self._absent_since = None
            return
        if self._absent_since is None:
            self._absent_since = max(now, self._last_fire)
        if now - self._absent_since < self.refill_after_sec:
            return
        if self._refill_sent_at is not None and now - self._refill_sent_at < self.refill_repeat_sec:
            return
        if not any(n.kind == KIND_REFILL for n in self._pending):
            self._pending.append(CoachNotice(KIND_REFILL, notice_text("シャトル切れ=補充が必要"), now))

    def reset_user(self) -> None:
        """利用者が変わった:連続の数と、まだ送っていない結果を消す(シャトルの補充の知らせは残す)。"""
        self.streak = self.best_streak = 0
        self._batch = []
        self._pending = [n for n in self._pending if n.kind != KIND_RESULT]

    def reset_batch(self) -> None:
        self._batch = []

    # ---- 送る ----

    def next_notice(self, now: float, can_send: bool) -> Optional[CoachNotice]:
        """今送る知らせ。古い結果はここで捨てる。送ったものとして数える(送れなかったら sent_failed を呼ぶ)。"""
        fresh = []
        for n in self._pending:
            if n.kind == KIND_RESULT and now - n.created_t > self.max_age_sec:
                self.dropped += 1
            else:
                fresh.append(n)
        self._pending = fresh
        if not can_send or not self._pending:
            return None
        if self._last_sent is not None and now - self._last_sent < self.min_interval_sec:
            return None
        refill = [n for n in self._pending if n.kind == KIND_REFILL]
        n = refill[0] if refill else self._pending[0]       # 補充の知らせを先に
        self._pending.remove(n)
        self._last_sent = now
        self.sent += 1
        if n.kind == KIND_REFILL:
            self._refill_sent_at = now
        return n

    def sent_failed(self, notice: CoachNotice) -> None:
        """送れなかった(つながっていない)。結果は捨てる(後からまとめて送らない)。補充はまた知らせる。"""
        self.sent -= 1
        self.dropped += 1
        if notice.kind == KIND_REFILL:
            self._refill_sent_at = None

    def _is_milestone(self, n: int) -> bool:
        if n in self.streaks:
            return True
        top = max(self.streaks) if self.streaks else 0
        return top > 0 and n > top and n % top == 0
