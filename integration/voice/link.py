# -*- coding: utf-8 -*-
"""Gemini Live と安全策(Whisper のスタート・ストップだけ)のどちらで動くかを決める(通信もスレッドも扱わない)。

    ONLINE   :Gemini Live で会話する。「スタート」は Gemini に任せる。「ストップ」は Whisper でも常に受け付ける
    FALLBACK :安全策。Whisper で「スタート」「ストップ」だけ使える(会話はしない)

切り替え(2026-12-09 に決めた方針。秒数は**仮の値**で、実測してから決める:GitHub issue #5):
    ・接続が切れた・エラー                                  → すぐ FALLBACK(「接続が切れました」)
    ・Whisper が文を聞き取ったのに、話し終わってから
      LINK_NO_REPLY_SEC 秒、Gemini から何も来ない           → FALLBACK(「接続が切れました」)、つなぎ直す
      (「何も来ない」= Gemini の聞き取りの文字起こしも、返事も、関数の呼び出しもない)
    ・FALLBACK で、LINK_RECOVER_STABLE_SEC 秒つながり続けた → ONLINE(「接続が戻りました」)
    ・予定どおりの切断(GoAway。約 10 分ごと)は、すぐつなぎ直すので切り替えない
    ・起動してから(または StickS3 の音声が戻ってから)つながらないまま LINK_NO_REPLY_SEC 秒たった
      → 1 回だけ知らせる(「ジェミニにつながりません…」)
    ・初めてつながったときは、知らせずに ONLINE にする
    ・StickS3 の音声が届かないので自分から切った(IDLE)→ 知らせずに FALLBACK。音声が戻って、つながったら
      知らせずに ONLINE に戻す(選手がラケットを置いていただけなので、知らせはうるさいだけ)

返事までの時間(話し終わり → Gemini の返事が届き始めるまで)も測る(issue #5 で秒数を決めるため)。
"""

import collections
from dataclasses import dataclass

from . import settings
from .commands import normalize

ONLINE = "gemini"
FALLBACK = "fallback"
MODE_LABELS = {ONLINE: "Gemini Live", FALLBACK: "安全策(Whisper でスタート・ストップだけ)"}


# 聞き取りは来たが返事がまだのとき、返事までの時間を測るために待つ秒数
LATENCY_WAIT_SEC = 30.0


@dataclass
class _Pending:
    start: float
    end: float
    text: str
    answered: bool = False      # Gemini から何か来た(聞き取りの文字起こしでもよい)
    replied: bool = False       # 返事が届き始めた


@dataclass
class LinkChange:
    mode: str                   # 切り替わった後(知らせだけのときは今のまま)
    reason: str
    announce: str = ""          # VOICEVOX で言う文(なければ "")
    reconnect: bool = False     # つなぎ直すか


class LinkMonitor:
    def __init__(self, no_reply_sec: float = settings.LINK_NO_REPLY_SEC,
                 recover_sec: float = settings.LINK_RECOVER_STABLE_SEC,
                 min_chars: int = settings.LINK_MIN_TEXT_CHARS):
        self.no_reply_sec = no_reply_sec
        self.recover_sec = recover_sec
        self.min_chars = min_chars
        self.mode = FALLBACK
        self.reason = "Gemini Live に接続中"
        self.ever_online = False
        self.connected = False
        self.connected_since = None
        self.last_reply_latency = None      # 直近の、話し終わり → 返事まで(秒)
        self.latencies = collections.deque(maxlen=50)
        self.latency_count = 0              # 測った回数(新しく測れたかを見るため)
        self._activity = collections.deque(maxlen=200)      # Gemini から何か来た時刻
        self._replies = collections.deque(maxlen=200)       # 返事が届き始めた時刻
        self._pending = None        # _Pending:返事を待っている発話
        self._connect_deadline = None   # この時刻までにつながらなければ「つながりません」と知らせる
        self._quiet_online = True       # 次につながったとき、知らせずに ONLINE にする(初めて・音声が戻ったとき)
        self.idle = False               # StickS3 の音声が届かないので、つながずに待っている

    def start(self, now: float) -> None:
        self._connect_deadline = now + self.no_reply_sec

    # ---- StickS3 の音声の有無(Gemini Live が自分で切った・つなぎにいく) ----

    def on_idle(self, now: float, reason: str):
        self.idle = True
        self.connected, self.connected_since = False, None
        self._pending = None
        self._connect_deadline = None
        self._quiet_online = True
        self.mode, self.reason = FALLBACK, reason
        return None

    def on_active(self, now: float):
        self.idle = False
        self._connect_deadline = now + self.no_reply_sec
        self.reason = "Gemini Live に接続中"
        return None

    # ---- Gemini Live のイベント ----

    def on_connected(self, now: float):
        self.connected, self.connected_since = True, now
        self._connect_deadline = None
        self.ever_online = True
        if self._quiet_online:
            self._quiet_online = False
            return self._switch(ONLINE, "Gemini Live につながりました")
        return None

    def on_disconnected(self, now: float, reason: str, planned: bool = False):
        self.connected, self.connected_since = False, None
        if planned:
            return None
        self._pending = None
        if self.mode == ONLINE:
            return self._switch(FALLBACK, f"接続が切れました({reason})", settings.ANNOUNCE_LOST)
        self.reason = (f"Gemini Live をつなぎ直しています({reason})" if self.ever_online
                       else f"Gemini Live に接続できません({reason})")
        return None

    def on_activity(self, now: float, reply: bool = False) -> None:
        """Gemini から何か来た(聞き取りの文字起こし・返事・関数の呼び出し)。reply は返事の始まり。"""
        self._activity.append(now)
        if reply:
            self._replies.append(now)

    # ---- Whisper ----

    def on_user_speech(self, speech_start: float, speech_end: float, text: str) -> None:
        """Whisper が文を聞き取った(捨てた文は渡さない)。Gemini から何か来るのを待つ。"""
        if self.mode != ONLINE or len(normalize(text)) < self.min_chars:
            return
        if self._pending is not None and not self._pending.answered:
            return      # 前の発話への返事をまだ待っている(早い方の期限で判断する)
        self._pending = _Pending(speech_start, speech_end, text)
        self._check(self._pending)

    def forget_speech(self) -> None:
        """返事を待つのをやめる(利用者が変わって、会話を新しくするとき)。"""
        self._pending = None

    # ---- 毎周期 ----

    def tick(self, now: float):
        changes = []
        p = self._pending
        if p is not None:
            self._check(p)
            if p.replied:
                self._pending = None
            elif p.answered:
                if now - p.end >= LATENCY_WAIT_SEC:     # 聞こえてはいたが返事はなかった(返事までの時間は測れない)
                    self._pending = None
            elif now - p.end >= self.no_reply_sec:
                self._pending = None
                if self.mode == ONLINE:
                    # つなぎ直すので、つながり直してから数え直す(今の接続のままでは戻さない)
                    self.connected, self.connected_since = False, None
                    changes.append(self._switch(
                        FALLBACK, f"「{p.text}」の後 {self.no_reply_sec:.0f} 秒、Gemini から何も来ない",
                        settings.ANNOUNCE_LOST, reconnect=True))
        if self.mode == FALLBACK and self.ever_online and self.connected \
                and now - self.connected_since >= self.recover_sec:
            changes.append(self._switch(ONLINE, f"{self.recover_sec:.0f} 秒つながり続けた", settings.ANNOUNCE_BACK))
        if self._connect_deadline is not None and not self.connected and now >= self._connect_deadline:
            self._connect_deadline = None
            self._quiet_online = False      # つながったら「戻りました」と知らせる
            changes.append(LinkChange(self.mode, self.reason, settings.ANNOUNCE_NO_CONNECT))
        return changes

    # ---- 内部 ----

    def _check(self, p: "_Pending") -> None:
        """話し始めより後に Gemini から何か来たか。返事が来ていれば、返事までの時間を記録する。"""
        if not p.answered and any(t >= p.start for t in self._activity):
            p.answered = True
        if not p.replied:
            reply = next((t for t in self._replies if t >= p.start), None)
            if reply is not None:
                p.answered = p.replied = True
                self.last_reply_latency = reply - p.end
                self.latencies.append(self.last_reply_latency)
                self.latency_count += 1

    def _switch(self, mode, reason, announce="", reconnect=False) -> LinkChange:
        self.mode, self.reason = mode, reason
        return LinkChange(mode, reason, announce, reconnect)
