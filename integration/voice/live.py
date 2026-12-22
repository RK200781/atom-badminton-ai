# -*- coding: utf-8 -*-
"""Gemini Live との会話(声をそのまま送り、声で返事をもらう。auto_main.py --voice で使う)。

    live = GeminiLive(load_gemini_config(), on_audio_out=player.play_pcm16, on_interrupted=player.clear)
    live.start()                         # 別スレッドで asyncio を動かし、つながるまで・切れたらつなぎ直す
    live.feed_audio(samples)             # 受信スレッドから。StickS3 の 16kHz・16bit をそのまま送る
    for ev in live.events(): ...         # メインループで、待たずに取り出す(LiveEvent)
    live.send_tool_result(call, accepted, detail)   # start_launcher / stop_launcher の結果を返す
    live.reconnect("返事が来ない")       # 今の接続を切って、つなぎ直す
    live.send_event("[システム通知] 結果=打ち返し成功")   # 装置からの知らせ(段階4。つながっていなければ捨てる)
    live.stop()

発射機を動かすのはここではない:Gemini が start_launcher / stop_launcher を呼ぶと TOOL のイベントになり、
メインループが VoiceControl で処理して、結果を send_tool_result() で返す。

接続が約 10 分で切られる(GoAway)のは予定どおりの切断として、続きの番号(session resumption)で
すぐつなぎ直す(DISCONNECTED の planned=True。安全策への切り替えはしない)。
長く話しても切れないよう、古い会話は自動で縮める(context window compression)。

StickS3 の音声が GEMINI_LIVE_KEEPALIVE_SEC 秒届かなければ、無音を送ってつながりを保つ(Gemini は何も届かないと約 120 秒で切ってくるため)。
GEMINI_LIVE_IDLE_SEC を秒数にすると、その秒数音声が届かなければ自分から切り、IDLE のイベントを出して音声が戻るのを待つ(今は使っていない)。
戻ったら ACTIVE を出してつなぎ直す(知らせはしない。声を送っていないことは画面に出す)。

トランシーバー式(ptt=True。auto_main.py の既定):Gemini の自動の話し始め・話し終わりの判定を切り、
選手が「どうぞ」と言った間(open_turn 〜 close_turn)の声だけを送る(activity_start / activity_end)。
それ以外の間は、マイクの音の代わりに無音を送る(何も送らないと約 120 秒で切られるため)。
Gemini の返事の間は送っていないので、スピーカーから出た Gemini 自身の声で返事が止まることはない。
「どうぞ」は Whisper が聞き取ってから分かる(約 1 秒遅れる)ので、受け取った音を PTT_BUFFER_SEC 秒取っておき、
open_turn(since) で since 以降の音から送る(一息で「どうぞ、メニュー作って」と言っても届く)。

**API キーは、画面・ログ・イベントの文に出さない**(llm.redact で伏せ字にする)。
"""

import asyncio
import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import settings
from .llm import GeminiConfig, classify_error, redact

log = logging.getLogger("voice.live")
for _name in ("websockets", "google_genai", "httpx"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# 状態
STATE_STOPPED = "停止"
STATE_NO_KEY = "キーなし"
STATE_CONNECTING = "接続中"
STATE_CONNECTED = "接続済み"
STATE_WAITING = "つなぎ直し待ち"
STATE_IDLE = "音声待ち"         # StickS3 の音声が届かないので、つながずに待っている(声は送っていない)

# イベントの種類
CONNECTED = "connected"
DISCONNECTED = "disconnected"
HEARD = "heard"                 # Gemini が聞き取った文(少しずつ届く)
REPLY = "reply"                 # Gemini の返事(声が届き始めた、または返事の文字起こし)
TOOL = "tool"                   # start_launcher / stop_launcher が呼ばれた
TURN_DONE = "turn_done"
INTERRUPTED = "interrupted"     # 話しかけられて、返事を途中でやめた
IDLE = "idle"                   # StickS3 の音声が届かないので、接続を切って待つ(予定どおり。安全策の知らせはしない)
ACTIVE = "active"               # 音声が戻ったので、これからつなぐ

# Gemini に渡す関数
TOOL_START = "start_launcher"
TOOL_STOP = "stop_launcher"
TOOL_MENU = "propose_menu"      # 段階6:練習メニューの提案(発射機は動かさない。プログラムが検査し、人が選んで始める)
TOOL_SUMMARY = "get_practice_summary"   # 段階6:練習の集計の数字を受け取る(選手が声でアドバイス・メニューを頼んだとき)
TOOL_MENU_ACCEPT = "accept_menu"        # 段階6:画面に出ている提案を選ぶ(N キーと同じ。発射は始めない)
TOOL_MENU_CANCEL = "cancel_menu"        # 段階6:メニューをやめる(B キーと同じ)
TOOL_MODE = "set_mode"          # 初心者モード / 通常モードの切り替え(G キーと同じ。発射は始めない)
TOOL_KINDS = {TOOL_START: "start", TOOL_STOP: "stop", TOOL_MENU: "menu", TOOL_SUMMARY: "summary",
              TOOL_MENU_ACCEPT: "menu_accept", TOOL_MENU_CANCEL: "menu_cancel", TOOL_MODE: "mode"}
MENU_TOOL_KINDS = ("menu", "menu_accept", "menu_cancel")   # メインのループの MenuPlanner に渡す
_MENU_SET_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "arc": {"type": "STRING", "enum": ["drive", "lob"], "description": "弾道。drive=ドライブ、lob=ロブ"},
        "shots": {"type": "INTEGER", "description": "球数(5〜20)"},
        "interval_sec": {"type": "NUMBER", "description": "発射の間隔[秒](5〜15)"},
        "rest_sec": {"type": "INTEGER", "description": "セット後の休憩[秒](30〜180)"},
        "goal": {"type": "STRING", "description": "このセットのねらい(30 文字まで。表示用)"},
    },
    "required": ["arc", "shots", "interval_sec", "rest_sec"],
}
FUNCTION_DECLARATIONS = [
    {"name": TOOL_START,
     "description": "シャトル発射機の自動狙い・自動発射を始める。選手がはっきり始めてほしいと言ったときだけ呼ぶ。"},
    {"name": TOOL_STOP,
     "description": "シャトル発射機をすぐ止める(ローラー停止・発射不可)。止めてほしいと聞こえたらすぐ呼ぶ。"},
    {"name": TOOL_MENU,
     "description": "練習メニューを提案する(画面に出すだけで、発射は始まらない。選手が選んで始める)。"
                    "選手が練習メニューを頼んだときに呼ぶ。セットは 5 つまで。強さ・角度・狙う位置は決めない。",
     "parameters": {"type": "OBJECT",
                    "properties": {"sets": {"type": "ARRAY", "items": _MENU_SET_SCHEMA}},
                    "required": ["sets"]}},
    {"name": TOOL_SUMMARY,
     "description": "今の練習の集計(発射の数、分かっていれば打ち返しの数、フォームの気づき)を受け取る。"
                    "選手がアドバイス・フォーム・練習の様子を聞いたとき(purpose=advice)、練習メニューを頼んだとき(purpose=menu)に呼ぶ。"
                    "返ってきた材料だけを根拠に答える。",
     "parameters": {"type": "OBJECT",
                    "properties": {"purpose": {"type": "STRING", "enum": ["advice", "menu"],
                                               "description": "advice=アドバイス・練習の様子、menu=練習メニューを作る"}}}},
    {"name": TOOL_MENU_ACCEPT,
     "description": "画面に出ている練習メニューの提案を選ぶ。選手が提案でよいと言ったときに呼ぶ。発射は始まらない"
                    "(始めるのは選手の「スタート」)。"},
    {"name": TOOL_MENU_CANCEL,
     "description": "練習メニューをやめる(提案・選んだメニューとも)。選手がメニューをやめたいと言ったときに呼ぶ。"},
    {"name": TOOL_MODE,
     "description": "初心者モード(ゆっくり)と通常モード(速い)を切り替える。発射は始まらない。"
                    "選手がモードの名前をはっきり言って頼んだときだけ呼ぶ。",
     "parameters": {"type": "OBJECT",
                    "properties": {"mode": {"type": "STRING", "enum": ["beginner", "normal"],
                                            "description": "beginner=初心者モード、normal=通常モード"}},
                    "required": ["mode"]}},
]


@dataclass
class ToolCall:
    call_id: str
    name: str
    kind: str                   # "start" / "stop"(知らない関数なら "")
    received_time: float        # monotonic
    connection: int             # どの接続で届いたか(つなぎ直した後の古い呼び出しには返さない)
    args: dict = None           # 関数の引数(propose_menu・get_practice_summary・set_mode)


@dataclass
class LiveEvent:
    kind: str
    time: float                 # monotonic
    text: str = ""
    call: ToolCall = None
    planned: bool = False       # DISCONNECTED:予定どおりの切断(GoAway)ですぐつなぎ直す
    audio_sec: float = None     # TURN_DONE / INTERRUPTED:その返事で届いた声の長さ [秒](分からなければ None)


@dataclass
class LiveStatus:
    state: str
    model: str
    error: str = ""             # 最後に切れた・つながらなかった理由(伏せ字済み)
    connected_since: float = None
    connections: int = 0        # つながった回数
    audio_sent: int = 0         # 送った音声のパケット数
    audio_dropped: int = 0      # 送りきれずに捨てた数


def build_live_config(handle: str = None, system_prompt: str = settings.GEMINI_LIVE_SYSTEM_PROMPT,
                      language: str = settings.GEMINI_LIVE_LANGUAGE, voice: str = settings.GEMINI_LIVE_VOICE,
                      ptt: bool = False) -> dict:
    """client.aio.live.connect(config=...) に渡す設定(google-genai は dict でも受け付ける)。"""
    config = {
        "response_modalities": ["AUDIO"],
        "system_instruction": system_prompt,
        "tools": [{"function_declarations": FUNCTION_DECLARATIONS}],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "context_window_compression": {"sliding_window": {}},
        "session_resumption": {"handle": handle} if handle else {},
    }
    if ptt:
        # 話し始め・話し終わりはこちらから送る(activity_start / activity_end)。その間の音だけを選手の発話にする
        # (aistudio.google.com/docs/live-api/capabilities で確認、2026-12-16)
        config["realtime_input_config"] = {"automatic_activity_detection": {"disabled": True},
                                           "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY"}
        config["system_instruction"] = system_prompt + settings.GEMINI_PTT_PROMPT
    speech = {}
    if language:
        speech["language_code"] = language
    if voice:
        speech["voice_config"] = {"prebuilt_voice_config": {"voice_name": voice}}
    if speech:
        config["speech_config"] = speech
    return config


def default_connect(cfg: GeminiConfig, config: dict):
    """本物の Gemini Live につなぐ(async with で使うもの)を返す。テストでは偽物に差し替える。"""
    from google import genai
    client = genai.Client(api_key=cfg.api_key, http_options={"api_version": "v1beta"})
    return client.aio.live.connect(model=cfg.live_model, config=config)


_ACTIVITY_START = object()     # 送る列に入れる印(トランシーバー式の話し始め・話し終わり)
_ACTIVITY_END = object()


class _PlannedEnd(Exception):
    """GoAway を受け取った(予定どおりの切断)。"""


class GeminiLive:
    def __init__(self, cfg: GeminiConfig, on_audio_out=None, on_interrupted=None, connect=None,
                 clock=time.monotonic, retry_sec=settings.GEMINI_LIVE_RETRY_SEC,
                 connect_timeout_sec=settings.GEMINI_LIVE_CONNECT_TIMEOUT_SEC,
                 idle_sec=settings.GEMINI_LIVE_IDLE_SEC, resume_sec=settings.GEMINI_LIVE_RESUME_SEC,
                 ptt: bool = False, keepalive_sec=settings.GEMINI_LIVE_KEEPALIVE_SEC):
        """idle_sec=None なら、音声が届いているかを見ずにつなぐ(テスト用)。ptt=True ならトランシーバー式。"""
        self.cfg = cfg
        self.ptt = ptt
        self._turn_open = False     # トランシーバー式で、選手の声を送っている間(ループのスレッドが書く)
        self._buffer = collections.deque()  # (受け取った時刻, bytes)。トランシーバー式のときだけ
        self._on_audio_out = on_audio_out
        self._on_interrupted = on_interrupted
        self._connect = connect or default_connect
        self._clock = clock
        self._retry = tuple(retry_sec) or (1.0,)
        self._connect_timeout = connect_timeout_sec
        self._idle_sec = idle_sec
        self._keepalive_sec = keepalive_sec     # StickS3 の音声が途切れたら、無音を送ってつながりを保つ
        self._resume_sec = resume_sec
        self._last_audio = None     # 最後に StickS3 の音声を受け取った時刻(clock)
        self._idle_drop = False
        self._events: "queue.Queue[LiveEvent]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread = None
        self._loop = None
        self._stop_ev = None        # asyncio.Event(ループの中で作る)
        self._drop_ev = None        # 今の接続を切る
        self._drop_reason = ""
        self._session = None
        self._connection = 0
        self._audio_q = None
        self._handle = None         # 続きの番号(session resumption)
        self._forget = False        # 今の接続を切ったら、続きの番号も捨てる(new_conversation)
        self._stopping = False
        self._status = LiveStatus(state=STATE_STOPPED if cfg.has_key else STATE_NO_KEY, model=cfg.live_model)
        self._turn_replied = False
        self._turn_audio_bytes = 0      # 今の返事で届いた声の量(声が届かなかった返事を記録で見分けるため)
        self._status_connections_changed = False   # 直前の _run_connection() で一度でもつながったか

    # ---- メインスレッドから ----

    def start(self) -> None:
        if not self.cfg.has_key:
            log.warning("Gemini の API キーがないので、Gemini Live は使いません(Whisper のスタート・ストップだけ)。")
            return
        self._stopping = False
        self._thread = threading.Thread(target=self._thread_main, name="gemini-live", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stopping = True
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._wake_for_stop)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout)
        self._set(state=STATE_STOPPED if self.cfg.has_key else STATE_NO_KEY, connected_since=None)

    def reconnect(self, reason: str) -> None:
        """今の接続を切って、つなぎ直す(返事が来ないときなど)。"""
        loop = self._loop
        if loop is None:
            return
        def drop():
            if self._drop_ev is not None and not self._drop_ev.is_set():
                self._drop_reason = reason
                self._drop_ev.set()
        try:
            loop.call_soon_threadsafe(drop)
        except RuntimeError:
            pass

    def new_conversation(self, reason: str) -> None:
        """今までの会話を引き継がずに、新しくつなぎ直す(利用者が変わったとき)。予定どおりの切断として扱う。"""
        def forget():
            self._handle = None
            if self._drop_ev is not None and not self._drop_ev.is_set():
                self._forget = True
                self._drop_reason = reason
                self._drop_ev.set()
        loop = self._loop
        if loop is None:
            self._handle = None
            return
        try:
            loop.call_soon_threadsafe(forget)
        except RuntimeError:
            self._handle = None

    @property
    def connected(self) -> bool:
        return self._session is not None

    @property
    def connected(self) -> bool:
        """今、Gemini Live とのセッションが開いているか。"""
        return self._session is not None and self._loop is not None

    @property
    def speaking(self) -> bool:
        """Gemini が返事をしている途中か(返事の声が届き始めてから、話し終わるまで)。"""
        return self._turn_replied

    def send_event(self, text: str, reply: bool = True) -> bool:
        """装置からの知らせを文字で送る(Gemini が選手への声かけに直して話す)。待たない。
        つながっていなければ送らずに False(後からまとめて送らない)。送り方は settings.GEMINI_NOTICE_METHOD。
        reply=False なら、返事をさせずに会話の材料として入れるだけ(send_client_content の turn_complete=False。
        gemini-4-live のドキュメントで確認、2026-12-16)。"""
        session, loop = self._session, self._loop
        if session is None or loop is None:
            return False
        if not reply:
            coro = session.send_client_content(turns=[{"role": "user", "parts": [{"text": text}]}],
                                               turn_complete=False)
        elif settings.GEMINI_NOTICE_METHOD == "realtime":
            coro = session.send_realtime_input(text=text)
        else:
            coro = session.send_client_content(turns=[{"role": "user", "parts": [{"text": text}]}],
                                               turn_complete=True)
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError:
            coro.close()
            return False
        fut.add_done_callback(self._log_event_error)
        return True

    def _log_event_error(self, fut) -> None:
        if fut.cancelled():
            return
        e = fut.exception()
        if e is not None:
            log.warning("Gemini に知らせを送れませんでした: %s", self._describe(e))

    @property
    def sending(self) -> bool:
        """今、声を Google に送っているか(トランシーバー式なら「どうぞ」の間だけ。それ以外はつながっている間ずっと)。"""
        return self._session is not None and (not self.ptt or self._turn_open)

    @property
    def turn_open(self) -> bool:
        return self._turn_open

    def open_turn(self, since: float) -> bool:
        """トランシーバー式:話し始め。取っておいた音のうち since(clock)以降から送る。つながっていなければ False。"""
        return self._turn_call(self._open_turn_in_loop, since)

    def close_turn(self) -> bool:
        """トランシーバー式:話し終わり(Gemini が返事を始める)。開いていなければ何もしない。"""
        return self._turn_call(self._close_turn_in_loop)

    def _turn_call(self, fn, *args) -> bool:
        loop = self._loop
        if not self.ptt or self._session is None or loop is None:
            return False
        try:
            loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            return False
        return True

    def _open_turn_in_loop(self, since: float) -> None:
        q = self._audio_q
        if q is None or self._turn_open:
            return
        self._turn_open = True
        q.put_nowait(_ACTIVITY_START)
        for t, data in self._buffer:
            if t >= since:
                q.put_nowait(data)

    def _close_turn_in_loop(self) -> None:
        q = self._audio_q
        if q is None or not self._turn_open:
            return
        self._turn_open = False
        q.put_nowait(_ACTIVITY_END)

    def events(self):
        while True:
            try:
                yield self._events.get_nowait()
            except queue.Empty:
                return

    def status(self) -> LiveStatus:
        with self._lock:
            return LiveStatus(**self._status.__dict__)

    # ---- 受信スレッドから ----

    def feed_audio(self, samples) -> None:
        """StickS3 の音(int16・16kHz)を送る。つながっていなければ捨てる。"""
        now = self._last_audio = self._clock()
        loop, q = self._loop, self._audio_q
        if self._session is None or loop is None or q is None:
            return
        data = np.asarray(samples, "<i2").tobytes()
        try:
            loop.call_soon_threadsafe(self._enqueue, q, data, now)
        except RuntimeError:
            pass

    def _enqueue(self, q, data, now=None) -> None:
        if self.ptt:
            # 取っておく(「どうぞ」が分かってから、その前の声も送れるように)
            self._buffer.append((now, data))
            while self._buffer and now - self._buffer[0][0] > settings.PTT_BUFFER_SEC:
                self._buffer.popleft()
            if not self._turn_open:
                data = bytes(len(data))     # 選手が話しかけていない間は、無音を送る(つながりを保つため)
        limit = settings.GEMINI_LIVE_AUDIO_QUEUE_MAX
        if self.ptt:    # 話し始めに、取っておいた音をまとめて入れるので、その分は捨てない
            limit += int(settings.PTT_BUFFER_SEC * settings.SAMPLE_RATE / settings.UDP_AUDIO_SAMPLES)
        if q.qsize() >= limit and isinstance(q._queue[0], bytes):   # 話し始め・話し終わりの印は捨てない
            q.get_nowait()
            with self._lock:
                self._status.audio_dropped += 1
        q.put_nowait(data)

    # ---- 結果を返す(メインスレッドから) ----

    def send_tool_result(self, call: ToolCall, accepted: bool, detail: str) -> bool:
        """関数の結果を Gemini に返す(Gemini はそれを聞いて選手に伝える)。返せなかったら False。"""
        session, loop = self._session, self._loop
        if session is None or loop is None or call.connection != self._connection:
            log.info("Gemini の接続が変わったので、%s の結果は返しません。", call.name)
            return False
        response = {"id": call.call_id, "name": call.name,
                    "response": {"accepted": bool(accepted), "result": detail}}
        try:
            fut = asyncio.run_coroutine_threadsafe(session.send_tool_response(function_responses=[response]), loop)
        except RuntimeError:
            return False
        fut.add_done_callback(self._log_send_error)
        return True

    def _log_send_error(self, fut) -> None:
        if fut.cancelled():
            return
        e = fut.exception()
        if e is not None:
            log.warning("Gemini に関数の結果を返せませんでした: %s", self._describe(e))

    # ---- 別スレッド(asyncio) ----

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as e:      # ここまで来るのは想定外。Whisper のスタート・ストップは使える
            log.error("Gemini Live のスレッドが止まりました: %s", self._describe(e))
            self._set(state=STATE_STOPPED, error=self._describe(e), connected_since=None)

    def _wake_for_stop(self) -> None:
        if self._stop_ev is not None:
            self._stop_ev.set()
        if self._drop_ev is not None:
            self._drop_reason = "終了"
            self._drop_ev.set()

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_ev = asyncio.Event()
        failures = 0
        while not self._stopping:
            if self._idle_sec is not None and not self._audio_recent(self._resume_sec):
                await self._wait_for_audio()
                if self._stopping:
                    break
            self._set(state=STATE_CONNECTING)
            planned, reason = False, ""
            try:
                planned, reason = await self._run_connection()
                failures = 0 if self._status_connections_changed else failures + 1
            except Exception as e:
                failures += 1
                reason = self._describe(e)
                if failures >= 2:
                    self._handle = None     # 続きの番号が原因かもしれないので、次は新しく始める
            if "already connected" in reason:
                # 2026-12-22:回線が不安定で前の接続が異常終了(1006)した後、同じ続きの番号でつなぎ直すと、
                # 「まだ前の接続がある」(1008)と 2 回続けて断られ、つながるまで約 1 分かかった。続きは諦めて新しく始める
                self._handle = None
            if self._stopping:
                break
            if self._idle_drop:
                continue        # 音声が止まったので自分から切った。上で音声が戻るのを待つ
            self._set(state=STATE_WAITING, connected_since=None, error="" if planned else reason)
            self._emit(DISCONNECTED, text=reason, planned=planned)
            if planned:
                log.info("Gemini Live:予定どおりの切断なので、すぐつなぎ直します。")
                continue
            delay = self._retry[min(max(failures - 1, 0), len(self._retry) - 1)]
            log.warning("Gemini Live:切れました・つながりません(%s)。%.1f 秒後につなぎ直します。", reason, delay)
            try:
                await asyncio.wait_for(self._stop_ev.wait(), delay)
            except asyncio.TimeoutError:
                pass

    def _audio_recent(self, within: float) -> bool:
        last = self._last_audio
        return last is not None and self._clock() - last < within

    async def _wait_for_audio(self) -> None:
        reason = f"StickS3 の音声が届かないので、Gemini Live にはつながずに待っています(声は送っていません)"
        self._set(state=STATE_IDLE, connected_since=None)
        log.info("%s。", reason)
        self._emit(IDLE, text=reason)
        while not self._stopping and not self._audio_recent(self._resume_sec):
            try:
                await asyncio.wait_for(self._stop_ev.wait(), 0.1)
            except asyncio.TimeoutError:
                pass
        if not self._stopping:
            log.info("StickS3 の音声が届いたので、Gemini Live につなぎます。")
            self._emit(ACTIVE)

    async def _keepalive(self) -> None:
        """StickS3 の音声が keepalive_sec 秒届かない間、PC が無音を送る(実時間で。Gemini に切られないように)。"""
        step = 0.1
        data = bytes(int(settings.SAMPLE_RATE * step) * 2)
        while True:
            await asyncio.sleep(step)
            q = self._audio_q
            if q is not None and not self._audio_recent(self._keepalive_sec):
                self._enqueue(q, data, self._clock())

    async def _idle_watch(self) -> None:
        """つながっている間、StickS3 の音声が idle_sec 秒届かなければ切る。"""
        while True:
            await asyncio.sleep(min(1.0, self._idle_sec / 4))
            if not self._audio_recent(self._idle_sec):
                self._idle_drop = True
                return

    async def _run_connection(self):
        """1 回つないで、切れるまで送受信する。(予定どおりか, 理由) を返す。つながらなければ例外。"""
        self._status_connections_changed = False
        self._idle_drop = False
        self._forget = False
        self._drop_ev = asyncio.Event()
        self._drop_reason = ""
        cm = self._connect(self.cfg, build_live_config(self._handle, ptt=self.ptt))
        session = await asyncio.wait_for(cm.__aenter__(), self._connect_timeout)
        try:
            self._connection += 1
            self._audio_q = asyncio.Queue()
            self._session = session
            self._turn_open = False
            self._buffer.clear()
            self._status_connections_changed = True
            self._turn_replied = False
            self._turn_audio_bytes = 0
            now = self._clock()
            with self._lock:
                self._status.connections += 1
            self._set(state=STATE_CONNECTED, connected_since=now, error="")
            log.info("Gemini Live につながりました(モデル %s%s)。", self.cfg.live_model,
                     "、続きから" if self._handle else "")
            self._emit(CONNECTED)
            tasks = {asyncio.ensure_future(self._send_loop(session)),
                     asyncio.ensure_future(self._recv_loop(session)),
                     asyncio.ensure_future(self._drop_ev.wait())}
            if self._idle_sec is not None:
                tasks.add(asyncio.ensure_future(self._idle_watch()))
            if self._keepalive_sec is not None:
                tasks.add(asyncio.ensure_future(self._keepalive()))
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self._forget:
                self._handle = None     # 切る間に届いた、前の会話の続きの番号も使わない
                return True, self._drop_reason
            if self._drop_ev.is_set():
                return False, self._drop_reason or "切断"
            if self._idle_drop:
                log.info("StickS3 の音声が %.0f 秒届かないので、Gemini Live との接続を切ります。", self._idle_sec)
                return True, "StickS3 の音声が届かない"
            for t in done:
                e = t.exception()
                if isinstance(e, _PlannedEnd):
                    return True, "接続の時間切れ(GoAway)"
                if e is not None:
                    return False, self._describe(e)
            return False, "接続が終わりました"
        finally:
            self._session = None
            self._audio_q = None
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass

    async def _send_loop(self, session) -> None:
        q = self._audio_q
        while True:
            item = await q.get()
            if item is _ACTIVITY_START:
                await session.send_realtime_input(activity_start={})
                continue
            if item is _ACTIVITY_END:
                await session.send_realtime_input(activity_end={})
                continue
            chunks = [item]
            # 話し始め・話し終わりの印を追い越さないよう、続いている音だけをまとめる
            while len(chunks) < settings.GEMINI_LIVE_SEND_MAX_PACKETS and not q.empty() \
                    and isinstance(q._queue[0], bytes):
                chunks.append(q.get_nowait())
            await session.send_realtime_input(audio={"data": b"".join(chunks),
                                                     "mime_type": f"audio/pcm;rate={settings.SAMPLE_RATE}"})
            with self._lock:
                self._status.audio_sent += len(chunks)

    async def _recv_loop(self, session) -> None:
        while True:
            got = False
            async for msg in session.receive():     # 1 回の返事ごとに終わるので、繰り返す
                got = True
                self._handle_message(msg)
            if not got:
                await asyncio.sleep(0.05)

    def _handle_message(self, msg) -> None:
        now = self._clock()
        update = getattr(msg, "session_resumption_update", None)
        if update is not None and getattr(update, "resumable", False) and getattr(update, "new_handle", None):
            self._handle = update.new_handle
        tool_call = getattr(msg, "tool_call", None)
        if tool_call is not None:
            for fc in (getattr(tool_call, "function_calls", None) or []):
                args = getattr(fc, "args", None)
                call = ToolCall(call_id=getattr(fc, "id", "") or "", name=getattr(fc, "name", "") or "",
                                kind=TOOL_KINDS.get(getattr(fc, "name", ""), ""), received_time=now,
                                connection=self._connection, args=dict(args) if isinstance(args, dict) else args)
                log.info("Gemini Live:%s が呼ばれました。", call.name)
                self._emit(TOOL, call=call)
        sc = getattr(msg, "server_content", None)
        if sc is not None:
            heard = getattr(sc, "input_transcription", None)
            if heard is not None and getattr(heard, "text", None):
                self._emit(HEARD, text=heard.text)
            said = getattr(sc, "output_transcription", None)
            if said is not None and getattr(said, "text", None):
                self._emit(REPLY, text=said.text)
            turn = getattr(sc, "model_turn", None)
            for part in (getattr(turn, "parts", None) or []):
                blob = getattr(part, "inline_data", None)
                data = getattr(blob, "data", None) if blob is not None else None
                if data:
                    self._turn_audio_bytes += len(data)
                    if not self._turn_replied:
                        self._turn_replied = True
                        self._emit(REPLY)
                    if self._on_audio_out is not None:
                        self._on_audio_out(data, settings.GEMINI_OUTPUT_RATE)
            if getattr(sc, "interrupted", False):
                if self._on_interrupted is not None:
                    self._on_interrupted()
                self._emit(INTERRUPTED, audio_sec=self._take_turn_audio())
            if getattr(sc, "turn_complete", False):
                self._turn_replied = False
                self._emit(TURN_DONE, audio_sec=self._take_turn_audio())
        if getattr(msg, "go_away", None) is not None:
            raise _PlannedEnd()

    # ---- 共通 ----

    def _take_turn_audio(self) -> float:
        """今の返事で届いた声の長さ [秒](16bit・GEMINI_OUTPUT_RATE)。数え直す。"""
        sec = self._turn_audio_bytes / 2 / settings.GEMINI_OUTPUT_RATE
        self._turn_audio_bytes = 0
        return sec

    def _emit(self, kind, text="", call=None, planned=False, audio_sec=None) -> None:
        self._events.put(LiveEvent(kind=kind, time=self._clock(), text=text, call=call, planned=planned,
                                   audio_sec=audio_sec))

    def _set(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)

    def _describe(self, e: BaseException) -> str:
        kind = classify_error(e)
        text = redact(f"{kind}({type(e).__name__}: {e})", self.cfg.api_key)
        return text if len(text) <= 160 else text[:160] + "…"
