# -*- coding: utf-8 -*-
"""声の操作をまとめたもの:Whisper(VoicePipeline)+ Gemini Live + 切り替え(LinkMonitor)+ VOICEVOX + スピーカー。

方針(2026-12-09):
    ・基本は Gemini Live で会話する。発射機の「スタート」は Gemini(start_launcher)に任せる
    ・「ストップ」は Whisper が常に聞いている(Gemini とは別に。回線が切れた瞬間でも止められるように)
    ・回線が悪いとき(LinkMonitor が FALLBACK)は、Whisper で「スタート」「ストップ」だけ使える(会話の代わりはしない)
    ・切り替わったとき・戻ったときは VOICEVOX で知らせる
    ・Gemini の API キーがない・--no-gemini-live のときは、今までどおり Whisper のスタート・ストップだけ
    ・Gemini の start_launcher は、StickS3 のマイクで選手の声が直前に見つかったときだけ受け付ける
      (プログラムから送った文や、スピーカーから出た Gemini 自身の声をきっかけに発射が始まらないように)。
      stop_launcher はいつでも受け付ける
    ・段階4:装置からの知らせ(send_notice。「[システム通知] …」)を Gemini に送り、Gemini が声かけに直して話す。
      知らせへの返事の途中、または Gemini が GEMINI_START_HEARD_SEC 秒以内に選手の声を聞き取っていなければ、
      start_launcher を受け付けない(プログラムから送った文をきっかけに発射が始まらないように)。
      返事までの秒数は、選手の発話への返事(LinkMonitor)と、知らせへの声かけ(notice_latencies)に分けて測る

トランシーバー式(ptt=True。auto_main.py の既定):Whisper が「どうぞ」を聞き取ったら Gemini に話しかけ始め
(live.open_turn)、もう一度「どうぞ」で話し終わり(live.close_turn)。その間の声だけが Gemini に届く。
1 つの発話に「どうぞ」が 2 回あれば、その発話だけを送ってすぐ閉じる。スピーカーが鳴っていた間の「どうぞ」は
Gemini 自身の声とみなして無視する。閉じる「どうぞ」が PTT_MAX_OPEN_SEC 秒聞き取れなければ自動で閉じる。
返事を待つ見張り(LinkMonitor)には、閉じたときに 1 つの発話として渡す(Gemini に届いていない声で「返事が来ない」としない)。

発射機のコードは import しない。メインループ(auto_main.py)で次のように使う:

    for item in assistant.poll():
        if item.whisper is not None: 記録する
        if item.command is not None:
            action = voice_control.handle(item.command, camera_ok)    # VoiceResult と同じ形
            assistant.report(item.command, action)                   # Gemini の指示なら結果を返す
"""

import collections
import logging
import time
from dataclasses import dataclass, field

from . import settings
from .commands import BEGINNER, LABELS, MODE_KINDS, START, STOP, CommandResult, count_ptt_keywords, rally_label, strip_ptt_keywords
from .link import FALLBACK, MODE_LABELS, ONLINE, LinkMonitor
from .live import (ACTIVE, CONNECTED, DISCONNECTED, HEARD, IDLE, INTERRUPTED, MENU_TOOL_KINDS, REPLY, TOOL, TURN_DONE,
                   LiveStatus)

log = logging.getLogger("voice.assistant")

SOURCE_WHISPER = "Whisper"
SOURCE_GEMINI = "Gemini"
METHOD_GEMINI = "Gemini"


@dataclass
class VoiceCommand:
    """発射機への指示(voice_control.VoiceControl.handle に渡す。VoiceResult と同じ名前の項目を持つ)。"""
    command: CommandResult
    text: str
    latency_sec: float          # 話し終わりから指示が出るまで(Gemini は、最後に声があった時刻から)
    source: str                 # SOURCE_WHISPER / SOURCE_GEMINI
    call: object = None         # Gemini の関数の呼び出し(live.ToolCall)
    dropped_reason: str = ""

    @property
    def dropped(self) -> bool:
        return False


@dataclass
class VoiceItem:
    whisper: object = None      # VoiceResult(Whisper の結果。記録用)
    command: VoiceCommand = None
    rally: str = ""             # 声で言った、打ち返せたかの正解("hit" / "swing_miss" / "no_swing")
    said_t: float = None        # その言葉を話し始めた時刻
    note: str = ""              # 指示にしなかった理由など(画面用)
    menu_call: object = None    # 段階6:Gemini の propose_menu / accept_menu / cancel_menu(ToolCall)。answer_tool で返す
    summary_call: object = None  # 段階6:Gemini の get_practice_summary(ToolCall)。集計を answer_tool で返す


# 状態ウィンドウに出す会話のログ
RECENT_LOG_MAX = 40
LOG_HEARD, LOG_REPLY = "あなた", "Gemini"     # 会話は「聞き取った文」と「返事」の 2 行に分けて残す
# 選手に見せても分からない記録(Gemini への内部の知らせ・数字の材料・秒数の計測)は出さない
RECENT_LOG_HIDDEN = ("知らせ", "材料", "返事まで", "声かけまで")


@dataclass
class AssistantStatus:
    mode: str                   # ONLINE / FALLBACK
    mode_label: str
    reason: str
    live: LiveStatus = None     # Gemini Live を使わないときは None
    last_heard: str = ""        # Gemini が聞き取った最後の文
    last_reply: str = ""        # Gemini の最後の返事(文字起こし)
    last_reply_latency: float = None
    tts_error: str = ""
    player_error: str = ""
    last_note: str = ""
    sending: bool = False       # 今、声を Google に送っているか
    last_notice_latency: float = None   # 知らせを送ってから声かけの声が届き始めるまで(秒)
    interruptions: int = 0      # Gemini の声が途中で止まった回数
    noise_interruptions: int = 0    # そのうち、選手の言葉が聞き取れなかったもの(打球音・息づかいで止まったとみられる)
    ptt: bool = False           # トランシーバー式
    ptt_open: bool = False      # 「どうぞ」で話しかけている途中
    ptt_left_sec: float = None  # 話しかけ中なら、自動で閉じるまでの秒数
    ptt_heard: str = ""         # 話しかけ中に PC(Whisper)が聞き取った文(選手が、声が届いているか確かめる用)
    recent_log: list = field(default_factory=list)   # 最近の会話のログ [(時刻 time.time(), 種類, 文)]。古い順

    @property
    def sending_label(self) -> str:
        if self.live is None:
            return "声は外部に送っていません"
        if self.ptt:
            return "話しかけ中:声を Google に送信中(「どうぞ」で終わり)" if self.ptt_open \
                else "「どうぞ」で話しかける(声は送っていません)"
        return "声を Google に送信中" if self.sending else "声は送っていません"


def gemini_start_refusal(last_voice, last_sound, now: float, max_latency: float,
                         echo_margin: float = settings.GEMINI_START_ECHO_MARGIN_SEC,
                         refuse: str = "始めません", say: str = "始めて") -> str:
    """Gemini の start_launcher・set_mode を受け付けない理由("" なら受け付けてよい)。

    last_voice:StickS3 のマイクで最後に声があった時刻(なければ None)
    last_sound:PC のスピーカーで最後に音を鳴らした時刻(なければ None)
    """
    if last_voice is None:
        return f"選手の声を聞いていないので、{refuse}(声で「{say}」と言ってください)"
    if now - last_voice > max_latency:
        return (f"選手の声から {now - last_voice:.1f} 秒たっているので、{refuse}"
                f"(上限 {max_latency:.0f} 秒。もう一度声で言ってください)")
    if last_sound is not None and last_voice <= last_sound + echo_margin:
        return f"最後に聞こえた声がスピーカーの声と重なっていたので、{refuse}(もう一度声で言ってください)"
    return ""


class VoiceAssistant:
    def __init__(self, pipeline, live=None, monitor: LinkMonitor = None, announcer=None, player=None,
                 event_log=None, clock=time.monotonic, start_max_latency_sec: float = 3.0, ptt: bool = False):
        """start_max_latency_sec:Gemini のスタートを受け付ける、選手の声からの秒数の上限
        (auto_main.py は config.VOICE_START_MAX_LATENCY_SEC を渡す。Whisper のスタートと同じ)。"""
        self.pipeline = pipeline
        self.live = live
        self.monitor = monitor or LinkMonitor()
        self.announcer = announcer
        self.player = player
        self.event_log = event_log
        self._clock = clock
        self.start_max_latency_sec = start_max_latency_sec
        self._last_heard_t = None       # Gemini が選手の声を聞き取った最後の時刻
        self._notice_active = False     # 装置からの知らせへの返事の途中
        self._notice_sent_t = None
        self._notice_replied = False
        self.notice_latencies = []
        self._notice_tag = ""           # 返事を残したい知らせ(段階6のアドバイスなど)
        self._notice_replies = []       # (tag, Gemini が話した内容の文字起こし)
        self._tool_tag = ""             # 返事を残したい関数の結果(声で頼まれたアドバイスなど)
        self.last_notice_latency = None
        self.interruptions = 0
        self.noise_interruptions = 0
        self.ptt = ptt and live is not None
        self._ptt_open_t = None     # 話しかけ始めた時刻(閉じていれば None)
        self._ptt_start = None      # 話しかけ始めた発話の始まり(LinkMonitor に渡す)
        self._ptt_end = None        # 最後の発話の終わり
        self._ptt_texts = []        # 話しかけている間に Whisper が聞き取った文
        self._ptt_closed_t = None   # 最後に閉じた時刻(Gemini のスタートを受け付けるかの判断に使う)
        self._heard = ""            # 今の会話の、聞き取った文(少しずつ届くのをつなげる)
        self._reply = ""
        self._reply_keywords = 0        # 今の返事の文字起こしに「どうぞ」が何回あったか
        self._gemini_said_keyword = collections.deque(maxlen=50)   # Gemini が「どうぞ」と言った時刻(monotonic)
        self.last_heard = self.last_reply = self.last_note = ""
        # 状態ウィンドウ(gemini_window.py)に出す、最近の会話のログ。選手が、声が届いているか見る用
        self.recent_log = collections.deque(maxlen=RECENT_LOG_MAX)
        self._speaker_stalled = False   # スピーカーの再生が止まっている(声があるのに鳴っていない)
        self._speaker_retry_t = None    # 最後に再生をやり直した時刻
        self.speaker_stalls = 0

    @property
    def uses_gemini(self) -> bool:
        return self.live is not None and self.live.cfg.has_key

    @property
    def mode(self) -> str:
        return self.monitor.mode if self.uses_gemini else FALLBACK

    def start(self) -> None:
        """受信ポートが開けなければ例外(OSError)。Gemini・VOICEVOX・スピーカーは使えなくても例外にしない。"""
        self.pipeline.start()
        if self.player is not None:
            self.player.start()
        if self.uses_gemini:
            self.live.start()
            self.monitor.start(self._clock())
            if self.announcer is not None:
                self.announcer.prepare([settings.ANNOUNCE_LOST, settings.ANNOUNCE_BACK, settings.ANNOUNCE_NO_CONNECT,
                                        settings.ANNOUNCE_USER, settings.ANNOUNCE_BEGINNER,
                                        settings.ANNOUNCE_NORMAL])

    def stop(self) -> None:
        if self.live is not None:
            self.live.stop()
        self.pipeline.stop()
        if self.player is not None:
            self.player.stop()

    # ---- メインループ ----

    def poll(self):
        items = []
        changes = []
        measured = self.monitor.latency_count
        if self.uses_gemini:
            for ev in self.live.events():
                change, item = self._on_live_event(ev)
                if change is not None:
                    changes.append(change)
                if item is not None:
                    items.append(item)
        for r in self.pipeline.results():
            items.append(self._on_whisper(r))
        if self._ptt_open_t is not None and self._clock() - self._ptt_open_t >= settings.PTT_MAX_OPEN_SEC:
            self._ptt_close(f"閉じる「どうぞ」が {settings.PTT_MAX_OPEN_SEC:.0f} 秒聞き取れなかった")
        if self.uses_gemini:
            changes.extend(self.monitor.tick(self._clock()))
        for c in changes:
            self._apply(c)
        if self.monitor.latency_count != measured:
            lat = self.monitor.last_reply_latency
            self._log("返事まで", f"話し終わりから返事が届き始めるまで {lat:.2f} 秒", latency=lat)
        self._check_speaker()
        return items

    def _check_speaker(self) -> None:
        """鳴らす声があるのにスピーカーの再生が止まっていたら、記録して再生をやり直す(声は捨てない)。"""
        p = self.player
        stalled = getattr(p, "stalled", None)
        if stalled is None:
            return
        now = self._clock()
        if stalled(now):
            if not self._speaker_stalled:
                self._speaker_stalled = True
                self.speaker_stalls += 1
                self._log("スピーカー", "声があるのに再生が止まっています。再生をやり直します"
                                        "(スピーカーの接続・Windows の出力先を確認)")
                log.warning("スピーカーの再生が止まっています。再生をやり直します。")
            if self._speaker_retry_t is None or now - self._speaker_retry_t >= settings.PLAYBACK_RESTART_INTERVAL_SEC:
                self._speaker_retry_t = now
                p.restart()
        elif self._speaker_stalled and getattr(p, "last_callback_time", None) is not None:
            self._speaker_stalled = False
            self._log("スピーカー", "再生が戻りました")
            log.info("スピーカーの再生が戻りました。")

    def report(self, cmd: VoiceCommand, action) -> None:
        """VoiceControl が指示を処理した結果。Gemini の指示なら、結果を Gemini に返す。"""
        if action is not None and self.event_log is not None:
            self.event_log.write("発射機", f"{cmd.source}「{cmd.text}」→ "
                                 f"{'受け付けた' if action.accepted else '受け付けなかった'}:{action.detail}")
        if (cmd.source == SOURCE_WHISPER and cmd.command.kind in MODE_KINDS and action is not None and action.accepted
                and self._ptt_open_t is None):      # 話しかけている途中なら言わない(Gemini が答える)
            self.announce(settings.ANNOUNCE_BEGINNER if cmd.command.kind == BEGINNER else settings.ANNOUNCE_NORMAL)
        if cmd.source != SOURCE_GEMINI or cmd.call is None or self.live is None:
            return
        if action is None:
            self.live.send_tool_result(cmd.call, False, "その指示は使えません")
        else:
            self.live.send_tool_result(cmd.call, action.accepted, action.detail)

    def new_conversation(self, reason: str) -> None:
        """前の人との会話を消し、Gemini Live を新しい会話でつなぎ直す(利用者が変わったとき)。"""
        self._ptt_reset(reason)
        if self.uses_gemini:
            self.live.new_conversation(reason)
        if self.player is not None:
            self.player.clear()
        self.monitor.forget_speech()
        self._notice_active = self._notice_replied = False
        self._notice_tag = self._tool_tag = ""
        self._notice_replies = []
        self._heard = self._reply = ""
        self._reply_keywords = 0
        self.last_heard = self.last_reply = self.last_note = ""
        self.recent_log.clear()
        self._log("利用者", f"{reason}。会話を新しく始めます")

    def announce(self, text: str) -> None:
        """VOICEVOX で知らせる(待たない。使えなければ通知音。スピーカーを使っていなければ何もしない)。"""
        if self.announcer is not None:
            self.announcer.say(text)

    # ---- 装置からの知らせ(段階4) ----

    def can_notify(self, now: float, quiet_after_speech_sec: float = 1.0) -> bool:
        """知らせを送ってよいか:Gemini Live につながっていて、Gemini も選手も話していない。"""
        if not self.uses_gemini or self.mode != ONLINE or not getattr(self.live, "connected", False):
            return False
        if self._notice_active or getattr(self.live, "speaking", False) or self._ptt_open_t is not None:
            return False
        if self.player is not None and getattr(self.player, "playing", False):
            return False
        last_voice = self.pipeline.last_voice_time()
        return last_voice is None or now - last_voice >= quiet_after_speech_sec

    def send_notice(self, text: str, now: float, tag: str = "", reply: bool = True) -> bool:
        """装置からの知らせを送る。送れなければ False(つながっていない。後からまとめて送らない)。

        tag を付けると、その知らせへの返事の文字起こしを take_notice_replies() で受け取れる。
        reply=False なら返事をさせず、会話の材料として入れるだけ(集計の数字など)。
        """
        if not self.uses_gemini or self.mode != ONLINE:
            return False
        if not self.live.send_event(text, reply=reply):
            return False
        self._log("知らせ" if reply else "材料", text)
        if reply:
            self._notice_active, self._notice_sent_t, self._notice_replied = True, now, False
            self._notice_tag = tag
        return True

    def take_notice_replies(self):
        """tag を付けた知らせへの返事 [(tag, 文字起こし)]。"""
        items, self._notice_replies = self._notice_replies, []
        return items

    def answer_tool(self, call, accepted: bool, detail: str, tag: str = "") -> bool:
        """propose_menu などの結果を Gemini に返す。

        tag を付けると、結果を聞いた Gemini の返事の文字起こしを take_notice_replies() で受け取れる。
        """
        self._log("関数の結果", f"{call.name}: {'受け付けた' if accepted else '受け付けなかった'}({detail})")
        if not self.live.send_tool_result(call, accepted, detail):
            return False
        if tag:
            self._tool_tag = tag
        return True

    def status(self) -> AssistantStatus:
        if not self.uses_gemini:
            reason = "Gemini Live を使っていません(キーなし、または --no-gemini-live)"
        else:
            reason = self.monitor.reason
        return AssistantStatus(
            mode=self.mode, mode_label=MODE_LABELS[self.mode], reason=reason,
            live=self.live.status() if self.uses_gemini else None,
            last_heard=self.last_heard, last_reply=self.last_reply,
            last_reply_latency=self.monitor.last_reply_latency,
            tts_error=getattr(self.announcer, "error", "") if self.announcer is not None else "",
            player_error=getattr(self.player, "error", "") if self.player is not None else "",
            last_note=self.last_note,
            sending=self.uses_gemini and bool(getattr(self.live, "sending", False)),
            last_notice_latency=self.last_notice_latency, interruptions=self.interruptions,
            noise_interruptions=self.noise_interruptions, ptt=self.ptt and self.uses_gemini,
            ptt_open=self._ptt_open_t is not None,
            ptt_left_sec=None if self._ptt_open_t is None
            else max(0.0, settings.PTT_MAX_OPEN_SEC - (self._clock() - self._ptt_open_t)),
            ptt_heard=strip_ptt_keywords(" ".join(self._ptt_texts)) if self._ptt_open_t is not None else "",
            recent_log=list(self.recent_log))

    # ---- 内部 ----

    def _on_live_event(self, ev):
        m = self.monitor
        if ev.kind == CONNECTED:
            self._log("接続", "Gemini Live につながりました")
            return m.on_connected(ev.time), None
        if ev.kind == DISCONNECTED:
            self._ptt_reset("Gemini Live が切れた")
            self._log("切断", ("予定どおり(すぐつなぎ直す):" if ev.planned else "") + ev.text)
            return m.on_disconnected(ev.time, ev.text, ev.planned), None
        if ev.kind == IDLE:
            self._log("音声待ち", ev.text)
            return m.on_idle(ev.time, ev.text), None
        if ev.kind == ACTIVE:
            self._log("音声待ち", "StickS3 の音声が届いたので、つなぎます")
            return m.on_active(ev.time), None
        if ev.kind == HEARD:
            m.on_activity(ev.time)
            self._heard += ev.text
            if ev.text.strip():
                self._last_heard_t = ev.time
            return None, None
        if ev.kind == REPLY:
            if self._notice_active:
                # 知らせへの声かけ:選手への返事の秒数には混ぜない
                m.on_activity(ev.time)
                if not ev.text and not self._notice_replied:
                    self._notice_replied = True
                    lat = ev.time - self._notice_sent_t
                    self.last_notice_latency = lat
                    self.notice_latencies.append(lat)
                    self._log("声かけまで", f"知らせを送ってから声かけが届き始めるまで {lat:.2f} 秒", latency=lat)
            else:
                m.on_activity(ev.time, reply=not ev.text)   # 声が届き始めた(文字起こしは数えない)
            self._reply += ev.text
            n = count_ptt_keywords(self._reply)     # 文字起こしは細切れで届く(「どう」「ぞ」)ので、つなげた文で数える
            if n > self._reply_keywords:
                self._reply_keywords = n
                self._gemini_said_keyword.append(ev.time)
            return None, None
        if ev.kind in (TURN_DONE, INTERRUPTED):
            if ev.kind == INTERRUPTED:
                self.interruptions += 1
                heard_recently = self._last_heard_t is not None and ev.time - self._last_heard_t <= 1.5
                if not heard_recently:
                    self.noise_interruptions += 1
                self._log("途中で止まった", "選手の言葉で止まった" if heard_recently
                          else "言葉は聞き取れなかった(打球音・息づかいなどで止まったとみられる)")
            if self._notice_active and self._notice_tag:
                self._notice_replies.append((self._notice_tag, self._reply.strip()))
            elif self._tool_tag:
                self._notice_replies.append((self._tool_tag, self._reply.strip()))
            self._notice_active, self._notice_tag, self._tool_tag = False, "", ""
            self._finish_turn("(途中で止めた)" if ev.kind == INTERRUPTED else "", getattr(ev, "audio_sec", None))
            return None, None
        if ev.kind == TOOL:
            m.on_activity(ev.time, reply=True)
            call = ev.call
            if call.kind in MENU_TOOL_KINDS:
                self._log("関数", f"{call.name}(練習メニュー。発射機は動かさない)")
                return None, VoiceItem(menu_call=call)
            if call.kind == "summary":
                self._log("関数", f"{call.name}(練習の集計を渡す。発射機は動かさない)")
                return None, VoiceItem(summary_call=call)
            kind = call.kind
            if kind == "mode":
                kind = (call.args or {}).get("mode")
                if kind not in MODE_KINDS:
                    self._log("関数", f"{call.name}:モードが分からない({kind})")
                    self.live.send_tool_result(call, False, "mode は beginner か normal にしてください")
                    return None, None
            if kind not in (START, STOP) + MODE_KINDS:
                self._log("関数", f"知らない関数 {call.name}")
                self.live.send_tool_result(call, False, "その関数はありません")
                return None, None
            last_voice = self.pipeline.last_voice_time()
            if kind != STOP:
                label = LABELS[kind]
                refuse, say = ("始めません", "始めて") if kind == START else ("切り替えません", label)
                last_sound = getattr(self.player, "last_sound_time", None) if self.player is not None else None
                if self.ptt and self._ptt_closed_t is not None:
                    # トランシーバー式:Gemini に届くのは「どうぞ」の間の声だけ(スピーカーの声は届かない)。
                    # 秒数は話しかけ終わり(閉じた時刻)から数える
                    last_voice = max(last_voice or self._ptt_closed_t, self._ptt_closed_t)
                    last_sound = None
                refusal = gemini_start_refusal(last_voice, last_sound, ev.time, self.start_max_latency_sec,
                                               refuse=refuse, say=say)
                if not refusal and self._notice_active:
                    refusal = f"装置からの知らせへの返事の途中なので、{refuse}(声で「{say}」と言ってください)"
                if not refusal and (self._last_heard_t is None
                                    or ev.time - self._last_heard_t > settings.GEMINI_START_HEARD_SEC):
                    refusal = f"選手の言葉を聞き取っていないので、{refuse}(声で「{say}」と言ってください)"
                if refusal:
                    self._log("関数", f"{call.name} を受け付けなかった:{refusal}(聞き取り「{self._heard.strip()}」)")
                    log.warning("Gemini の %s を受け付けませんでした:%s", call.name, refusal)
                    self.last_note = f"Gemini の{label}を受け付けなかった:{refusal}"
                    self.live.send_tool_result(call, False, refusal)
                    return None, None
            latency = max(0.0, ev.time - last_voice) if last_voice is not None else 0.0
            text = self._heard.strip() or call.name
            cmd = VoiceCommand(command=CommandResult(kind, matched=call.name, method=METHOD_GEMINI),
                               text=text, latency_sec=latency, source=SOURCE_GEMINI, call=call)
            self._log("関数", f"{call.name}(聞き取り「{self._heard.strip()}」、声から {latency:.2f} 秒)")
            return None, VoiceItem(command=cmd)
        return None, None

    def _on_whisper(self, r) -> VoiceItem:
        item = VoiceItem(whisper=r)
        if r.dropped:
            return item
        if self.uses_gemini and r.text:
            u = r.utterance
            if self.ptt:
                self._ptt_on_text(r)
            else:
                self.monitor.on_user_speech(u.speech_end_time - u.speech_sec, u.speech_end_time, r.text)
        kind = r.command.kind
        label = rally_label(r.text) if self._ptt_open_t is None else ""     # Gemini に話しかけている途中は数えない
        # 長い発話(静かにならずに続いた)では、どの球のことか分からないので付けない
        if label and r.utterance.speech_sec <= settings.RALLY_MAX_SEC and not self._speaker_overlaps(r.utterance):
            item.rally, item.said_t = label, r.utterance.speech_end_time - r.utterance.speech_sec
        if kind == STOP:
            item.command = VoiceCommand(command=r.command, text=r.text, latency_sec=r.latency_sec,
                                        source=SOURCE_WHISPER)
        elif kind == START:
            if self.mode == ONLINE:
                item.note = "Gemini Live につながっているので、スタートは Gemini に任せます"
                self.last_note = f"Whisper「{r.text}」: {item.note}"
                log.info("Whisper「%s」:%s。", r.text, item.note)
            else:
                item.command = VoiceCommand(command=r.command, text=r.text, latency_sec=r.latency_sec,
                                            source=SOURCE_WHISPER)
        elif kind in MODE_KINDS:
            # Gemini につながっていても、合図なしで効く(どちらのモードかを言うので、Gemini と重なっても同じ結果になる)
            if self._speaker_overlaps(r.utterance):
                item.note = "スピーカーの声と重なっていたので、切り替えません(もう一度言ってください)"
                self.last_note = f"Whisper「{r.text}」: {item.note}"
                log.info("Whisper「%s」:%s。", r.text, item.note)
            else:
                item.command = VoiceCommand(command=r.command, text=r.text, latency_sec=r.latency_sec,
                                            source=SOURCE_WHISPER)
        return item

    def _speaker_overlaps(self, u) -> bool:
        """その発話の間、スピーカーが鳴っていたか(スピーカーの声をマイクが拾ったものかもしれない)。"""
        between, m = getattr(self.player, "sound_between", None), settings.PTT_ECHO_MARGIN_SEC
        return between is not None and bool(between(u.speech_end_time - u.speech_sec - m, u.speech_end_time + m))

    def beep(self, count: int) -> None:
        if self.player is not None:
            self.player.beep(count)

    # ---- トランシーバー式 ----

    def _ptt_on_text(self, r) -> None:
        u = r.utterance
        start = u.finalized_time - u.duration_sec      # 区切った音の始まり(受け取った時刻の物差し)
        n = count_ptt_keywords(r.text)
        if n and self._ptt_echo(start, u.speech_end_time):
            log.info("「%s」の「どうぞ」は、スピーカーの Gemini の「どうぞ」と重なっていたので、無視します。", r.text)
            self._log("合図", f"「{r.text}」:Gemini 自身の「どうぞ」と重なっていたので無視")
            n = 0
        if self._ptt_open_t is not None:
            self._ptt_texts.append(r.text)
            self._ptt_end = u.speech_end_time
            if n:
                self._ptt_close("「どうぞ」")
            return
        if not n:
            return
        if self.mode != ONLINE or not getattr(self.live, "connected", False):
            self.last_note = "「どうぞ」が聞こえましたが、Gemini につながっていません(スタート・ストップは使えます)"
            log.info("%s。", self.last_note)
            return
        if not self.live.open_turn(start - settings.PTT_PREROLL_SEC):
            self.last_note = "「どうぞ」が聞こえましたが、Gemini に話しかけられませんでした"
            return
        now = self._clock()
        self._ptt_open_t, self._ptt_start, self._ptt_end, self._ptt_texts = now, start, u.speech_end_time, [r.text]
        self.last_note = "話しかけ中(もう一度「どうぞ」で終わり)"
        log.info("「%s」:Gemini に話しかけ始めます。", r.text)
        self._log("合図", f"話しかけ始め「{r.text}」")
        if n >= 2:
            self._ptt_close("1 つの発話に「どうぞ」が 2 回")

    def _ptt_echo(self, start: float, end: float) -> bool:
        """start〜end の発話の「どうぞ」が、Gemini 自身の声(スピーカーの音をマイクが拾ったもの)か。

        スピーカーが鳴っていて、しかもそのころ Gemini が「どうぞ」と言っていたときだけ True。
        Gemini が「どうぞ」と言っていなければ、スピーカーが鳴っていても選手の「どうぞ」として受け付ける
        (発話は最長 15 秒で区切られるので、鳴っていたかだけで決めると、選手の「どうぞ」まで無視してしまう)。
        """
        p, m = self.player, settings.PTT_ECHO_MARGIN_SEC
        if p is None:
            return False
        between = getattr(p, "sound_between", None)
        if between is not None:
            overlapped = bool(between(start - m, end + m))
        else:
            last = getattr(p, "last_sound_time", None)
            overlapped = last is not None and last >= start - m
        if not overlapped:
            return False
        slack = settings.PTT_ECHO_TEXT_SLACK_SEC
        said = any(start - m - slack <= t <= end + m + slack for t in self._gemini_said_keyword)
        if not said:
            log.info("スピーカーは鳴っていましたが、Gemini は「どうぞ」と言っていないので、選手の「どうぞ」として受け付けます。")
        return said

    def _ptt_close(self, why: str) -> None:
        if self._ptt_open_t is None:
            return
        self.live.close_turn()
        now = self._clock()
        text = " ".join(self._ptt_texts)
        self._ptt_closed_t = now
        # 返事を待つのは、合図のほかに言葉があったときだけ(Gemini は「どうぞ」だけには返事をしない)。
        # 返事が来ない秒数は、閉じた時刻から数える(Gemini は閉じるまで返事をしない。最後の言葉から数えると、
        # 30 秒で自動で閉じたときなどに、閉じた瞬間に「10 秒返事がない」となって切ってしまう。2026-12-17 の記録)
        self.monitor.on_user_speech(self._ptt_start, max(now, self._ptt_end or now), strip_ptt_keywords(text))
        self.last_note = f"話しかけ終わり({why})。Gemini の返事を待っています"
        log.info("Gemini への話しかけ終わり(%s):「%s」", why, text)
        self._log("合図", f"話しかけ終わり({why})「{text}」")
        self._ptt_open_t = None
        self._ptt_texts = []

    def _ptt_reset(self, why: str) -> None:
        """切れたとき:Gemini 側の話しかけはもう無いので、閉じたことにするだけ(close_turn は送らない)。"""
        if self._ptt_open_t is None:
            return
        self._log("合図", f"話しかけを取りやめ({why})")
        self.last_note = f"話しかけを取りやめました({why})"
        self._ptt_open_t = None
        self._ptt_texts = []

    def _apply(self, change) -> None:
        log.warning("音声:%s ― %s", MODE_LABELS[change.mode], change.reason)
        self._log("切り替え", f"{MODE_LABELS[change.mode]}:{change.reason}")
        if change.mode == FALLBACK:
            self._ptt_reset(change.reason)
        if change.reconnect and self.live is not None:
            self.live.reconnect(change.reason)
        if change.announce:
            if change.mode == FALLBACK and self.player is not None:
                self.player.clear()     # Gemini の返事の残りを止めてから知らせる
            if self.announcer is not None:
                self.announcer.say(change.announce)

    def _finish_turn(self, suffix: str, audio_sec: float = None) -> None:
        """返事が終わった。audio_sec:その返事で Gemini から届いた声の長さ(文字起こしはあるのに声が無い返事を見分ける)。"""
        heard, reply = self._heard.strip(), self._reply.strip()
        if reply and audio_sec is not None and audio_sec <= 0:
            suffix += "(声なし:Gemini から音声が届かなかった)"
            log.warning("Gemini の返事「%s」は文字起こしだけで、声が届きませんでした。", reply)
        if heard:
            self.last_heard = heard
        if reply:
            self.last_reply = reply + suffix
        if heard or reply:
            audio = "" if audio_sec is None else f"(届いた声 {audio_sec:.1f} 秒)"
            self._log("会話", f"聞き取り「{heard}」/ 返事「{reply}{suffix}」{audio}", recent=False)
            now = time.time()
            if heard:
                self.recent_log.append((now, LOG_HEARD, heard))
            if reply:
                self.recent_log.append((now, LOG_REPLY, reply + suffix))
        self._heard = self._reply = ""
        self._reply_keywords = 0

    def _log(self, kind: str, text: str, latency=None, recent: bool = True) -> None:
        if recent and kind not in RECENT_LOG_HIDDEN:
            self.recent_log.append((time.time(), kind, text))
        if self.event_log is not None:
            self.event_log.write(kind, text, latency=latency, mode=MODE_LABELS[self.mode])
