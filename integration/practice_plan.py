# -*- coding: utf-8 -*-
"""練習メニューを会話で作る・練習後のアドバイス(段階6)。auto_main から使う。時刻は引数で渡す。

流れ:
    ふだんは声で操作する(P/N/B キーは、Gemini が使えないときなどの予備):
    選手が声で頼む → Gemini が get_practice_summary(purpose=menu)で集計を受け取り、propose_menu を呼ぶ
    P キー       → 集計の数字を Gemini に知らせ、メニューを頼む(Gemini が無ければ、すぐ決まりで作る)
    propose_menu → 検査。通れば「提案」として画面に出す。通らなければ理由を返して言い直させる(1 回まで)。
                   それでもだめ・返事が来ない・切れた → 決まりで作ったメニュー(どちらを使ったかを画面と記録に出す)
    「それでお願い」→ Gemini が accept_menu を呼ぶ(N キーと同じ)。提案を選ぶ(MenuRunner を作る)。
                   **始めるのは、今ある F キー・M キー・声の「スタート」だけ**
    「メニューをやめて」→ Gemini が cancel_menu を呼ぶ(B キーと同じ)
    E キー / メニューが終わった → 集計の数字を知らせ、2 文以内のアドバイスを話してもらう(文字起こしを画面と記録に)
                   Gemini が使えなければ、決まった形の一言を画面に出す
    選手が声でアドバイスを頼む → Gemini が get_practice_summary を呼ぶ → 集計の数字を関数の結果として返す
                   (E キーと同じ数字。返事の文字起こしを画面と記録に)

このファイルは発射機を動かさない。自動発射を始めることはしない。
"""

import logging
from typing import Callable, List, Optional, Tuple

import config
from menu import SOURCE_RULE, Menu, MenuRunner, rule_menu, validate_menu
from summary import PracticeSummary, rule_advice
from voice import settings as voice_settings

log = logging.getLogger("launcher.menu")

TAG_MENU = "メニュー"
TAG_ADVICE = "アドバイス"


def notice(body: str) -> str:
    return f"{voice_settings.NOTICE_PREFIX} {body}"


class MenuPlanner:
    """メニューの提案とアドバイスを受け持つ。assistant は VoiceAssistant(無ければ None)。"""

    def __init__(self, assistant=None, summary_fn: Callable[[], PracticeSummary] = None,
                 allowed_arcs=("drive", "lob"), record: Callable[[str, str], None] = None,
                 timeout_sec: float = config.MENU_REPLY_TIMEOUT_SEC, retries: int = config.MENU_PROPOSE_RETRIES):
        self.assistant = assistant
        self.summary_fn = summary_fn or PracticeSummary
        self.allowed_arcs = tuple(allowed_arcs)
        self.record = record or (lambda kind, text: None)
        self.timeout_sec = timeout_sec
        self.retries = retries
        self.proposal: Optional[Menu] = None     # 画面に出している提案(N キーで選ぶ)
        self.runner: Optional[MenuRunner] = None
        self.note = ""                           # 画面に出す一言(最後の出来事)
        self.advice: Optional[Tuple[str, str]] = None   # (出どころ, 内容)
        self._waiting_since: Optional[float] = None
        self._retries_left = retries
        self._last_material = ""

    # ---- 使えるか ----

    def _gemini_connected(self) -> bool:
        a = self.assistant
        return a is not None and a.uses_gemini and getattr(a.live, "connected", False)

    def _gemini_ok(self, now: float) -> bool:
        a = self.assistant
        return a is not None and a.uses_gemini and a.can_notify(now, 0.0)

    # ---- メニューを頼む(P キー) ----

    def request(self, now: float) -> None:
        s = self.summary_fn()
        if not self._gemini_ok(now):
            self._use_rule(s, "Gemini Live が使えない(つながっていない・話している途中)ので、決まりで作りました")
            return
        self.assistant.send_notice(notice(s.notice_body()), now, reply=False)
        self._last_material = s.notice_body()
        text = notice("メニューの依頼。選手と短く相談して、propose_menu でメニューを提案してください。")
        if self.assistant.send_notice(text, now, tag=TAG_MENU):
            self._waiting_since = now
            self._retries_left = self.retries
            self.note = "Gemini にメニューを頼みました"
            self.record("メニュー", "Gemini に頼んだ(集計の数字を送った)")
        else:
            self._use_rule(s, "Gemini に頼めなかったので、決まりで作りました")

    def share_summary(self, now: float) -> None:
        """集計の数字を、返事をさせずに会話の材料として送る(変わったときだけ)。選手が声でメニューを頼んだときのため。"""
        if not self._gemini_ok(now):
            return
        body = self.summary_fn().notice_body()
        if body != self._last_material and self.assistant.send_notice(notice(body), now, reply=False):
            self._last_material = body

    # ---- Gemini の propose_menu ----

    def on_menu_call(self, call, now: float) -> None:
        menu, errors = validate_menu(call.args, self.allowed_arcs)
        if menu is not None:
            self._waiting_since = None
            self.proposal = menu
            self.note = "Gemini のメニューを画面に出しました(声で「それでお願い」と言うと選びます)"
            self.record("メニュー", f"{menu.source}: {menu.describe()}")
            log.info("メニューの提案(%s): %s", menu.source, menu.describe())
            self.assistant.answer_tool(call, True, f"画面に出しました: {menu.describe()}。内容を短く読み上げ、"
                                                   "選手がそれでよいと言ったら accept_menu を、やめると言ったら cancel_menu を"
                                                   "呼んでください(提案しただけでは発射は始まりません)")
            return
        reason = "; ".join(errors)
        self.record("メニュー", f"Gemini の提案を受け付けなかった: {reason}")
        if self._retries_left > 0:
            self._retries_left -= 1
            self._waiting_since = now
            self.note = "Gemini のメニューが範囲の外だったので、言い直してもらっています"
            self.assistant.answer_tool(call, False, f"受け付けられません: {reason}。範囲の中で、もう一度 propose_menu を呼んでください")
            return
        self.assistant.answer_tool(call, False, f"受け付けられません: {reason}。決まりで作ったメニューを画面に出します")
        self._use_rule(self.summary_fn(), "Gemini のメニューが検査に通らなかったので、決まりで作りました")

    def poll(self, now: float) -> List[Tuple[str, str]]:
        """返事が来ない・切れたら決まりで作る。アドバイスの返事が来たら受け取る。戻り値は記録した (種類, 内容)。"""
        out = []
        if self._waiting_since is not None:
            gone = self.assistant is None or not getattr(self.assistant.live, "connected", False)
            if gone or now - self._waiting_since > self.timeout_sec:
                why = "Gemini Live が切れた" if gone else f"{self.timeout_sec:.0f} 秒待っても提案が来なかった"
                self._use_rule(self.summary_fn(), f"{why}ので、決まりで作りました")
        if self.assistant is not None:
            for tag, text in self.assistant.take_notice_replies():
                if tag == TAG_ADVICE:
                    self.advice = ("Gemini", text or "(声だけで、文字起こしはありませんでした)")
                    self.record("アドバイス", f"Gemini: {self.advice[1]}")
                    out.append(("アドバイス", self.advice[1]))
        return out

    def _use_rule(self, s: PracticeSummary, why: str) -> None:
        self._waiting_since = None
        self.proposal = rule_menu(s, self.allowed_arcs, why)
        self.note = why
        self.record("メニュー", f"{SOURCE_RULE}: {self.proposal.describe()}({self.proposal.note})")
        log.info("メニューの提案(%s): %s", SOURCE_RULE, self.proposal.describe())

    # ---- 人が選ぶ・やめる ----

    def accept(self) -> Optional[MenuRunner]:
        if self.proposal is None:
            self.note = "選べるメニューがありません(声で「メニューを作って」と頼む)"
            return None
        self.runner = MenuRunner(self.proposal)
        self.record("メニュー", f"選んだ({self.proposal.source}): {self.proposal.describe()}")
        self.note = f"メニューを選びました({self.proposal.source})。始めるのは F キーか「スタート」"
        self.proposal = None
        return self.runner

    def cancel(self) -> None:
        if self.runner is not None or self.proposal is not None:
            self.record("メニュー", "やめた")
        self.runner = None
        self.proposal = None
        self._waiting_since = None
        self.note = "メニューをやめました"

    def reset_user(self) -> None:
        """利用者が変わった:メニュー・提案・アドバイスを消す。"""
        self.runner = self.proposal = self.advice = None
        self._waiting_since = None
        self._last_material = ""
        self.note = ""

    # ---- 練習後のアドバイス ----

    def request_advice(self, now: float) -> None:
        s = self.summary_fn()
        if s.shots and self._gemini_ok(now):
            text = notice(f"練習の終わり。{s.notice_body()}。この数字だけを根拠に、2 文以内でアドバイスしてください。")
            if self.assistant.send_notice(text, now, tag=TAG_ADVICE):
                self.note = "Gemini にアドバイスを頼みました"
                self.record("アドバイス", "Gemini に頼んだ(集計の数字を送った)")
                return
        self.advice = ("決まり", rule_advice(s))
        self.note = "Gemini が使えないので、決まった形の一言を出しました"
        self.record("アドバイス", f"決まり: {self.advice[1]}")

    def on_summary_call(self, call, now: float) -> None:
        """Gemini の get_practice_summary:E キー・P キーと同じ集計の数字を返す。

        purpose=advice(既定)は選手が声でアドバイスを頼んだとき(返事をアドバイスとして残す)、
        purpose=menu は声でメニューを頼んだとき。
        """
        s = self.summary_fn()
        if (call.args or {}).get("purpose") == "menu":
            if s.shots:
                detail = f"{s.notice_body()}。この数字を根拠に、選手と短く相談して propose_menu でメニューを提案してください。"
            else:
                detail = "まだ発射していないので、集計の数字はありません。選手と短く相談して propose_menu でメニューを提案してください。"
            if self.assistant.answer_tool(call, True, detail):
                self.note = "声でメニューを頼まれたので、Gemini に集計の数字を渡しました"
                self.record("メニュー", "声で頼まれた(集計の数字を Gemini に渡した)")
            return
        if s.shots:
            detail = f"{s.notice_body()}。この数字だけを根拠に、2 文以内でアドバイスしてください。"
        else:
            detail = "まだ発射していないので、集計の数字はありません。練習してから聞いてもらうよう伝えてください。"
        if self.assistant.answer_tool(call, True, detail, tag=TAG_ADVICE):
            self.note = "声で頼まれたので、Gemini に集計の数字を渡しました"
            self.record("アドバイス", "声で頼まれた(集計の数字を Gemini に渡した)")

    # ---- 画面 ----

    def screen_lines(self, now: float) -> List[str]:
        lines = []
        if self.runner is not None:
            lines.append(self.runner.describe(now))
        if self.proposal is not None:
            how = ("声で「それでお願い」で選ぶ /「メニューをやめて」" if self._gemini_connected()
                   else "N キーで選ぶ / B キーでやめる")
            lines.append(f"メニューの提案({self.proposal.source}): {self.proposal.describe()}  [{how}]")
        if self.note:
            lines.append(f"  {self.note}")
        if self.advice is not None:
            lines.append(f"  アドバイス({self.advice[0]}): {self.advice[1]}")
        return lines
