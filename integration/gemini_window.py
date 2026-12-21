# -*- coding: utf-8 -*-
"""
Gemini Live の状態だけを出す、別のウィンドウ(auto_main.py)。

状態は VoiceAssistant.status()(その中の GeminiLive.status() の state)から読み、大きな日本語と背景の色で示す:
    緑:接続済み
    黄:接続中 / つなぎ直し待ち / 音声待ち
    赤:停止 / キーなし
    灰:使っていません(--no-voice、--no-gemini-live、音声を始められなかったとき)
使えない理由が分かるときは、小さく 1 行で添える(API キーは伏せ字にする)。
その下に、Gemini Live の会話のログ(VoiceAssistant.recent_log:聞き取った文・返事・「どうぞ」の合図・接続・
発射機への指示)を新しいものが下になるように出す。選手が、声が届いて聞き取れているかを確かめる用。
「どうぞ」で話しかけている間は、PC(Whisper)が聞き取った文をその場で出す。

このウィンドウは表示だけ:閉じても、描画でエラーが出ても、発射機の操作と停止はそのまま続く
(閉じられたら・エラーが出たら、このウィンドウだけ出すのをやめる)。OpenCV のウィンドウなので、
このウィンドウが前面のときも cv2.waitKey にキーが届き、スペースキーの停止が効く。
"""

import datetime
import logging
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

import config

log = logging.getLogger("launcher.gemini_window")

# voice/live.py の GeminiLive の状態(STATE_*)と同じ文字。ここで voice/ を読み込まないように写してある(テストで一致を確かめる)
LIVE_STOPPED = "停止"
LIVE_NO_KEY = "キーなし"
LIVE_CONNECTING = "接続中"
LIVE_CONNECTED = "接続済み"
LIVE_WAITING = "つなぎ直し待ち"
LIVE_IDLE = "音声待ち"
UNUSED = "使っていません"

GREEN, YELLOW, RED, GRAY, BLUE = "green", "yellow", "red", "gray", "blue"
TALK_TITLE = "話してください"     # 「どうぞ」の後(話しかけ中。声を Gemini に送っている)。接続の色とは別の青で出す
COLORS = {LIVE_CONNECTED: GREEN, LIVE_CONNECTING: YELLOW, LIVE_WAITING: YELLOW, LIVE_IDLE: YELLOW,
          LIVE_STOPPED: RED, LIVE_NO_KEY: RED}
# (背景, 文字) の色。BGR
PAINT = {
    GREEN: ((60, 150, 40), (255, 255, 255)),
    YELLOW: ((40, 200, 235), (20, 20, 20)),
    RED: ((50, 50, 200), (255, 255, 255)),
    GRAY: ((95, 95, 95), (235, 235, 235)),
    BLUE: ((185, 105, 25), (255, 255, 255)),
}
# 日本語フォントが無いときの英字
ASCII_TITLES = {LIVE_CONNECTED: "CONNECTED", LIVE_CONNECTING: "CONNECTING", LIVE_WAITING: "RECONNECT WAIT",
                LIVE_IDLE: "WAITING AUDIO", LIVE_STOPPED: "STOPPED", LIVE_NO_KEY: "NO KEY", UNUSED: "NOT USED",
                TALK_TITLE: "TALK NOW"}

# 会話のログの色(暗い背景の上の文字。BGR)
LOG_BG = (32, 32, 32)
LOG_COLORS = {"あなた": (255, 255, 255), "Gemini": (140, 235, 140), "合図": (235, 210, 120),
              "接続": (140, 235, 140), "切断": (90, 210, 240), "音声待ち": (90, 210, 240),
              "切り替え": (90, 210, 240), "途中で止まった": (90, 210, 240), "スピーカー": (90, 210, 240)}
LOG_OTHER_COLOR = (190, 190, 190)
MAX_TEXT = 300         # 1 件の文はここまでで切る(長い返事でも描画が重くならないように)
HEADER_HEIGHT = 156
# Gemini が呼ぶ関数の名前を、選手に分かる言葉にする
FUNCTION_WORDS = {"start_launcher": "発射を始める", "stop_launcher": "止める", "propose_menu": "メニューの提案",
                  "set_mode": "モードの切り替え"}
KIND_WORDS = {"関数": "Gemini の指示", "関数の結果": "指示の結果"}     # 状態(色の帯)の高さ。その下が会話のログ

_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")   # Google の API キーの形


def redact_keys(text: str, secret: str = "") -> str:
    """API キーを伏せ字にする(渡されたキーと、Google の API キーの形の文字)。"""
    text = str(text or "")
    if secret:
        text = text.replace(secret, "***")
    return _KEY_PATTERN.sub("***", text)


@dataclass
class LiveView:
    title: str      # 大きく出す状態(日本語)
    detail: str     # 小さく 1 行(理由。無ければ空)
    color: str      # GREEN / YELLOW / RED / GRAY
    log: list = field(default_factory=list)   # 会話のログ [(時刻, 種類, 文)]。古い順
    talking: bool = False                     # 「どうぞ」で話しかけている途中(声を Gemini に送っている)
    detail2: str = ""                         # 小さい 2 行目(話しかけ中に、PC が聞き取った文)


def log_line(entry, secret: str = "") -> tuple:
    """会話のログ 1 件 → (表示する文, 色)。"""
    t, kind, text = entry
    stamp = datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")
    text = redact_keys(text, secret)
    if kind in ("あなた", "Gemini"):
        body = f"{kind}「{text}」"
    else:
        for name, word in FUNCTION_WORDS.items():
            text = text.replace(name, word)
        body = f"[{KIND_WORDS.get(kind, kind)}] {text}"
    return f"{stamp} {body}", LOG_COLORS.get(kind, LOG_OTHER_COLOR)


def live_view(st, unused_reason: str = "", no_key: bool = False, secret: str = "") -> LiveView:
    """VoiceAssistant.status()(なければ None)→ ウィンドウに出す内容。

    unused_reason:Gemini Live を使っていない理由(--no-voice など。灰色で出す)。
    no_key:API キーが無いので Gemini Live を作らなかった(赤の「キーなし」)。
    """
    if no_key:
        return LiveView(LIVE_NO_KEY, "API キーがありません(リポジトリ直下の .env に GEMINI_API_KEY を書く)", RED)
    live = getattr(st, "live", None) if st is not None else None
    if live is None:
        return LiveView(UNUSED, unused_reason or "Gemini Live を使っていません", GRAY)
    state = live.state
    color = COLORS.get(state, YELLOW)
    log = list(getattr(st, "recent_log", []) or [])
    talking = bool(getattr(st, "ptt_open", False))
    detail2 = ""
    if talking:
        # 「どうぞ」の後:大きく「話してください」(青)。話し終わりの合図と、自動で終わるまでの秒数、聞こえた文
        state, color = TALK_TITLE, BLUE
        left = getattr(st, "ptt_left_sec", None)
        detail = ("● 送信中 ― 話し終わったら「どうぞ」"
                  + ("" if left is None else f"(あと {left:.0f} 秒で自動で終わり)"))
        heard = getattr(st, "ptt_heard", "")
        detail2 = f"聞こえた「{heard}」" if heard else "聞こえた: (まだありません)"
    elif color == GREEN:
        detail = "話しかけるときは「どうぞ」→ 話す →「どうぞ」" if getattr(st, "ptt", False) else ""
    elif state == LIVE_IDLE:
        detail = "StickS3 の音声が届いていないので、つながずに待っています"
    else:
        detail = getattr(live, "error", "") or (getattr(st, "reason", "") if state != LIVE_CONNECTING else "")
    return LiveView(state, redact_keys(detail, secret), color,
                    [(t, k, redact_keys(x, secret)) for t, k, x in log], talking, redact_keys(detail2, secret))


class GeminiLiveWindow:
    """Gemini Live の状態ウィンドウ。update() を UI の周期ごとに呼ぶ。失敗しても例外を外に出さない。"""

    def __init__(self, name: str = config.GEMINI_WINDOW_NAME, size=config.GEMINI_WINDOW_SIZE,
                 position=config.GEMINI_WINDOW_POSITION, gui=cv2, font_paths=None, layout=None):
        self.name = name
        self.layout = layout    # window_layout.WindowLayout(あれば、覚えた位置・大きさで開く)
        self.width, self.height = size
        self.position = position
        self.gui = gui
        self.enabled = True     # False になったら出すのをやめる(閉じられた・エラー)
        self.opened = False
        self.stop_reason = ""
        self._big = self._small = None
        self._wrap_cache = {}
        self._last = None       # (前に描いた内容, 画像)
        try:
            from PIL import ImageFont
            import main as manual
            for path in (font_paths if font_paths is not None else manual.FONT_CANDIDATES):
                try:
                    self._big = ImageFont.truetype(path, 46)
                    self._small = ImageFont.truetype(path, 17)
                    break
                except OSError:
                    continue
        except ImportError:
            pass

    def render(self, view: LiveView) -> np.ndarray:
        bg, fg = PAINT[view.color]
        img = np.full((self.height, self.width, 3), bg, np.uint8)
        if self._big is None:
            cv2.putText(img, "Gemini Live", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fg, 1)
            cv2.putText(img, ASCII_TITLES.get(view.title, "?"), (16, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, fg, 3)
            return img
        from PIL import Image, ImageDraw
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        draw.text((16, 10), "Gemini Live", font=self._small, fill=fg)
        draw.text((16, 42), view.title, font=self._big, fill=fg)
        if view.detail:
            draw.text((16, 100), self._fit(view.detail), font=self._small, fill=fg)
        if view.detail2:
            draw.text((16, 126), self._fit(view.detail2), font=self._small, fill=fg)
        self._draw_log(draw, view)
        return np.asarray(pil)

    def _draw_log(self, draw, view: LiveView) -> None:
        """色の帯の下に、会話のログを新しいものが下になるように出す(入りきらない古いものは出さない)。"""
        top = HEADER_HEIGHT
        if top >= self.height:
            return
        draw.rectangle((0, top, self.width, self.height), fill=LOG_BG)
        line_h = 24
        rows = max(0, (self.height - top - 8) // line_h)
        if not view.log:
            draw.text((16, top + 6), "(会話のログはまだありません)", font=self._small, fill=LOG_OTHER_COLOR)
            return
        lines = []
        for entry in view.log[-rows:] if rows else []:   # 1 件は 1 行以上なので、出せる行数より古いものは見ない
            text, color = log_line(entry)
            lines.extend((piece, color) for piece in self._wrap(text, 2))
        for i, (text, color) in enumerate(lines[-rows:] if rows else []):
            draw.text((16, top + 6 + i * line_h), text, font=self._small, fill=color)

    def _wrap(self, text: str, max_lines: int):
        """幅で折り返す(max_lines 行まで。あふれたら最後の行を「…」で切る)。毎回測らないよう覚えておく。"""
        key = (text, max_lines, self.width)
        cached = self._wrap_cache.get(key)
        if cached is not None:
            return cached
        limit = self.width - 32
        out = []
        rest = text[:MAX_TEXT]
        while rest and len(out) < max_lines:
            if self._small.getlength(rest) <= limit:
                out.append(rest)
                break
            if len(out) == max_lines - 1:
                out.append(self._fit(rest))
                break
            n = max(1, self._fits(len(rest), rest, limit))
            out.append(rest[:n])
            rest = "    " + rest[n:]
        if len(self._wrap_cache) > 500:
            self._wrap_cache.clear()
        self._wrap_cache[key] = out
        return out

    def _fits(self, n: int, text: str, limit: float, suffix: str = "") -> int:
        """text の先頭から、suffix を付けて幅 limit に収まる一番長い文字数(二分探索)。"""
        lo, hi = 0, min(len(text), n)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._small.getlength(text[:mid] + suffix) <= limit:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _fit(self, text: str) -> str:
        """幅に収まらなければ、後ろを「…」で切る(1 行だけ)。"""
        limit = self.width - 32
        text = text[:MAX_TEXT]
        if self._small.getlength(text) <= limit:
            return text
        return text[:self._fits(len(text), text, limit, "…")] + "…"

    def update(self, view: LiveView) -> None:
        if not self.enabled:
            return
        try:
            if self.opened and self.gui.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
                self._give_up("閉じられました")
                return
            if self._last is not None and self._last[0] == view:
                img = self._last[1]         # 中身が変わっていなければ描き直さない(日本語の描画は重い)
            else:
                img = self.render(view)
                self._last = (view, img)
            if not self.opened:
                # 大きさを変えられる(絵が縦横比のまま拡大・縮小する)。別のディスプレイへも動かせる
                if self.layout is not None:
                    self.layout.open(self.name, self.position, (self.width, self.height))
                else:
                    self.gui.namedWindow(self.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    self.gui.resizeWindow(self.name, self.width, self.height)
                    self.gui.moveWindow(self.name, *self.position)
                self.opened = True
            self.gui.imshow(self.name, img)
        except Exception as e:      # 表示の不具合で、発射機の操作を止めない
            self._give_up(f"表示でエラー({type(e).__name__}: {e})")
            try:
                self.gui.destroyWindow(self.name)
            except Exception:
                pass

    def _give_up(self, why: str) -> None:
        self.enabled = False
        self.stop_reason = why
        log.warning("Gemini Live の状態ウィンドウが%s。このウィンドウはもう出しません"
                    "(発射機の操作・スペースキーの停止・「ストップ」はそのまま使えます)。", why)
