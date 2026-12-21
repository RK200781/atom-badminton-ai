# -*- coding: utf-8 -*-
"""文字起こしした文 → コマンドの判定(文字列だけを扱う関数。実行はしない)。

    ストップ:発話のどこかに STOP_WORDS が含まれていれば(安全のため緩く判定する)。両方あればストップを優先
    スタート:発話全体がほぼ START_WORDS だけのとき(記号・空白・「!」は無視。1〜2 回続けて言ったのも可)
    初心者モード・通常モード:発話全体が、モードの名前(と「にして」などの語尾)だけのとき
    それ以外:コマンドなし

表記ゆれは normalize() で吸収する(全角・半角、ひらがな→カタカナ、英字は小文字、記号と空白は除く、
長音の「〜」「~」「-」は「ー」にそろえて、続いた「ー」は 1 つにし、前後の「ー」は除く)。

今後、向き(「ひだり15、うえ10、ふつう」→ l15-u10-s2)や結果(「1m足りない」)を足すときは、
判定の関数を RULES に足す(先にあるものが優先)。Gemini などで判定するときは method を変えて
同じ CommandResult を返す。
"""

import re
import unicodedata
from dataclasses import dataclass

from . import settings

START = "start"
STOP = "stop"
BEGINNER = "beginner"     # 初心者モードにする
NORMAL = "normal"         # 通常モードにする
MODE_KINDS = (BEGINNER, NORMAL)
NONE = "none"

LABELS = {START: "スタート", STOP: "ストップ", BEGINNER: "初心者モード", NORMAL: "通常モード", NONE: "コマンドなし"}
# 正解の欄に手で書いた言葉 → 判定。日本語・英語のどちらでもよい
LABEL_ALIASES = {"スタート": START, "start": START, "ストップ": STOP, "stop": STOP,
                 "初心者モード": BEGINNER, "beginner": BEGINNER, "通常モード": NORMAL, "normal": NORMAL,
                 "コマンドなし": NONE, "なし": NONE, "none": NONE, "-": NONE}

METHOD_RULE = "ルール"


@dataclass(frozen=True)
class CommandResult:
    kind: str                  # START / STOP / BEGINNER / NORMAL / NONE
    matched: str = ""          # 一致した言葉(設定の一覧に書いたとおりの表記)
    normalized: str = ""       # 判定に使った、正規化した文
    method: str = METHOD_RULE  # 判定の方法(今はルールだけ。将来 Gemini など)
    detail: str = ""           # 将来の拡張用(向きのラベル l15-u10-s2 など)

    @property
    def label(self) -> str:
        return LABELS[self.kind]


_LONG_VOWELS = re.compile(r"[〜～~\-‐‑–—―ｰ]")
_REPEATED_LONG = re.compile(r"ー{2,}")


def _hira_to_kata(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _hira_to_kata(_LONG_VOWELS.sub("ー", text))
    # 文字(かな・漢字・英字)と数字と「ー」だけ残す
    text = "".join(c for c in text if c == "ー" or unicodedata.category(c)[0] in "LN")
    # 語尾を伸ばした「スタートー」も同じにする(前後の「ー」は除く)
    return _REPEATED_LONG.sub("ー", text).strip("ー")


def _stop_rule(norm: str):
    for word in settings.STOP_WORDS:
        if normalize(word) in norm:
            return CommandResult(STOP, matched=word, normalized=norm)
    return None


def _start_rule(norm: str):
    for word in settings.START_WORDS:
        w = normalize(word)
        for n in range(1, settings.START_MAX_REPEAT + 1):
            if norm == w * n:
                return CommandResult(START, matched=word, normalized=norm)
    return None


def _mode_rule(norm: str):
    for kind, words in ((BEGINNER, settings.BEGINNER_WORDS), (NORMAL, settings.NORMAL_WORDS)):
        for word in words:
            if any(norm == normalize(word + suffix) for suffix in settings.MODE_SUFFIXES):
                return CommandResult(kind, matched=word, normalized=norm)
    return None


def rally_label(text: str) -> str:
    """「当たり」「空振り」「見送り」だけの発話なら、打ち返せたかの結果("hit" など)。それ以外は ""。2 回続けて言ってもよい。"""
    norm = normalize(text)
    for result, words in settings.RALLY_WORDS.items():
        if norm and any(norm in (normalize(w), normalize(w) * 2) for w in words):
            return result
    return ""


# 先にあるものが優先(ストップを先に調べる)
RULES = [_stop_rule, _start_rule, _mode_rule]


def classify(text: str) -> CommandResult:
    norm = normalize(text)
    if norm:
        for rule in RULES:
            result = rule(norm)
            if result is not None:
                return result
    return CommandResult(NONE, normalized=norm)


def parse_label(text: str):
    """正解の欄に書かれた言葉を判定(START / STOP / BEGINNER / NORMAL / NONE)にする。空や読めないときは None。"""
    t = (text or "").strip()
    if not t:
        return None
    return LABEL_ALIASES.get(t) or LABEL_ALIASES.get(t.lower())


def _ptt_pattern():
    words = sorted({normalize(w) for w in settings.PTT_KEYWORDS} - {""}, key=len, reverse=True)
    # normalize は語尾の「ー」を落とすので(「どーぞー」→「ドーゾ」)、続く「ー」もまとめて合図とする
    return re.compile("(?:" + "|".join(re.escape(w) for w in words) + ")ー*") if words else None


def _ptt_parts(text: str):
    """(normalize した文、合図とみなさない言葉の位置を守るための置き換え表)。"""
    norm = normalize(text)
    kept = {}
    for i, word in enumerate(settings.PTT_NOT_KEYWORDS):
        mark = chr(0xE000 + i)      # 私用領域の文字で一時的に置き換える
        if normalize(word) in norm:
            norm = norm.replace(normalize(word), mark)
            kept[mark] = normalize(word)
    return norm, kept


def count_ptt_keywords(text: str) -> int:
    """文の中の「どうぞ」(トランシーバー式の合図。settings.PTT_KEYWORDS)の数。
    「どうぞよろしく」など(PTT_NOT_KEYWORDS)は数えない。"""
    pattern = _ptt_pattern()
    if pattern is None:
        return 0
    norm, _ = _ptt_parts(text)
    return len(pattern.findall(norm))


def strip_ptt_keywords(text: str) -> str:
    """合図の「どうぞ」を除いた文(normalize したもの)。合図だけなら ""。"""
    pattern = _ptt_pattern()
    norm, kept = _ptt_parts(text)
    if pattern is not None:
        norm = pattern.sub("", norm)
    for mark, word in kept.items():
        norm = norm.replace(mark, word)
    return norm
