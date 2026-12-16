# -*- coding: utf-8 -*-
"""Gemini の API キーの読み込みと、つながるかの確認(将来、文字起こしをコマンドに変換するときにここから使う)。

キーの探し方:リポジトリ直下の .env の GEMINI_API_KEY → 無ければ環境変数 GEMINI_API_KEY。
モデル:.env(または環境変数)の GEMINI_MODEL。空なら settings.GEMINI_DEFAULT_MODEL。
Gemini Live のモデル:GEMINI_LIVE_MODEL。空なら settings.GEMINI_LIVE_DEFAULT_MODEL(使うのは voice/live.py)。

**キーそのものは、画面・ログ・CSV・例外のメッセージに絶対に出さない。** 外に出すのは「キーあり/キーなし」だけ。
例外の文にキーが混ざっていても、redact() で伏せ字にしてから出す。
check_gemini() を呼んだときだけ Gemini に通信する(読み込むだけでは通信しない)。
"""

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import settings

log = logging.getLogger("voice.llm")

KEY_NAME = "GEMINI_API_KEY"
MODEL_NAME = "GEMINI_MODEL"
LIVE_MODEL_NAME = "GEMINI_LIVE_MODEL"
SOURCE_DOTENV = ".env"
SOURCE_ENVIRON = "環境変数"

# check_gemini() の結果の種類
OK = "成功"
NO_KEY = "キーなし"
NO_LIBRARY = "google-genai が入っていない(または古い)"
AUTH = "キーが違う・権限がない"
NOT_FOUND = "モデルが見つからない"
RATE_LIMIT = "回数の制限(429)"
BUSY = "Gemini が混雑・不調(503 など)"
NETWORK = "ネットにつながらない・時間切れ"
OTHER = "その他のエラー"


@dataclass
class GeminiConfig:
    api_key: str = field(default="", repr=False)   # repr() にも出さない
    model: str = settings.GEMINI_DEFAULT_MODEL
    source: str = ""                               # SOURCE_DOTENV / SOURCE_ENVIRON / ""(キーなし)
    live_model: str = settings.GEMINI_LIVE_DEFAULT_MODEL   # Gemini Live のモデル(auto_main.py --voice)

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    def __str__(self) -> str:
        return f"GeminiConfig(キー{'あり' if self.has_key else 'なし'}, model={self.model})"


def _read_dotenv(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        from dotenv import dotenv_values
    except ImportError:
        log.warning("python-dotenv が入っていないので、.env を読めません(requirements-voice.txt を入れる)。")
        return {}
    try:
        return {k: (v or "") for k, v in dotenv_values(path).items()}
    except Exception as e:   # 読めない .env でも止めない(中身は出さない)
        log.warning(".env を読めませんでした(%s)。", type(e).__name__)
        return {}


def load_gemini_config(env_file: Path = None, environ=None) -> GeminiConfig:
    """.env → 環境変数 の順にキーを探す。見つからなくても例外にしない(キーなし)。"""
    env_file = Path(env_file) if env_file is not None else settings.ENV_FILE
    environ = os.environ if environ is None else environ
    dotenv = _read_dotenv(env_file)
    key, source = dotenv.get(KEY_NAME, "").strip(), SOURCE_DOTENV
    if not key:
        key, source = (environ.get(KEY_NAME) or "").strip(), SOURCE_ENVIRON
    if not key:
        source = ""
    model = dotenv.get(MODEL_NAME, "").strip() or (environ.get(MODEL_NAME) or "").strip() \
        or settings.GEMINI_DEFAULT_MODEL
    live_model = dotenv.get(LIVE_MODEL_NAME, "").strip() or (environ.get(LIVE_MODEL_NAME) or "").strip() \
        or settings.GEMINI_LIVE_DEFAULT_MODEL
    return GeminiConfig(api_key=key, model=model, source=source, live_model=live_model)


def status_text(cfg: GeminiConfig) -> str:
    """画面に出す文。キーの中身(先頭・末尾の数文字も)は出さない。"""
    if not cfg.has_key:
        return "Gemini:キーなし"
    return f"Gemini:キーあり({cfg.source}、モデル {cfg.model})"


def redact(text: str, key: str) -> str:
    """文の中のキーを伏せ字にする。"""
    text = str(text)
    if key:
        text = text.replace(key, "***")
    return text


@dataclass
class CheckResult:
    ok: bool
    kind: str               # OK / NO_KEY / AUTH など
    message: str = ""       # 伏せ字にした説明
    seconds: float = 0.0
    model: str = ""
    reply: str = ""         # Gemini の返事(伏せ字にしたもの。短く切る)

    def text(self) -> str:
        if self.ok:
            return f"Gemini の確認:成功({self.seconds:.1f} 秒、モデル {self.model}、返事「{self.reply}」)"
        detail = f"。{self.message}" if self.message else ""
        return f"Gemini の確認:失敗 ― {self.kind}({self.seconds:.1f} 秒、モデル {self.model}){detail}"


def classify_error(e: BaseException) -> str:
    code = getattr(e, "code", None)
    if not isinstance(code, int):
        code = getattr(e, "status_code", None)
    if isinstance(e, (ImportError, AttributeError)):
        return NO_LIBRARY
    if isinstance(code, int):
        if code in (401, 403):
            return AUTH
        if code == 404:
            return NOT_FOUND
        if code == 429:
            return RATE_LIMIT
        if code >= 500:
            return BUSY
        if code == 400 and "key" in str(e).lower():
            return AUTH
    name = type(e).__name__.lower()
    if isinstance(e, (ConnectionError, TimeoutError, OSError)) or "connect" in name or "timeout" in name:
        return NETWORK
    return OTHER


def _default_client(api_key: str):
    from google import genai
    return genai.Client(api_key=api_key)


def check_gemini(cfg: GeminiConfig, client_factory=None, prompt: str = settings.GEMINI_CHECK_PROMPT) -> CheckResult:
    """短い文を 1 回送って、つながるかを確かめる。どんなエラーでも例外にせず、結果で返す。

    呼び方は mic_IMU.ipynb と同じ client.interactions.create(model=..., input=...)。
    """
    start = time.monotonic()
    if not cfg.has_key:
        return CheckResult(False, NO_KEY, ".env か環境変数に GEMINI_API_KEY を入れる", model=cfg.model)
    factory = client_factory or _default_client
    try:
        client = factory(cfg.api_key)
        response = client.interactions.create(model=cfg.model, input=prompt)
        reply = (getattr(response, "output_text", "") or "").strip().replace("\n", " ")
        return CheckResult(True, OK, seconds=time.monotonic() - start, model=cfg.model,
                           reply=redact(reply, cfg.api_key)[:40])
    except Exception as e:
        kind = classify_error(e)
        message = redact(f"{type(e).__name__}: {e}", cfg.api_key)
        if len(message) > 200:
            message = message[:200] + "…"
        return CheckResult(False, kind, message, seconds=time.monotonic() - start, model=cfg.model)
