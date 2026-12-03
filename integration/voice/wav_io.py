# -*- coding: utf-8 -*-
"""wav の読み書き(標準ライブラリの wave を使う)。

読むときは 16kHz・16bit・モノラルにそろえる(ステレオは平均、8bit・24bit・32bit は 16bit に、
サンプリング周波数が違えば直線で補間して変換する。比べるための簡易な変換)。
"""

import wave
from pathlib import Path

import numpy as np

from . import settings


def read_wav(path, target_rate: int = settings.SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        data = (np.frombuffer(raw, np.uint8).astype(np.int32) - 128) << 8
    elif width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.int32)
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        data = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8) >> 16   # 符号付き 24bit → 16bit
    elif width == 4:
        data = np.frombuffer(raw, "<i4").astype(np.int64) >> 16
    else:
        raise ValueError(f"{path}: {width * 8}bit の wav には対応していません")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    data = np.asarray(data, np.float64)
    if rate != target_rate and data.size:
        n_out = int(round(data.size * target_rate / rate))
        data = np.interp(np.linspace(0, data.size - 1, n_out), np.arange(data.size), data)
    return np.clip(np.round(data), -32768, 32767).astype(np.int16)


def write_wav(path, samples: np.ndarray, rate: int = settings.SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, "<i2").tobytes())
    return path


def to_float32(samples: np.ndarray) -> np.ndarray:
    """Whisper に渡す形(-1〜1 の float32)。"""
    return np.asarray(samples, np.float32) / 32768.0
