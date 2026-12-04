# -*- coding: utf-8 -*-
"""日本語の文字を OpenCV の画面に描く。

main.py の Screen のフォント・折り返し・描画の部分をコピーしたもの(発射機のコードを import しないため)。
"""

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("voice.screen")

FONT_CANDIDATES = [
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "/mnt/c/Windows/Fonts/meiryo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

# BGR
WHITE = (240, 240, 240)
GRAY = (150, 150, 150)
GREEN = (90, 220, 90)
RED = (90, 90, 255)
YELLOW = (60, 210, 230)
CYAN = (230, 200, 80)


class TextScreen:
    MARGIN = 16

    def __init__(self, width: int = 1000, height: int = 820, font_size: int = 20, line: int = 28):
        self.WIDTH, self.HEIGHT, self.LINE = width, height, line
        self._wrap_cache = {}
        self._font = None
        try:
            from PIL import ImageFont
            for path in FONT_CANDIDATES:
                if Path(path).exists():
                    self._font = ImageFont.truetype(path, font_size)
                    break
        except ImportError:
            pass
        if self._font is None:
            log.warning("日本語フォント(または Pillow)が見つからないため、画面の日本語は表示できません。")

    def _text_width(self, text: str) -> float:
        if self._font is None:
            return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        return self._font.getlength(text)

    def _wrap_text(self, text: str):
        cached = self._wrap_cache.get(text)
        if cached is not None:
            return cached
        key = text
        max_width = self.WIDTH - 2 * self.MARGIN
        pieces = []
        while self._text_width(text) > max_width:
            lo, hi = 7, len(text)  # 折り返す位置を二分探索(先頭の字下げより後ろで切る)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._text_width(text[:mid]) <= max_width:
                    lo = mid
                else:
                    hi = mid - 1
            pieces.append(text[:lo])
            text = "      " + text[lo:]
        pieces.append(text)
        if len(self._wrap_cache) > 500:
            self._wrap_cache.clear()
        self._wrap_cache[key] = pieces
        return pieces

    def wrap(self, lines):
        """画面の幅に収まらない行を折り返す(2行目以降は字下げ)。"""
        return [(piece, color) for text, color in lines for piece in self._wrap_text(text)]

    def max_lines(self) -> int:
        return (self.HEIGHT - 20) // self.LINE

    def line_y(self, index: int) -> int:
        """index 行目の上端の y 座標。"""
        return 10 + index * self.LINE

    def render(self, lines) -> np.ndarray:
        """lines: (文字, BGR の色) のリスト。入りきらない分は省く。"""
        lines = lines[:self.max_lines()]
        img = np.full((self.HEIGHT, self.WIDTH, 3), 30, np.uint8)
        if self._font is None:
            for i, (text, color) in enumerate(lines):
                cv2.putText(img, text.encode("ascii", "replace").decode(), (self.MARGIN, 30 + i * self.LINE),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            return img
        from PIL import Image, ImageDraw
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        for i, (text, color) in enumerate(lines):
            # 配列は OpenCV の BGR のまま描くので、色も BGR で渡す
            draw.text((self.MARGIN, self.line_y(i)), text, font=self._font, fill=color)
        return np.array(pil)
