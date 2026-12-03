# -*- coding: utf-8 -*-
"""StickS3 のマイク → 文字起こし → コマンドの判定(音声テスト版の部品)。

auto_main.py に組み込むときは VoicePipeline だけを使う:

    from voice import VoicePipeline
    voice = VoicePipeline(); voice.start()
    for r in voice.results(): ...   # r.command.kind が "start" / "stop" / "none"
    voice.stop()

発射機のコード(launcher など)は import しない。
"""

from .commands import LABELS, NONE, START, STOP, CommandResult, classify, normalize
from .pipeline import VoicePipeline, VoiceResult, VoiceStatus, judge
from .segmenter import Segmenter, SegmenterConfig, Utterance

__all__ = ["LABELS", "NONE", "START", "STOP", "CommandResult", "classify", "normalize",
           "VoicePipeline", "VoiceResult", "VoiceStatus", "judge", "Segmenter", "SegmenterConfig", "Utterance"]
