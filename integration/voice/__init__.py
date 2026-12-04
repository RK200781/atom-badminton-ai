# -*- coding: utf-8 -*-
"""StickS3 のマイク → 文字起こし → コマンドの判定(音声テスト版の部品)。

auto_main.py に組み込むときは VoicePipeline だけを使う:

    from voice import VoicePipeline
    voice = VoicePipeline(); voice.start()       # 既定は UDP(今の StickS3 のファームウェア)
    for r in voice.results(): ...   # r.command.kind が "start" / "stop" / "none"
    for imu in voice.imu_samples(): ...          # IMU(スイングの検出などに使う予定)
    for b in voice.button_commands(): ...        # StickS3 のボタン(b.source == "ボタン")
    voice.stop()

発射機のコード(launcher など)は import しない。
"""

from .commands import LABELS, NONE, START, STOP, CommandResult, classify, normalize
from .pipeline import PROTOCOL_TCP, PROTOCOL_UDP, VoicePipeline, VoiceResult, VoiceStatus, judge
from .segmenter import Segmenter, SegmenterConfig, Utterance
from .udp_protocol import BUTTON_SOURCE, ButtonCommand, ImuSample

__all__ = ["LABELS", "NONE", "START", "STOP", "CommandResult", "classify", "normalize",
           "VoicePipeline", "VoiceResult", "VoiceStatus", "judge", "Segmenter", "SegmenterConfig", "Utterance",
           "PROTOCOL_TCP", "PROTOCOL_UDP", "BUTTON_SOURCE", "ButtonCommand", "ImuSample"]
