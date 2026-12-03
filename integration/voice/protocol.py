# -*- coding: utf-8 -*-
"""StickS3 → PC の TCP の形式。

1 つのパケット = 見出し 7 バイト + データ本体(すべてリトルエンディアン)
    種類   1 バイト(uint8)   1 = 音声(16kHz・16bit・モノラルの PCM)。2 以降は将来用
    長さ   2 バイト(uint16)  データ本体のバイト数(0〜65535)
    時刻   4 バイト(uint32)  StickS3 の起動からのミリ秒(約 49 日で 0 に戻る)
    本体   「長さ」バイト

TCP はデータが途中で分かれて届いたり、まとめて届いたりするので、PacketReader でつなぎ直す。
通信そのものは扱わない(テストしやすいように)。
"""

import struct
from dataclasses import dataclass

from . import settings

HEADER = struct.Struct("<BHI")
HEADER_SIZE = HEADER.size  # 7
MAX_PAYLOAD = 0xFFFF


class ProtocolError(Exception):
    """形式が壊れている(つなぎ直すしかない)。"""


@dataclass(frozen=True)
class Packet:
    kind: int
    stick_ms: int
    payload: bytes


def encode_packet(kind: int, stick_ms: int, payload: bytes) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"データが長すぎます({len(payload)} バイト。最大 {MAX_PAYLOAD})")
    return HEADER.pack(kind, len(payload), stick_ms & 0xFFFFFFFF) + payload


class PacketReader:
    """届いたバイト列を順に入れると、そろったパケットを返す。

    accept_kinds に無い種類は読み飛ばし、skipped に数える(今は音声だけを使う)。
    """

    def __init__(self, accept_kinds=(settings.PACKET_TYPE_AUDIO,)):
        self._buf = bytearray()
        self._accept = frozenset(accept_kinds)
        self.skipped = 0

    def feed(self, data: bytes):
        self._buf.extend(data)
        packets = []
        while len(self._buf) >= HEADER_SIZE:
            kind, length, stick_ms = HEADER.unpack_from(self._buf, 0)
            if kind == 0:
                raise ProtocolError("種類が 0 のパケットが届きました(形式がずれています)")
            if len(self._buf) < HEADER_SIZE + length:
                break
            payload = bytes(self._buf[HEADER_SIZE:HEADER_SIZE + length])
            del self._buf[:HEADER_SIZE + length]
            if kind not in self._accept:
                self.skipped += 1
                continue
            if kind == settings.PACKET_TYPE_AUDIO and length % 2:
                raise ProtocolError(f"音声のデータが奇数バイトです({length} バイト)")
            packets.append(Packet(kind, stick_ms, payload))
        return packets

    def pending_bytes(self) -> int:
        return len(self._buf)
