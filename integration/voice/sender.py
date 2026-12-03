# -*- coding: utf-8 -*-
"""wav などの音を、StickS3 と同じ形式で TCP 送信する(実機なしで試すため)。"""

import logging
import socket
import threading
import time

import numpy as np

from . import settings
from .protocol import encode_packet

log = logging.getLogger("voice.sender")

CHUNK_SAMPLES = 320   # 20ms(StickS3 と同じ)


def send_samples(host: str, port: int, samples: np.ndarray, realtime: bool = True,
                 stop_event: threading.Event = None, tail_silence_sec: float = 1.5,
                 connect_timeout_sec: float = 5.0) -> int:
    """音を送る。最後に tail_silence_sec の無音を足す(発話の終わりが判断されるように)。送ったパケット数を返す。

    realtime=True なら実際の速さで送る(StickS3 と同じ)。False ならできるだけ速く送る。
    """
    rate = settings.SAMPLE_RATE
    samples = np.concatenate([np.asarray(samples, np.int16), np.zeros(int(tail_silence_sec * rate), np.int16)])
    deadline = time.monotonic() + connect_timeout_sec
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=2.0)
            break
        except OSError:
            if time.monotonic() > deadline or (stop_event is not None and stop_event.is_set()):
                raise
            time.sleep(0.2)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sent = 0
    start = time.monotonic()
    try:
        for i in range(0, len(samples), CHUNK_SAMPLES):
            if stop_event is not None and stop_event.is_set():
                break
            chunk = samples[i:i + CHUNK_SAMPLES]
            stick_ms = int(i * 1000 / rate)
            sock.sendall(encode_packet(settings.PACKET_TYPE_AUDIO, stick_ms, chunk.astype("<i2").tobytes()))
            sent += 1
            if realtime:
                wait = start + (i + len(chunk)) / rate - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
    finally:
        sock.close()
    return sent
