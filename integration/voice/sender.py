# -*- coding: utf-8 -*-
"""wav などの音を、StickS3 と同じ形式で送る(実機なしで試すため)。

send_samples      : TCP(sticks3_voice.ino の形式)
send_samples_udp  : UDP(今のファームウェアの形式)。IMU の行(100Hz)も一緒に送れる。
                    テスト用に、パケットをわざと落とす・順番を入れ替えることもできる
"""

import logging
import math
import random
import socket
import threading
import time

from dataclasses import dataclass

import numpy as np

from . import settings
from .protocol import encode_packet
from .udp_protocol import AUDIO_SAMPLES, encode_audio_packet, encode_command_line, encode_imu_line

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


@dataclass
class UdpSendStats:
    sent: int = 0           # 送った音声パケット
    dropped: int = 0        # わざと落とした音声パケット
    reordered: int = 0      # わざと順番を入れ替えた回数
    imu_sent: int = 0       # 送った IMU の行


def synthetic_imu(t: float):
    """合成した IMU(ゆっくり揺れる。静止時の重力 1G に近い)。"""
    ax = 0.05 * math.sin(2 * math.pi * 0.5 * t)
    ay = 0.05 * math.cos(2 * math.pi * 0.5 * t)
    az = 1.0 + 0.02 * math.sin(2 * math.pi * 1.3 * t)
    gx = 20.0 * math.sin(2 * math.pi * 0.7 * t)
    gy = 10.0 * math.cos(2 * math.pi * 0.4 * t)
    gz = 5.0 * math.sin(2 * math.pi * 0.2 * t)
    return ax, ay, az, gx, gy, gz


def send_samples_udp(host: str, audio_port: int, samples: np.ndarray, device_id: str = settings.DEVICE_ID,
                     realtime: bool = True, stop_event: threading.Event = None, tail_silence_sec: float = 1.5,
                     imu_port: int = None, drop: float = 0.0, reorder: float = 0.0, seed: int = None,
                     seq_start: int = 0, stick_us_start: int = 0, commands=(), imu: bool = True) -> UdpSendStats:
    """音を UDP で送る(20ms ずつ)。最後に tail_silence_sec の無音を足す。

    imu_port を指定すると、合成した IMU の行を 100Hz で一緒に送る(imu=False ならボタンのコマンドだけ)。
    drop:音声パケットを落とす割合(0〜1)。reorder:次のパケットと順番を入れ替える割合(0〜1)。
    commands:送る前に送るボタンのコマンド(例 ["START"])。imu_port に送る。
    seq_start・stick_us_start:連番と時刻_us の始まり(一周をまたぐ試験用)。
    """
    rate = settings.SAMPLE_RATE
    samples = np.concatenate([np.asarray(samples, np.int16), np.zeros(int(tail_silence_sec * rate), np.int16)])
    pad = (-len(samples)) % AUDIO_SAMPLES
    if pad:
        samples = np.concatenate([samples, np.zeros(pad, np.int16)])
    rng = random.Random(seed)
    stats = UdpSendStats()
    held = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start = time.monotonic()
    imu_seq = 0
    try:
        for command in commands:
            if imu_port is not None:
                sock.sendto(encode_command_line(device_id, command), (host, imu_port))
        n_packets = len(samples) // AUDIO_SAMPLES
        for k in range(n_packets):
            if stop_event is not None and stop_event.is_set():
                break
            chunk = samples[k * AUDIO_SAMPLES:(k + 1) * AUDIO_SAMPLES]
            elapsed_us = k * AUDIO_SAMPLES * 1_000_000 // rate
            packet = encode_audio_packet(device_id, seq_start + k, stick_us_start + elapsed_us, chunk)
            if imu_port is not None and imu:
                for j in range(2):      # 20ms ごとに 2 行(100Hz)
                    t_us = elapsed_us + j * 10_000
                    line = encode_imu_line(device_id, imu_seq, stick_us_start + t_us, *synthetic_imu(t_us / 1e6))
                    sock.sendto(line, (host, imu_port))
                    imu_seq += 1
                    stats.imu_sent += 1
            if drop > 0 and rng.random() < drop:
                stats.dropped += 1
            elif held is None and reorder > 0 and rng.random() < reorder and k + 1 < n_packets:
                held = packet               # 次のパケットの後に送る
                stats.reordered += 1
            else:
                sock.sendto(packet, (host, audio_port))
                stats.sent += 1
                if held is not None:
                    sock.sendto(held, (host, audio_port))
                    stats.sent += 1
                    held = None
            if realtime:
                wait = start + (k + 1) * AUDIO_SAMPLES / rate - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            elif k % 20 == 19:
                time.sleep(0.002)   # 受信バッファがあふれないよう、少しだけ間をあける
        if held is not None:
            sock.sendto(held, (host, audio_port))
            stats.sent += 1
    finally:
        sock.close()
    return stats
