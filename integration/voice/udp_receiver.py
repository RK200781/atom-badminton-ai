# -*- coding: utf-8 -*-
"""今の StickS3 のファームウェアから、音声(UDP 5004)と IMU・ボタン(UDP 5001)を受け取る(別スレッド)。

TCP 版(receiver.py の AudioReceiver)と同じ形で、後ろの部品に渡す:
    on_audio(samples(int16), 受け取った時刻(monotonic), StickS3 の時刻ms)
    on_reset(理由)          区切り中の発話を捨てるとき(届かなくなった、大きく飛んだ、再起動)
    on_fill(抜けた数)       連番の抜けを無音で埋める直前(その無音も on_audio で渡す)
    on_imu(ImuSample)、on_button(ButtonCommand)

UDP には接続がないので、最後のパケットから UDP_ALIVE_SEC 以内なら「受信中」とみなす。
"""

import collections
import logging
import select
import socket
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import settings
from .segmenter import dbfs
from .udp_protocol import (AUDIO_SAMPLES, DROP, FILL, RESTART, BadPacket, ButtonCommand, ImuSample, SequenceTracker,
                           Unwrapper, parse_audio_packet, parse_text_packet)

log = logging.getLogger("voice.udp")

PROTOCOL_UDP = "udp"


@dataclass
class UdpReceiverStatus:
    protocol: str = PROTOCOL_UDP
    listening: bool = False
    audio_port: int = 0
    imu_port: int = 0
    device_id: str = ""
    receiving: bool = False         # 音声が最後のパケットから UDP_ALIVE_SEC 以内に届いている
    peer: str = ""                  # 送信元の IP
    last_packet_time: float = None  # 音声(monotonic)
    level_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    audio_packets: int = 0          # 受け付けた音声パケット
    audio_rate: float = 0.0         # 直近 1 秒の音声パケットの数
    filled_packets: int = 0         # 連番の抜けを無音で埋めた数
    big_gaps: int = 0               # 大きく飛んで、区切り中の発話を捨てた回数
    lost_in_big_gaps: int = 0
    restarts: int = 0               # 連番が大きく戻った(StickS3 の再起動)回数
    dropped_old: int = 0            # 順番違い・重複で捨てた数
    bad_packets: int = 0            # 形式が合わずに捨てた数(音声・IMU の行)
    other_device_packets: int = 0   # ほかの装置ID なので捨てた数
    other_devices: tuple = ()
    stick_us: int = None            # 直前の音声の StickS3 の時刻(一周を直した値)
    imu_receiving: bool = False
    imu_peer: str = ""
    imu_packets: int = 0
    imu_rate: float = 0.0           # 直近 1 秒の IMU の数
    latest_imu: ImuSample = None
    buttons: int = 0
    last_button: ButtonCommand = None
    extra: dict = field(default_factory=dict)

    # TCP 版の ReceiverStatus と同じ名前でも読めるように
    @property
    def connected(self) -> bool:
        return self.receiving

    @property
    def port(self) -> int:
        return self.audio_port


class UdpReceiver:
    def __init__(self, audio_port: int = settings.UDP_AUDIO_PORT, imu_port: int = settings.UDP_IMU_PORT,
                 host: str = settings.UDP_LISTEN_HOST, device_id: str = settings.DEVICE_ID,
                 on_audio=None, on_reset=None, on_fill=None, on_imu=None, on_button=None,
                 alive_sec: float = settings.UDP_ALIVE_SEC, tracker: SequenceTracker = None):
        self._host = host
        self._audio_port, self._imu_port = audio_port, imu_port
        self.device_id = device_id
        self._on_audio, self._on_reset, self._on_fill = on_audio, on_reset, on_fill
        self._on_imu, self._on_button = on_imu, on_button
        self._alive = alive_sec
        self._tracker = tracker or SequenceTracker(alive_sec=alive_sec)
        self._time = Unwrapper()
        self._lock = threading.Lock()
        self._status = UdpReceiverStatus(audio_port=audio_port, imu_port=imu_port, device_id=device_id)
        self._audio_times = collections.deque()
        self._imu_times = collections.deque()
        self._other = set()
        self._stop = threading.Event()
        self._thread = None
        self._audio_sock = self._imu_sock = None
        self._was_receiving = False
        self._imu_was_receiving = False
        self._reported = (0, 0, 0)     # ログに出した 埋めた数・順番違い・形式違い

    @property
    def audio_port(self) -> int:
        return self._audio_port

    @property
    def imu_port(self) -> int:
        return self._imu_port

    @property
    def port(self) -> int:
        return self._audio_port

    def start(self) -> None:
        """受信を始める。ポートが使えないときは、ここで例外になる。"""
        self._audio_sock = self._open(self._audio_port)
        try:
            self._imu_sock = self._open(self._imu_port)
        except OSError:
            self._audio_sock.close()
            self._audio_sock = None
            raise
        self._audio_port = self._audio_sock.getsockname()[1]   # 0 を指定したときに、実際のポートが分かるように
        self._imu_port = self._imu_sock.getsockname()[1]
        with self._lock:
            self._status.listening = True
            self._status.audio_port, self._status.imu_port = self._audio_port, self._imu_port
        self._thread = threading.Thread(target=self._run, name="voice-udp", daemon=True)
        self._thread.start()
        log.info("StickS3 からの UDP を待っています(音声 %d 番、IMU・ボタン %d 番、装置ID %s)。",
                 self._audio_port, self._imu_port, self.device_id)

    def _open(self, port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):    # Windows:同じポートを他のプログラムと取り合わない
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, settings.UDP_RCVBUF_BYTES)
        except OSError as e:
            log.warning("受信バッファを大きくできませんでした: %s", e)
        try:
            sock.bind((self._host, port))
        except OSError:
            sock.close()
            raise
        sock.setblocking(False)
        return sock

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        for sock in (self._audio_sock, self._imu_sock):
            if sock is not None:
                sock.close()
        self._audio_sock = self._imu_sock = None
        with self._lock:
            self._status.listening = False

    def status(self) -> UdpReceiverStatus:
        now = time.monotonic()
        with self._lock:
            s = UdpReceiverStatus(**self._status.__dict__)
            self._trim(self._audio_times, now)
            self._trim(self._imu_times, now)
            s.audio_rate, s.imu_rate = float(len(self._audio_times)), float(len(self._imu_times))
            t = self._tracker
            s.filled_packets, s.big_gaps, s.lost_in_big_gaps = t.filled, t.big_gaps, t.lost_in_big_gaps
            s.restarts, s.dropped_old = t.restarts, t.dropped_old
            s.other_devices = tuple(sorted(self._other))
        s.receiving = s.last_packet_time is not None and now - s.last_packet_time <= self._alive
        s.imu_receiving = s.latest_imu is not None and now - s.latest_imu.pc_time <= self._alive
        if s.last_packet_time is not None:
            s.peak_dbfs = max(-120.0, s.peak_dbfs - 20.0 * (now - s.last_packet_time))
        if not s.receiving:
            s.level_dbfs = s.peak_dbfs = -120.0
        return s

    @staticmethod
    def _trim(times, now):
        while times and now - times[0] > 1.0:
            times.popleft()

    # ---- スレッドの中 ----

    def _run(self) -> None:
        next_report = time.monotonic() + 1.0
        try:
            while not self._stop.is_set():
                try:
                    readable, _, _ = select.select([self._audio_sock, self._imu_sock], [], [], 0.1)
                except (OSError, ValueError):
                    if self._stop.is_set():
                        return
                    raise
                if self._audio_sock in readable:
                    self._drain(self._audio_sock, self._handle_audio)
                if self._imu_sock in readable:
                    self._drain(self._imu_sock, self._handle_text)
                now = time.monotonic()
                self._check_alive(now)
                if now >= next_report:
                    next_report = now + 1.0
                    self._report()
        except Exception:
            log.exception("UDP の受信のスレッドがエラーで止まりました。")

    def _drain(self, sock, handler) -> None:
        """溜まっている分をすべて読む(遅れが溜まらないように)。"""
        for _ in range(1000):
            try:
                data, addr = sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return
            except ConnectionResetError:
                continue    # Windows で、ICMP の到達不能が届いたとき。無視してよい
            handler(data, addr, time.monotonic())

    def _handle_audio(self, data, addr, now) -> None:
        try:
            p = parse_audio_packet(data)
        except BadPacket:
            with self._lock:
                self._status.bad_packets += 1
            return
        if p.device_id != self.device_id:
            self._count_other(p.device_id)
            return
        with self._lock:
            decision = self._tracker.check(p.seq, now)
        if decision.action == DROP:
            return
        if decision.action == RESTART:
            self._time.reset()
            if decision.reason != "最初のパケット" and "届かなかった後" not in decision.reason:
                log.warning("音声の連番:%s。区切り中の発話があれば捨てて、新しく始めます。", decision.reason)
                self._call(self._on_reset, decision.reason)
        stick_us = self._time(p.stick_us)
        stick_ms = stick_us // 1000
        if decision.action == FILL:
            self._call(self._on_fill, decision.missing)
            silence = np.zeros(decision.missing * AUDIO_SAMPLES, np.int16)
            fill_ms = decision.missing * AUDIO_SAMPLES * 1000 // settings.SAMPLE_RATE
            self._call(self._on_audio, silence, now, stick_ms - fill_ms)
        level = dbfs(p.samples)
        with self._lock:
            s = self._status
            if not self._was_receiving:
                self._was_receiving = True
                log.info("StickS3 から音声が届き始めました(%s、装置ID %s)。", addr[0], p.device_id)
            s.peer = addr[0]
            s.last_packet_time = now
            s.audio_packets += 1
            s.level_dbfs = level
            s.peak_dbfs = max(level, s.peak_dbfs - 20.0 * 0.02)
            s.stick_us = stick_us
            self._audio_times.append(now)
        self._call(self._on_audio, p.samples, now, stick_ms)

    def _handle_text(self, data, addr, now) -> None:
        items, bad = parse_text_packet(data)
        if bad:
            with self._lock:
                self._status.bad_packets += bad
        wall = time.time()
        for item in items:
            if item.device_id != self.device_id:
                self._count_other(item.device_id)
                continue
            item.pc_time, item.wall_time = now, wall
            if isinstance(item, ImuSample):
                with self._lock:
                    s = self._status
                    if not self._imu_was_receiving:
                        self._imu_was_receiving = True
                        log.info("StickS3 から IMU が届き始めました(%s、装置ID %s)。", addr[0], item.device_id)
                    s.imu_peer = addr[0]
                    s.imu_packets += 1
                    s.latest_imu = item
                    self._imu_times.append(now)
                self._call(self._on_imu, item)
            else:
                item.peer = addr[0]
                with self._lock:
                    self._status.buttons += 1
                    self._status.last_button = item
                log.info("ボタンのコマンド:%s(%s、装置ID %s。音声の判定とは別)", item.command, addr[0], item.device_id)
                self._call(self._on_button, item)

    def _count_other(self, device_id: str) -> None:
        with self._lock:
            self._status.other_device_packets += 1
            new = device_id not in self._other
            if len(self._other) < 20:
                self._other.add(device_id)
        if new:
            log.warning("ほかの装置ID「%s」のパケットが届きました(受け付けるのは %s だけ。数えて捨てます)。",
                        device_id, self.device_id)

    def _check_alive(self, now) -> None:
        with self._lock:
            last = self._status.last_packet_time
            imu = self._status.latest_imu
            audio_lost = self._was_receiving and last is not None and now - last > self._alive
            imu_lost = self._imu_was_receiving and imu is not None and now - imu.pc_time > self._alive
            if audio_lost:
                self._was_receiving = False
            if imu_lost:
                self._imu_was_receiving = False
        if audio_lost:
            log.warning("StickS3 の音声が %.0f 秒以上届いていません(受信なし)。区切り中の発話があれば捨てます。", self._alive)
            self._call(self._on_reset, "音声が届かなくなった")
        if imu_lost:
            log.warning("StickS3 の IMU が %.0f 秒以上届いていません。", self._alive)

    def _report(self) -> None:
        """抜け・順番違い・形式違いが増えていたら、1 秒にまとめて 1 回だけログに出す。"""
        with self._lock:
            now_counts = (self._tracker.filled, self._tracker.dropped_old, self._status.bad_packets)
        filled, old, bad = (a - b for a, b in zip(now_counts, self._reported))
        self._reported = now_counts
        parts = []
        if filled:
            parts.append(f"抜け {filled} 個(無音で埋めた)")
        if old:
            parts.append(f"順番違い・重複 {old} 個(捨てた)")
        if bad:
            parts.append(f"形式が合わない {bad} 個(捨てた)")
        if parts:
            log.info("この 1 秒の受信:%s。", "、".join(parts))

    @staticmethod
    def _call(callback, *args) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            log.exception("受け取った後の処理でエラー")
