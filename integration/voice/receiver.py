# -*- coding: utf-8 -*-
"""StickS3 からの音声を TCP で受け取るサーバー(別スレッド)。

StickS3 が PC に接続しにくる。つなげるのは 1 台だけで、新しい接続が来たら古い接続は切る
(StickS3 がつなぎ直したとき、古い接続が残っていても困らないように)。
受け取った音声は on_audio(samples(int16), 受け取った時刻(monotonic), StickS3 の時刻ms) で渡す。
音声以外の種類のパケットは今は読み飛ばす。
"""

import logging
import select
import socket
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import settings
from .protocol import PacketReader, ProtocolError
from .segmenter import dbfs

log = logging.getLogger("voice.receiver")


@dataclass
class ReceiverStatus:
    listening: bool = False
    port: int = 0
    connected: bool = False
    peer: str = ""
    connected_since: float = None   # monotonic
    last_packet_time: float = None  # monotonic
    level_dbfs: float = -120.0      # 直前に届いた音声の音量
    peak_dbfs: float = -120.0       # 少しの間の最大(ゆっくり下がる。表示用)
    audio_packets: int = 0
    skipped_packets: int = 0
    connections: int = 0
    stick_ms: int = None


class AudioReceiver:
    def __init__(self, port: int = settings.LISTEN_PORT, host: str = settings.LISTEN_HOST,
                 on_audio=None, on_disconnect=None, idle_timeout_sec: float = settings.RECV_IDLE_TIMEOUT_SEC):
        self._host, self._port = host, port
        self._on_audio = on_audio
        self._on_disconnect = on_disconnect
        self._idle_timeout = idle_timeout_sec
        self._lock = threading.Lock()
        self._status = ReceiverStatus(port=port)
        self._stop = threading.Event()
        self._thread = None
        self._server = None
        self._client = None
        self._reader = None

    @property
    def port(self) -> int:
        return self._port

    def start(self) -> None:
        """待ち受けを始める。ポートが使えないときは、ここで例外になる。"""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):    # Windows:同じポートを他のプログラムと取り合わない
            server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(2)
        self._port = server.getsockname()[1]   # 0 を指定したときに、実際のポートが分かるように
        self._server = server
        with self._lock:
            self._status.listening = True
            self._status.port = self._port
        self._thread = threading.Thread(target=self._run, name="voice-receiver", daemon=True)
        self._thread.start()
        log.info("StickS3 からの接続を待っています(ポート %d)。", self._port)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._close_client("終了するため")
        if self._server is not None:
            self._server.close()
            self._server = None
        with self._lock:
            self._status.listening = False

    def status(self) -> ReceiverStatus:
        with self._lock:
            s = ReceiverStatus(**self._status.__dict__)
        # 表示の最大値は 1 秒で 20dB ほど下げていく
        if s.last_packet_time is not None:
            s.peak_dbfs = max(-120.0, s.peak_dbfs - 20.0 * (time.monotonic() - s.last_packet_time))
        if not s.connected:
            s.level_dbfs = s.peak_dbfs = -120.0
        return s

    # ---- スレッドの中 ----

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                sockets = [self._server] + ([self._client] if self._client is not None else [])
                try:
                    readable, _, _ = select.select(sockets, [], [], 0.2)
                except (OSError, ValueError):
                    if self._stop.is_set():
                        return
                    raise
                if self._server in readable:
                    self._accept()
                if self._client is not None and self._client in readable:
                    self._receive()
                self._check_idle()
        except Exception:
            log.exception("受信のスレッドがエラーで止まりました。")
            self._close_client("エラーのため")

    def _accept(self) -> None:
        conn, addr = self._server.accept()
        if self._client is not None:
            self._close_client("新しい接続が来たため")
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setblocking(False)
        self._client = conn
        self._reader = PacketReader()
        now = time.monotonic()
        with self._lock:
            self._status.connected = True
            self._status.peer = f"{addr[0]}:{addr[1]}"
            self._status.connected_since = now
            self._status.last_packet_time = now
            self._status.connections += 1
        log.info("StickS3 が接続しました(%s)。", self._status.peer)

    def _receive(self) -> None:
        try:
            data = self._client.recv(65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError as e:
            self._close_client(f"受信エラー: {e}")
            return
        if not data:
            self._close_client("相手が接続を閉じました")
            return
        now = time.monotonic()
        try:
            packets = self._reader.feed(data)
        except ProtocolError as e:
            self._close_client(f"形式の誤り: {e}")
            return
        with self._lock:
            self._status.last_packet_time = now
            self._status.skipped_packets = self._reader.skipped
        for p in packets:
            samples = np.frombuffer(p.payload, "<i2")
            level = dbfs(samples)
            with self._lock:
                s = self._status
                s.audio_packets += 1
                s.level_dbfs = level
                s.peak_dbfs = max(level, s.peak_dbfs - 20.0 * 0.02)
                s.stick_ms = p.stick_ms
            if self._on_audio is not None:
                self._on_audio(samples, now, p.stick_ms)

    def _check_idle(self) -> None:
        if self._client is None:
            return
        with self._lock:
            last = self._status.last_packet_time
        if last is not None and time.monotonic() - last > self._idle_timeout:
            self._close_client(f"{self._idle_timeout:.0f} 秒間データが届かないため")

    def _close_client(self, reason: str) -> None:
        client, self._client = self._client, None
        if client is None:
            return
        try:
            client.close()
        except OSError:
            pass
        with self._lock:
            peer = self._status.peer
            self._status.connected = False
            self._status.level_dbfs = self._status.peak_dbfs = -120.0
        log.warning("StickS3 との接続が切れました(%s、%s)。", peer, reason)
        if self._on_disconnect is not None:
            try:
                self._on_disconnect()
            except Exception:
                log.exception("切断の処理でエラー")
