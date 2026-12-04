#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wav ファイルを StickS3 と同じ形式(16kHz・16bit・モノラル)で送る。
実機がなくても voice_test.py を試せる(別のターミナルで voice_test.py を起動しておく)。

    python integration\\voice_send_wav.py X.wav                       UDP で 127.0.0.1 の 5004 に実際の速さで送る
    python integration\\voice_send_wav.py X.wav --imu                 合成した IMU(100Hz)も 5001 に送る
    python integration\\voice_send_wav.py X.wav --drop 0.05 --reorder 0.02    わざと 5% 落とし、2% 順番を入れ替える
    python integration\\voice_send_wav.py X.wav --button START        送る前にボタンのコマンドも送る
    python integration\\voice_send_wav.py X.wav --fast                できるだけ速く送る
    python integration\\voice_send_wav.py X.wav --repeat 3 --gap 2    3 回、2 秒の無音をはさんで送る
    python integration\\voice_send_wav.py X.wav --protocol tcp --port 5005   TCP(sticks3_voice.ino の形式)で送る

16kHz・モノラル以外の wav は変換してから送る。
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from voice import settings
from voice.sender import send_samples, send_samples_udp
from voice.wav_io import read_wav


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="wav を StickS3 と同じ形式で送る")
    p.add_argument("wav", type=Path, nargs="+")
    p.add_argument("--protocol", choices=["udp", "tcp"], default="udp", help="送る方式(既定 udp:今のファームウェア)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--audio-port", type=int, default=settings.UDP_AUDIO_PORT, help="UDP:音声のポート")
    p.add_argument("--imu-port", type=int, default=settings.UDP_IMU_PORT, help="UDP:IMU・ボタンのポート")
    p.add_argument("--device-id", default=settings.DEVICE_ID, help=f"UDP:装置ID(既定 {settings.DEVICE_ID})")
    p.add_argument("--imu", action="store_true", help="UDP:合成した IMU の行(100Hz)も送る")
    p.add_argument("--button", action="append", default=[], metavar="START|STOP",
                   help="UDP:音より先に、ボタンのコマンドを送る(くり返し指定できる)")
    p.add_argument("--drop", type=float, default=0.0, help="UDP:音声パケットをわざと落とす割合(例 0.05)")
    p.add_argument("--reorder", type=float, default=0.0, help="UDP:音声パケットの順番をわざと入れ替える割合(例 0.02)")
    p.add_argument("--seed", type=int, default=None, help="UDP:落とす・入れ替えるパケットの選び方を固定する")
    p.add_argument("--start-us", type=int, default=0,
                   help="UDP:時刻_us の始まり(4294000000 などにすると、一周をまたぐ試験になる)")
    p.add_argument("--port", type=int, default=settings.LISTEN_PORT, help="TCP:受信側のポート")
    p.add_argument("--fast", action="store_true", help="実際の速さでなく、できるだけ速く送る")
    p.add_argument("--repeat", type=int, default=1, help="くり返す回数")
    p.add_argument("--gap", type=float, default=1.5, help="ファイルの間にはさむ無音の秒数")
    args = p.parse_args(argv)

    gap = np.zeros(int(args.gap * settings.SAMPLE_RATE), np.int16)
    pieces = []
    for _ in range(args.repeat):
        for path in args.wav:
            if not path.exists():
                print(f"見つかりません: {path}", file=sys.stderr)
                return 2
            pieces += [read_wav(path), gap]
    samples = np.concatenate(pieces)
    speed = "できるだけ速く" if args.fast else "実際の速さで"
    if args.protocol == "udp":
        print(f"UDP で {args.host}:{args.audio_port} に {len(samples) / settings.SAMPLE_RATE:.1f} 秒の音を送ります"
              f"(装置ID {args.device_id}、{speed}"
              + (f"、IMU も {args.imu_port} に" if args.imu else "")
              + (f"、落とす {args.drop:.0%}" if args.drop else "") + (f"、入れ替え {args.reorder:.0%}" if args.reorder else "")
              + ")…", flush=True)
        try:
            imu_port = args.imu_port if (args.imu or args.button) else None
            stats = send_samples_udp(args.host, args.audio_port, samples, device_id=args.device_id,
                                     realtime=not args.fast, imu_port=imu_port, drop=args.drop, reorder=args.reorder,
                                     seed=args.seed, stick_us_start=args.start_us, commands=args.button,
                                     imu=args.imu)
        except OSError as e:
            print(f"送れませんでした: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("中断しました。")
            return 1
        print(f"送り終えました(音声 {stats.sent} 個、わざと落とした {stats.dropped} 個、入れ替え {stats.reordered} 回、"
              f"IMU {stats.imu_sent} 行)。UDP は届いたかが送る側では分からないので、voice_test.py の画面で確かめる。")
        return 0
    print(f"TCP で {args.host}:{args.port} に {len(samples) / settings.SAMPLE_RATE:.1f} 秒の音を送ります({speed})…",
          flush=True)
    try:
        n = send_samples(args.host, args.port, samples, realtime=not args.fast)
    except OSError as e:
        print(f"接続できませんでした: {e}(voice_test.py を起動しているか、ポートが合っているか確認)", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("中断しました。")
        return 1
    print(f"送り終えました({n} 個のパケット)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
