#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wav ファイルを StickS3 と同じ形式(16kHz・16bit・モノラル、見出し付きのパケット)で TCP 送信する。
実機がなくても voice_test.py を試せる(別のターミナルで voice_test.py を起動しておく)。

    python integration\\voice_send_wav.py X.wav                       127.0.0.1:5005 に実際の速さで送る
    python integration\\voice_send_wav.py X.wav Y.wav --host 192.168.10.2 --port 5005
    python integration\\voice_send_wav.py X.wav --fast                できるだけ速く送る
    python integration\\voice_send_wav.py X.wav --repeat 3 --gap 2    3 回、2 秒の無音をはさんで送る

16kHz・モノラル以外の wav は変換してから送る。
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from voice import settings
from voice.sender import send_samples
from voice.wav_io import read_wav


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="wav を StickS3 と同じ形式で TCP 送信する")
    p.add_argument("wav", type=Path, nargs="+")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=settings.LISTEN_PORT)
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
    print(f"{args.host}:{args.port} に {len(samples) / settings.SAMPLE_RATE:.1f} 秒の音を送ります"
          f"({'できるだけ速く' if args.fast else '実際の速さで'})…", flush=True)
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
