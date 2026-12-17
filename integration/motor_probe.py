#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
モーター(yaw=105、pitch=104)のフィードバックを読むだけの調査用スクリプト。**CAN には何も送らない**(モーターは動かない)。

    python integration\\motor_probe.py --can-channel COM4@115200
    python integration\\motor_probe.py --can-interface pcan          PCAN-USB(XCAN-USB)のとき
    python integration\\motor_probe.py --can-channel COM4@115200 --seconds 60

0.5 秒ごとに、モーターが返している 角度(生の値)・原点からの角度・速度・電流・温度・エラーを表示する。
main.py / auto_main.py と同時には使えない(同じ COM ポートを開くため)。先にそちらを終了しておく。
"""

import argparse
import sys
import time

import config

ERROR_TEXT = {0: "なし", 1: "モーター過熱", 2: "過電流", 3: "過電圧", 4: "電圧不足", 5: "エンコーダー異常",
              6: "MOSFET 過熱", 7: "モーターがロック"}
NAMES = {config.YAW_ID: ("yaw", config.YAW_ORIGIN_DEG), config.PITCH_ID: ("pitch", config.PITCH_ORIGIN_DEG)}


def decode(data: bytes):
    pos = int.from_bytes(data[0:2], "big", signed=True) * 0.1          # deg
    spd = int.from_bytes(data[2:4], "big", signed=True) * 10.0         # ERPM
    cur = int.from_bytes(data[4:6], "big", signed=True) * 0.01         # A
    temp = int.from_bytes(data[6:7], "big", signed=True)               # ℃
    err = data[7]
    return pos, spd, cur, temp, err


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="モーターのフィードバックを読むだけ(何も送らない)")
    p.add_argument("--can-interface", default=config.CAN_INTERFACE, choices=config.CAN_INTERFACES)
    p.add_argument("--can-channel", default=config.CAN_CHANNEL)
    p.add_argument("--seconds", type=float, default=30.0, help="読む時間(既定 30 秒。Ctrl+C でも終了)")
    args = p.parse_args(argv)

    import can
    channel = config.can_channel_for(args.can_interface, args.can_channel)
    bus = can.Bus(interface=args.can_interface, channel=channel, bitrate=config.CAN_BITRATE)
    print(f"CAN を開きました({args.can_interface} {channel})。何も送らずに {args.seconds:.0f} 秒読みます。", flush=True)
    latest, counts, others = {}, {}, 0
    end = time.monotonic() + args.seconds
    next_print = time.monotonic() + 0.5
    try:
        while time.monotonic() < end:
            msg = bus.recv(timeout=0.1)
            if msg is not None:
                function_id, motor_id = (msg.arbitration_id >> 8) & 0xFF, msg.arbitration_id & 0xFF
                if function_id == config.CAN_FEEDBACK_FUNCTION_ID and len(msg.data) == 8 and motor_id in NAMES:
                    latest[motor_id] = decode(bytes(msg.data))
                    counts[motor_id] = counts.get(motor_id, 0) + 1
                else:
                    others += 1
                    if others <= 5:
                        print(f"  (ほかのフレーム: ID=0x{msg.arbitration_id:X} data={bytes(msg.data).hex()})")
            if time.monotonic() >= next_print:
                next_print += 0.5
                parts = []
                for motor_id, (name, origin) in NAMES.items():
                    if motor_id not in latest:
                        parts.append(f"{name}({motor_id}): 届いていない")
                        continue
                    pos, spd, cur, temp, err = latest[motor_id]
                    parts.append(f"{name}({motor_id}): 生 {pos:+8.1f}° 原点から {pos - origin:+7.1f}° "
                                 f"速度 {spd:+7.0f}ERPM 電流 {cur:+5.2f}A {temp}℃ エラー {ERROR_TEXT.get(err, err)}")
                print(f"{time.strftime('%H:%M:%S')}  " + "  |  ".join(parts), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        bus.shutdown()
    print("受信したフィードバックの数: " + ", ".join(f"{NAMES[m][0]} {n}" for m, n in counts.items())
          + f"(ほかのフレーム {others})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
