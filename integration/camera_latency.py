# -*- coding: utf-8 -*-
"""カメラの遅れ(config.CAMERA_LATENCY_SEC)を測る。自動版で録ったセッションを、後から調べる。

手順:
    1. auto_main.py を起動し(録画と練習の記録はオンのまま)、カメラに映る所で、ラケット(StickS3)を
       動かして台などに当てて急に止める。間を 2 秒以上あけて 5〜10 回。終わったら Q で終了。
    2. python camera_latency.py --session <セッション>
       IMU の衝撃(加速度が急に大きくなった時刻)を自動で見つけ、衝撃ごとに、その時刻に近い録画のフレームを出す。
       ラケットが**止まった**フレームを選ぶ:
           a / d  : 1 フレーム戻る / 進む      A / D : 10 フレーム
           Enter  : このフレームに決める        s : この衝撃を飛ばす      q : やめる
    3. 「差」の中央値が、カメラの遅れの目安。ばらつき(標準偏差・最小・最大)も見て、そろっていれば
       config.py の CAMERA_LATENCY_SEC に入れる。

差 = 選んだフレームの時刻(取得した直後の monotonic)− IMU の衝撃の時刻(補正した時刻)。
カメラが実際より遅れて時刻を付けている分だけ、正の値になる。

使うファイル:shots/session_<セッション>.mp4、shots/session_<セッション>_frames.csv、
practice_logs/<セッション>/imu.csv。結果は practice_logs/<セッション>/camera_latency.csv。
映像は画面に出すだけ(どこにも送らない。結果の CSV にも数字しか書かない)。
"""

import argparse
import bisect
import csv
import statistics
import sys
from pathlib import Path
from typing import List, Optional

import config
from practice_log import read_imu_csv


def find_impacts(times: List[float], accel: List[float], threshold_g: float = config.IMPACT_ACCEL_G,
                 min_gap_sec: float = config.IMPACT_MIN_GAP_SEC) -> List[float]:
    """加速度の大きさが threshold_g を超え始めた時刻(衝撃)。跳ね返りは min_gap_sec の間 1 回に数える。"""
    impacts = []
    below = True
    for t, a in zip(times, accel):
        if a >= threshold_g:
            if below and (not impacts or t - impacts[-1] >= min_gap_sec):
                impacts.append(t)
            below = False
        else:
            below = True
    return impacts


def read_frame_times(path: Path) -> List[float]:
    """session_<セッション>_frames.csv → フレームごとの monotonic(フレーム番号の順)。"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["frame"]))
    return [float(r["monotonic"]) for r in rows]


def nearest_frame(frame_times: List[float], t: float) -> Optional[int]:
    if not frame_times:
        return None
    i = bisect.bisect_left(frame_times, t)
    if i == 0:
        return 0
    if i >= len(frame_times):
        return len(frame_times) - 1
    return i if frame_times[i] - t < t - frame_times[i - 1] else i - 1


def summarize(diffs_sec: List[float]) -> str:
    if not diffs_sec:
        return "選んだ衝撃がありません(遅れは測れませんでした)"
    ms = [d * 1000 for d in diffs_sec]
    sd = statistics.stdev(ms) if len(ms) >= 2 else 0.0
    return (f"差({len(ms)} 回):中央値 {statistics.median(ms):+.0f} ms、平均 {statistics.mean(ms):+.0f} ms、"
            f"標準偏差 {sd:.0f} ms、最小 {min(ms):+.0f} ms、最大 {max(ms):+.0f} ms\n"
            f"  → config.py の CAMERA_LATENCY_SEC の目安:{statistics.median(ms) / 1000:.3f}"
            + ("(回数が少ないので、もう少し測る)" if len(ms) < 5 else ""))


def pick_frames(video_path: Path, frame_times: List[float], impacts: List[float], guess_sec: float):
    """衝撃ごとに、人がフレームを選ぶ。[(衝撃の番号, 衝撃の時刻, フレーム番号, フレームの時刻)]。"""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"録画を開けません: {video_path}")
    picks = []
    window = "camera_latency"
    try:
        for n, t_imp in enumerate(impacts, 1):
            idx = nearest_frame(frame_times, t_imp + guess_sec)
            print(f"衝撃 {n}/{len(impacts)}:ラケットが止まったフレームを選んでください(a/d、A/D、Enter、s、q)")
            while True:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    print(f"  フレーム {idx} を読めませんでした。飛ばします。")
                    break
                diff_ms = (frame_times[idx] - t_imp) * 1000
                text = f"impact {n}/{len(impacts)}  frame {idx}  frame-imu {diff_ms:+.0f} ms"
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, "a/d:1 A/D:10 Enter:pick s:skip q:quit", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                cv2.imshow(window, frame)
                key = cv2.waitKey(0) & 0xFF
                step = {ord("a"): -1, ord("d"): 1, ord("A"): -10, ord("D"): 10}.get(key)
                if step is not None:
                    idx = min(max(idx + step, 0), len(frame_times) - 1)
                elif key in (13, 10):
                    picks.append((n, t_imp, idx, frame_times[idx]))
                    print(f"  フレーム {idx}:差 {diff_ms:+.0f} ms")
                    break
                elif key == ord("s"):
                    print("  飛ばしました。")
                    break
                elif key == ord("q"):
                    return picks
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return picks


def write_result(path: Path, picks) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["衝撃の番号", "衝撃の時刻", "フレーム番号", "フレームの時刻", "差_ms"])
        for n, t_imp, idx, t_frame in picks:
            w.writerow([n, f"{t_imp:.6f}", idx, f"{t_frame:.3f}", f"{(t_frame - t_imp) * 1000:.1f}"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="カメラの遅れを測る(IMU の衝撃と録画のフレームを比べる)")
    p.add_argument("--session", required=True, help="auto_main.py のセッション(例 20261216_150000_ab12)")
    p.add_argument("--shots-dir", type=Path, default=config.SHOTS_DIR, help="録画のフォルダ")
    p.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR, help="練習の記録のフォルダ")
    p.add_argument("--threshold", type=float, default=config.IMPACT_ACCEL_G, help="衝撃とみなす加速度 [G]")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    video = args.shots_dir / f"session_{args.session}.mp4"
    frames_csv = args.shots_dir / f"session_{args.session}_frames.csv"
    imu_csv = args.practice_dir / args.session / "imu.csv"
    for path in (video, frames_csv, imu_csv):
        if not path.exists():
            print(f"見つかりません: {path}")
            return 1
    times, accel = read_imu_csv(imu_csv)
    impacts = find_impacts(times, accel, args.threshold)
    frame_times = read_frame_times(frames_csv)
    print(f"IMU {len(times)} 個、録画 {len(frame_times)} フレーム、衝撃 {len(impacts)} 回"
          f"({args.threshold:.1f}G 以上)")
    if frame_times:
        impacts = [t for t in impacts if frame_times[0] <= t <= frame_times[-1]]
    if not impacts:
        print("録画の間に衝撃が見つかりませんでした(--threshold を下げる、もっと強く当てる)。")
        return 1
    picks = pick_frames(video, frame_times, impacts, config.CAMERA_LATENCY_SEC)
    out = args.practice_dir / args.session / "camera_latency.csv"
    write_result(out, picks)
    print(summarize([t_frame - t_imp for _, t_imp, _, t_frame in picks]))
    print(f"記録: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
