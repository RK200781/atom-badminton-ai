# -*- coding: utf-8 -*-
"""
統合版の設定値。

値はノートブック Untitled-2.ipynb と stattle.ino に合わせてある
(コメントの「セルN:行」はノートブック、「ino:行」は stattle.ino の位置)。
"""

# ============================================================
# 接続(COM 番号は PC や USB の挿し口で変わるので、main.py の引数でも上書きできる)
# ============================================================

# CubeMars モーター: USB-CAN(slcan)。セル2:58〜62
# アダプタの種類(--can-interface):
#   "slcan" = CANable 系(COM ポートとして見える。channel は "COM4@115200")
#   "pcan"  = PEAK PCAN-USB とその互換品(XCAN-USB など。PEAK の Device Driver Setup が要る。channel は "PCAN_USBBUS1")
CAN_INTERFACE = "slcan"
CAN_CHANNEL = "COM6@115200"   # slcan アダプタの COM ポート@シリアル速度
PCAN_DEFAULT_CHANNEL = "PCAN_USBBUS1"   # pcan で --can-channel が COM のままなら、これを使う
CAN_INTERFACES = ("slcan", "pcan")


def can_channel_for(interface: str, channel: str) -> str:
    """pcan なのに channel が COM ポートの形(既定のまま)なら、PCAN の 1 台目にする。"""
    if interface == "pcan" and str(channel).upper().startswith("COM"):
        return PCAN_DEFAULT_CHANNEL
    return channel
CAN_BITRATE = 1_000_000       # CAN バスのビットレート 1Mbps

# Arduino(ローラーと装填): セル4:24〜32、ino:90
SERIAL_PORT = "COM5"
SERIAL_BAUD = 115200
SERIAL_TIMEOUT_SEC = 0.1      # readline の待ち時間

# ============================================================
# モーター(CubeMars AK45-10 V3.0)
# ============================================================

# モーターID。ノートブックでは 104 を ROLL と呼んでいたが、統合版では pitch(縦)と呼ぶ。セル2:10〜11
YAW_ID = 105     # 横。プラスが右(実機で確認済み)
PITCH_ID = 104   # 縦。マイナスが上、0° で水平(実機で確認済み)

# 機械的な原点 [deg](モーターの絶対角度)。セル2:14〜15
# yaw は 2026-12-02 に実機で確認(正面で 185.9°、ノートブックのコンプライアンス版と同じ 180°)。
# pitch は同じ日に水平で 162.4°(165° のまま)。
YAW_ORIGIN_DEG = 180.0
PITCH_ORIGIN_DEG = 165.0

# 可動範囲 [deg](原点からの角度)。セル2:18〜22
YAW_MIN_DEG = -60.0
YAW_MAX_DEG = 60.0
PITCH_MIN_DEG = -50.0
PITCH_MAX_DEG = 30.0

# 起動時は、モーターから角度が届くまで何も送らず、届いたらその場の角度を目標にして保持を始める
# (起動しただけでは動かない。ノートブックのコンプライアンス版と同じ)。
# この秒数のうちに yaw・pitch 両方の角度が届かなければ、通信エラーとして止まる(R キーで再開)。
STARTUP_FEEDBACK_TIMEOUT_SEC = 3.0

# CubeMars の CAN コマンド
CAN_PACKET_SET_CURRENT = 1       # Current Loop の指令(電流 A × 1000、int32)。ノートブックのコンプライアンス版と同じ
CAN_FEEDBACK_FUNCTION_ID = 0x29  # 状態フィードバック

# ---- 電流による制御(motors.py)。方式はノートブックのコンプライアンス版(commit 04b201e)と同じ ----
# 以前は位置の指令(Position-Speed Loop)を送っていたが、2026-12-04 に実機で、起動時に pitch が
# 端まで回って押し続けた(モーターが返す角度と、位置の指令の基準が食い違った)ので、電流による制御に変えた。
#
# 電流 = ばね × (目標角 − 現在角) − ダンパ × 角速度 を、上限で抑えて送る。
#
# pitch はノートブックの値(ばね 0.40、ダンパ 0.003、上限 1.3A)だと、2026-12-04 の実機で +22〜+28° 付近で
# 約 5 回/秒・±8° で震えた(電流が ±1.3A を行き来した)。ばねを弱め、ダンパを強め、上限を下げた。
# ばねを弱めると重さで少し下がった位置で止まるので、その分は積分(KI)で少しずつ補う。
# **実機で合わせる値**。震えるなら KP を下げる/KD を上げる、重さで下がるなら KI を上げる。
YAW_KP = 0.20                 # ばね [A/deg]。大きくすると硬くなる(ノートブックと同じ)
PITCH_KP = 0.15               # ノートブックは 0.40
YAW_KD = 0.003                # ダンパ [A/(deg/s)]。大きくすると揺れが早く収まる(ノートブックと同じ)
PITCH_KD = 0.006              # ノートブックは 0.003
YAW_KI = 0.0                  # 積分 [A/(deg·s)]。重さなどで目標からずれたままのとき、少しずつ電流を足す
PITCH_KI = 0.30
YAW_KI_MAX_A = 0.0            # 積分で足す電流の上限 [A]
PITCH_KI_MAX_A = 0.6
KI_ZONE_DEG = 3.0             # 目標との差がこれより小さいときだけ積分する(大きく動いている間は足さない)
YAW_MAX_CURRENT_A = 1.00      # 電流の上限 [A]
PITCH_MAX_CURRENT_A = 1.00    # ノートブックは 1.3
# 電流の向き。目標と逆に動く(離れていく)なら +1.0 → -1.0 に変える(安全装置が止める)
YAW_CURRENT_SIGN = 1.0
PITCH_CURRENT_SIGN = 1.0

CONTROL_INTERVAL_SEC = 0.005      # 制御の周期(200Hz。ノートブックと同じ)
TARGET_SLEW_RATE_DEG_S = 15.0     # 目標角へ近づける速さ [deg/s](キーや自動狙いで目標が変わったとき)
VELOCITY_FILTER_ALPHA = 0.25      # 角速度のなめらかさ(小さいほどなめらか)
# 角速度は、届いた角度の、この時間の幅での変化から計算する(角度はまとめて届くことがあるので、
# 1周期ごとの差だと速さが 0 と大きな値を行き来して、ダンパの電流が暴れて震える。2026-12-04 実機で pitch が震えた)
VELOCITY_WINDOW_SEC = 0.04

# 安全装置:現在角が目標から この角度以上 離れたまま この時間たったら、電流を 0 にして止める(R キーで再開)
TRACKING_ERROR_LIMIT_DEG = 15.0
TRACKING_ERROR_SEC = 1.0
# 安全装置(逆走):目標から この角度以上 離れていて、目標へ向けて電流を出しているのに、目標から遠ざかる向きに
# この速さ以上で動いている状態が この時間続いたら、すぐ止める(電流の向きが逆のとき、端まで回る前に止めるため)
REVERSE_MIN_ERROR_DEG = 5.0
REVERSE_MIN_SPEED_DEG_S = 10.0
REVERSE_SEC = 0.2

# 制御中に角度が届かなくなったら電流を 0 にし、この時間届かなければ通信エラーとして止める
FEEDBACK_LOST_SEC = 1.0

# W/A/S/D を1回押したときに動かす角度 [deg]。セル4:9
KEY_STEP_DEG = 2.0

# 現在角(フィードバック)がこの時間届かなければ「不明」として扱う
ANGLE_STALE_SEC = 0.5

# ============================================================
# Arduino(stattle.ino)
# ============================================================

# ポートを開くと Arduino がリセットされる(Uno / Nano の場合)ので、その間待つ
ARDUINO_RESET_WAIT_SEC = 2.0

# シャトル検知の値(Arduino が約10msごとに送る 1/0)が、この時間以内に届いたものなら有効とみなす
SHUTTLE_FRESH_SEC = 0.2

# 強さを変えてから、ローラーが回り始める(回転が落ち着く)までの待ち時間(仮の値。実機で調整)
ROLLER_SPINUP_SEC = 1.5

# ローラーを強くするときは、出力 [%] を少しずつ上げる(feeder.py)。
# 2026-12-11、強さ 3(出力 0→100% や 20→100% を一度に)にした 0.35 秒後に、ローラーの回り始めの反動で
# 発射機の頭が上向きに約 20° 持ち上がり(毎秒 80°)、pitch の安全装置が止めた(3 回とも同じ)。強さ 1・2 では起きていない。
# Arduino は "0,4"〜"0,100" で出力を % で直接受け付ける(stattle.ino の shot_motor_switch)ので、途中の値を送る。
# 弱くするときと止めるときは、すぐその値にする。
ROLLER_POWER_PERCENT = {0: 0, 1: 20, 2: 50, 3: 100}   # 強さ → Arduino の出力 [%](ino の set_shot_motor_power)
ROLLER_RAMP_START_PERCENT = 20     # 止まっているところから回すときの最初の出力(強さ 1 と同じ)
ROLLER_RAMP_STEP_PERCENT = 10      # 1 回に上げる出力
ROLLER_RAMP_STEP_SEC = 0.25        # 上げる間隔(0→100% で約 2 秒)

# 前の発射から、次の発射までに空ける時間(仮の値。実機で調整)
FIRE_INTERVAL_SEC = 2.0

# 発射の指令を送ってから、シャトル検知が 1→0 に変わるのを待つ時間(仮の値)
FIRE_CONFIRM_SEC = 1.0

# Arduino は、シャトルを検知しない状態が 10 秒続くとローラーを一時的に止め、
# シャトルを入れた瞬間に元の強さで回し直す(ino:51、ino:119〜121)。
# Python 側でもこれを真似て、10 秒以上検知がなかった後にシャトルが入ったら、
# そこからもう一度 ROLLER_SPINUP_SEC 待つ。
ARDUINO_NO_SHUTTLE_TIMEOUT_SEC = 10.0

# 強さの段階と、Arduino での出力(ino:231〜240)。表示用。
SPEED_LABELS = {0: "停止", 1: "弱(20%)", 2: "中(50%)", 3: "強(100%)"}

# ============================================================
# カメラ(シャトル検出:realtime_detect.py、人の検出:realtime_pose_detect.py と同じ値)
# ============================================================

from pathlib import Path as _Path

# リポジトリのルート。学習済みモデルやキャリブレーションのように、今後も更新されるデータは
# コピーせず、元の場所を参照する(コードは integration/ の外から import しない)。
REPO_DIR = _Path(__file__).resolve().parent.parent

CALIBRATION_YAML = REPO_DIR / "camera_calibration.yaml"                     # calibrate_camera.py が作る
YOLO_MODEL_PATH = REPO_DIR / "runs" / "shuttlecock_v4" / "weights" / "best.pt"  # train_yolo.py が作る
POSE_MODEL_PATH = REPO_DIR / "weights" / "pose_landmarker_lite.task"       # 無ければ自動ダウンロード
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# CSV の保存先。単品スクリプトと同じ場所・同じ形式にして、既存の分析ツールでそのまま読めるようにする
# (どちらも Git の管理外)。
SHUTTLE_CSV_DIR = REPO_DIR / "trajectories"         # shuttle_trajectory_<日時>.csv
PERSON_CSV_DIR = REPO_DIR / "person_positions"      # person_position_<日時>.csv

# カメラの選択と設定
CAMERA_NAME_KEYWORD = "Elgato Facecam 4K"  # この名前を含むカメラを自動で選ぶ(Windows + pygrabber のとき)
MAX_CAMERA_PROBE_INDEX = 5                 # 名前で選べないとき、0〜4 番を試す
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 60

# シャトルの検出(YOLO)
SHUTTLE_DIAMETER_CM = 6.35       # 見かけの大きさから距離 Z を出すための実際の直径
YOLO_CONFIDENCE = 0.25

# 人の検出(MediaPipe Pose)
POSE_INFERENCE_INTERVAL = 2      # 何フレームに1回推論するか
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5
ANKLE_VISIBILITY_THRESHOLD = 0.5
ANKLE_PRESENCE_THRESHOLD = 0.5
SHOULDER_VISIBILITY_THRESHOLD = 0.5
SHOULDER_PRESENCE_THRESHOLD = 0.5

# 足首が見えないときは、肩の中点がこの高さ(床から)にあると仮定して立ち位置を出す(仮の値。身長で変わる)
SHOULDER_HEIGHT_CM = 140.0

# カメラの設置
#   高さ:床から約 20cm(2026-11-13 にユーザーが測った値)。
#   向き:約 19° 上向き。2026-11-13 の録画(detection_test/recordings/rec_20261113_191721_2m.mp4)で、
#   垂直な柱が上に行くほど寄って見える度合い(消失点)から求めた値(7 フレームで 19.1〜22.1°、中央値 19.2°)。
#   最初に聞いた「35°」は、レンズの向き(光軸)ではない角度を測っていたらしい。
#   この向きだと画面の一番下は水平より約 6° 下を見ているので、カメラから約 1.1m 以上離れた人の足首が映り、
#   足首から立ち位置を出せる。それより近い、または足首を見失ったときは肩の高さから出す。
CAMERA_MOUNT_HEIGHT_CM = 20.0
CAMERA_TILT_DEG = -19.0          # 水平から下向きを正とする角度。上向き 19° なので −19

# 発射口の位置(カメラから見て。2026-11-13 にユーザーが測った値)。左右のずれは無く、発射機の正面(yaw 0°)と
# カメラの正面は同じ向き。自動版(auto_main.py)で使う。手動版では使わない。
LAUNCHER_MUZZLE_BEHIND_CAMERA_CM = 25.0   # カメラより後ろ(水平方向)
LAUNCHER_MUZZLE_ABOVE_CAMERA_CM = 115.0   # カメラより上(床からは約 135cm)

# ============================================================
# 画面
# ============================================================

WINDOW_NAME = "Launcher Control"
CAMERA_WINDOW_NAME = "Camera"

# ウィンドウの位置と大きさ [px]。2つが重なって片方が隠れないよう、横に並べて開く。
# 操作画面は幅 960px なので、カメラ映像はその右隣に置く。画面に収まらなければ値を変える。
WINDOW_POSITION = (0, 0)
CAMERA_WINDOW_POSITION = (970, 0)
CAMERA_WINDOW_SIZE = (854, 480)   # 開いたときの大きさ(16:9)。マウスで変えられる
# どの画面もマウスで大きさを変えられ、別のディスプレイへ動かせる(window_layout.py)。上の位置・大きさは最初に開くときの値で、
# 終了するときの位置・大きさを WINDOW_LAYOUT_FILE に覚えて、次はそこに開く(--reset-windows で最初の値に戻す)
WINDOW_LAYOUT_FILE = _Path(__file__).resolve().parent / "logs" / "window_layout.json"   # PC ごと。Git の管理外
# Gemini Live の状態ウィンドウ(auto_main.py。gemini_window.py)。カメラ映像の下に置く。名前は英字だけ(Windows で化けない)
GEMINI_WINDOW_NAME = "Gemini Live"
GEMINI_WINDOW_POSITION = (970, 520)
GEMINI_WINDOW_SIZE = (560, 460)    # 上が状態(色の帯)、下が会話のログ
UI_REFRESH_MS = 30            # cv2.waitKey の待ち時間

# ============================================================
# 自動版(auto_main.py)。手動版(main.py)では使わない
# ============================================================

# ---- シャトルの飛び方(ballistics.py) ----
GRAVITY_MS2 = 9.81
# シャトルの終端速度 [m/s]。空気抵抗は速さの2乗に比例するとして計算する(一般的な値 6.5〜7)
SHUTTLE_TERMINAL_VELOCITY_MS = 6.8
# 狙う高さ [cm]。この高さを下りながら通過する位置が、人の立ち位置になるように狙う(0 なら床に落ちる位置)。
# 自動判定(受け手が取った位置)も、この高さを通過した位置として学習する(CATCH_HEIGHT_CM)。
# 胸の高さで渡したいなら 100 などにする(高くすると、同じ強さで届く距離は短くなる)。
AIM_TARGET_HEIGHT_CM = 0.0
# 落ちる位置を、人の立ち位置からこの距離だけ奥(+)/手前(−)にずらして狙う [cm]
AIM_LANDING_OFFSET_CM = 0.0

# 強さ(1/2/3)ごとの、発射の速さ [m/s] の初期値。
# **仮の値**(実測なし。10/31 の動画で、強いほど・上向きほど遠くへ落ちていた順番だけ合わせてある)。
# 発射の後にターミナルで「1m足りない」などと入力すると、その記録から強さごとに合わせ直す(learning)。
INITIAL_LAUNCH_SPEED_MS = {1: 7.0, 2: 9.0, 3: 11.5}
LAUNCH_SPEED_FIT_RANGE_MS = (2.0, 40.0)   # 合わせ直すときに探す範囲

# 自動で狙うときに使う上下の角度の範囲 [deg](水平から上向きが +。pitch はマイナスが上なので pitch = −この値)
# 上限は pitch の可動範囲(上向き 50°)まで。高い弾道で使う
AIM_ELEVATION_MIN_DEG = -5.0
AIM_ELEVATION_MAX_DEG = 50.0

# 弾道(H キーで切り替え)。同じ距離に届く角度は2つあり、どちらを使うか:
#   "low"  ドライブ:角度と強さは DRIVE_PITCH_DEG / DRIVE_SPEED に固定し、左右だけ人に向ける
#   "high" 高い弾道(高く上がってゆっくり落ちる。ロブ・クリアのような球。取りやすい)
# シャトルは空気抵抗ですぐ遅くなるので、高い弾道で届く距離は「その強さの最大の飛距離」の近くだけ。
# 近い人には弱い強さを使う(近すぎるときは画面に出る)。
AIM_ARC_DEFAULT = "low"

# ---- ドライブ(低い弾道 "low")は、角度と強さを固定して、左右(yaw)だけ人に向ける ----
# 2026-12-09 17:56 のセッション:強さ 2・pitch −0.8°(手で固定)の 22 発を、4.4〜6.5m に立った受け手が
# 全部その場で取れた。ユーザーの判断で「少し高かった」ので 2° 下げた値にした(5m 先で約 17cm 低い)。
# 低くしたい・高くしたいときは DRIVE_PITCH_DEG を変える(プラスが下向き。1° で 5m 先 約 9cm)。
DRIVE_PITCH_DEG = 1.2
DRIVE_SPEED = 2

# ---- 初心者モード(auto_main.py の起動時の標準。G キーで 初心者モード ⇔ 通常モード) ----
# 弾道はドライブだけ。ローラーの出力と上下の角度は、強さ 1〜3 ではなく下の専用の値を使う。
# 自動で狙い直しても、停止→「スタート」で再開しても、この出力のまま(強さ 2 には戻さない)。
# 出力を上げるときは、通常モードと同じく少しずつ上げる(ROLLER_RAMP_*。止まっていれば 20% → 30%)。
# この出力の発射の速さは未測定なので、強さ 1〜3 の学習には混ぜず、飛距離の予想も出さない。
BEGINNER_ROLLER_PERCENT = 30     # 出力 [%](仮の値。実機で、詰まらず飛ぶか・どこまで届くかを見て調整する)
BEGINNER_PITCH_DEG = 1.2         # 上下の角度(仮の値。今のドライブと同じ。プラスが下向き。実機で調整する)
# 初心者モードの自動発射の間隔 [秒]。5 秒だと、人の動きや向き直しを待った球だけ 6〜8 秒に延びて間隔がばらついた
# (2026-12-21)。長めにして、たいていの待ちをこの中に収め、間隔をそろえる。条件がそろわなければ、安全のためそろうまで撃たない
BEGINNER_FIRE_INTERVAL_SEC = 7.0
BEGINNER_FEEDER_SPEED = 1        # 初心者モードのとき Arduino 側で覚えておく強さの番号(「回している」の印。出力は上の %)
USER_KEY = "u"                   # 利用者の切り替え(前の人の集計・フォーム・会話を消す。user_reset.py)
USER_RESET_CONFIRM_SEC = 4.0     # この秒数以内にもう一度押したら切り替える(押し間違い対策)
MODE_KEY = "g"                   # 初心者モード ⇔ 通常モード の切り替え

# ---- 速度学習版(auto_main.py --speed-learn、speed_learn.py) ----
# ドライブの角度のまま、強さごとに SPEED_LEARN_SHOTS 発ずつ撃って、強さと発射の速さの対応表を集め直す。
# 学習に使った件数が少ない強さから順に集める。
SPEED_LEARN_SHOTS = 10
SPEED_LEARN_SPEEDS = (1, 2, 3)

# ---- 自動で狙う(auto_controller.py) ----
PERSON_SMOOTHING_SEC = 0.6      # 人の立ち位置は、この時間の中央値を使う(揺れでモーターがガタつかないように)
PERSON_LOST_SEC = 1.0           # この時間、人を見失ったら、その場で止まる(新しい目標を出さない)
AIM_DEADBAND_DEG = 0.5          # 目標角の変化がこれより小さければ送り直さない
AIM_SETTLED_DEG = 1.0           # 現在角と目標角の差がこれ以下なら「狙いが合った」とする
# 狙いの固定:ならした立ち位置が、狙っている位置からこの幅を超えて動いたときだけ狙い直す。
# 奥行き Z はカメラが低いので揺れが大きく(4.5m 先で 1px ≒ 13cm)、遠いほど揺れるので距離に比例して広げる。
# 2026-12-09 の記録(止まっている人)で、狙い直しは 55 秒で 6 回、自動発射できる状態は 9 回になる値。
AIM_HOLD_X_CM = 30.0            # 左右
AIM_HOLD_Z_CM = 50.0            # 奥行き(最小)
AIM_HOLD_Z_FRACTION = 0.15      # 奥行き:距離の 15%(4.5m なら 68cm)

# ---- 自動で発射する(F キーでオン。起動時はオフ) ----
AUTO_FIRE_STABLE_SEC = 1.5      # 狙う立ち位置がこの時間変わらなければ(人が止まっているとみなして)撃つ
AUTO_FIRE_INTERVAL_SEC = 5.0    # 自動発射の間隔(前の発射からこの時間は撃たない)

# ---- 結果の自動判定(catch_label.py)。受け手が取りに行った位置から求める ----
# 学習中は、受け手が「飛んできたシャトルを必ず取りに行く(手で取る・打ち返す)」ことが前提。
# 撃ってから AUTO_LABEL_WINDOW_SEC の間の立ち位置を見て、撃った時の立ち位置から一番離れた位置を
# 「取った位置」とする。ほとんど動かなかったら「その場で取れた(ちょうど)」とみなす(見送ったときは Z/X/C キーで直す)。
AUTO_LABEL_ENABLED = True
AUTO_LABEL_START_SEC = 0.3      # 撃ってからこの時間より後の立ち位置を見る
AUTO_LABEL_WINDOW_SEC = 5.0     # 撃ってからこの時間で判定する(次の発射が先なら、そこで判定する)
AUTO_LABEL_MIN_SAMPLES = 5      # 立ち位置がこれより少ししか取れなければ判定しない
AUTO_LABEL_SMOOTH_SAMPLES = 5   # 立ち位置の揺れをならす(この個数の中央値)
AUTO_LABEL_MAX_MOVE_CM = 400.0  # これより大きく動いたら、人の検出の間違いとみなして使わない
# 自動判定の結果は「取った位置 = この高さを下りながら通過した位置」として学習する。
# 狙う高さと同じにしておく(違うと、その場で取れた発射でも「ずれた」と学習してしまう)。
# 床(0)のままでも、取った位置と狙いが同じ基準なので狙いは合っていく(学習した速さが、本当の速さと少しずれるだけ)
CATCH_HEIGHT_CM = AIM_TARGET_HEIGHT_CM
# 文章で入力した結果(「1m足りない」「飛距離4.5m」)は、床に落ちた位置として学習する
MANUAL_LABEL_HEIGHT_CM = 0.0

# ---- 結果のキー入力(Z/X/C)。Z:足りない X:ちょうど C:超えた ----
# 「ちょうど」とみなす幅 [cm]。足りない = 人の立ち位置より この幅以上手前、超えた = この幅以上奥 として学習する。
QUICK_LABEL_OK_CM = 30.0
# キー入力は数字が無いので、合う速さに幅がある。その幅の中では、初期値に一番近い速さを選ぶ(その重み)。
# 数字のある結果(文章の入力・自動判定)があれば、そちらがほぼ決める。
LEARN_PRIOR_WEIGHT = 1.0

# ---- 記録(shots.py、session_video.py) ----
# 発射の記録は、セッション(起動)ごとに shots_<日時>_<4桁>.csv を作る。学習はこのフォルダのすべての
# shots_*.csv から行う。**記録は Git で共有する**(別の PC でも同じ学習の状態を再現するため)。
# 録画(session_*.mp4、*_frames.csv)は人が映り容量も大きいので Git の管理外。
SHOTS_DIR = _Path(__file__).resolve().parent / "shots"
SESSION_VIDEO_FPS = 30.0                  # 録画ファイルに書く fps(実際の間隔は *_frames.csv に記録する)


# ============================================================
# 音声で操作(auto_main.py --voice。音声の部品は voice/、設定は voice/settings.py)
# ============================================================

# 「スタート」は、話し終わってから判定までの遅れがこれより大きければ受け付けない(古い指示で動き出さないように)。
# 「ストップ」は遅れに関係なく受け付ける
VOICE_START_MAX_LATENCY_SEC = 3.0

# ---- 学習(aiming.py) ----
# 強さごとの発射の速さと yaw のずれは、結果のある発射の新しい方からこの件数で学習する。
# 多いほど1発ごとの判定の揺れ(自動判定は奥行きの揺れで ±50cm ほどずれる)に強くなるが、
# 発射機の状態(ローラーの摩耗・調整)が変わったときに追いつくのは遅くなる。2026-12-09 に 30 → 100
LEARN_RECENT_SHOTS = 100

# ---- 強さを自動で決める(aiming.AimModel.choose_speed)。自動狙いがオンのとき、狙う立ち位置が変わるたびに選ぶ ----
# 狙った落下点と、その強さ・pitch での予想飛距離の差がこれ以下なら「届く」とみなす
AUTO_SPEED_TOLERANCE_CM = 50.0
# 届く限界(学習した速さでの最大飛距離)のこの割合までを「余裕を持って届く」とする。限界の近くは、速さの見積もりの
# ずれで届かなくなり、立ち位置の揺れで pitch も大きく動く(2026-12-09:強さ2・4.5m で 50cm の揺れが約 20°)
AUTO_SPEED_MAX_REACH = 0.85
# 学習に使った発射がこの件数以上ある強さを「学習済み」として優先する(速さの見積もりが確か)
AUTO_SPEED_MIN_SHOTS = 3


# ============================================================
# IMU とカメラの時刻合わせ・練習の記録(段階1。imu_sync.py、practice_log.py、camera_latency.py)
# ============================================================

# 練習の記録(IMU と出来事)。**Git の管理外**(.gitignore)。発射の記録 shots_*.csv とは別のファイルに書く
PRACTICE_LOG_DIR = _Path(__file__).resolve().parent / "practice_logs"

# カメラの遅れ:映像の時刻(取得した直後の monotonic)から引く秒数。**仮の値**。
# camera_latency.py で測って入れる(ラケットを台に当てて止めた時刻を、IMU の衝撃と映像で比べる)
CAMERA_LATENCY_SEC = 0.0

# StickS3 の時刻 → PC の時刻:「PC で受け取った時刻 − StickS3 の時刻」の、直近この秒数の最小値を基準にする
# (Wi-Fi の遅れが一番小さかったパケット)。長いほど遅れの揺れに強く、短いほど時計の速さのずれに追いつく。**仮の値**
IMU_SYNC_WINDOW_SEC = 20.0
# 基準がこの秒数より大きくずれたら、StickS3 の再起動とみなして基準を作り直す。**仮の値**
IMU_REBOOT_JUMP_SEC = 1.0
# 後の段階が「時刻 t0〜t1 の IMU」を取り出すためにためておく秒数
IMU_BUFFER_SEC = 10.0
# この秒数 IMU が届かなければ「受信なし」と表示する
IMU_ALIVE_SEC = 1.0

# camera_latency.py:加速度の大きさ [G] がこれを超えたら衝撃とみなす(**仮の値**。静止で約 1G)
IMPACT_ACCEL_G = 4.0
# 衝撃の後この秒数は、次の衝撃を数えない(跳ね返りを 1 回に数える)
IMPACT_MIN_GAP_SEC = 1.0


# ============================================================
# IMU によるスイング検出(段階2。swing.py、swing_check.py)
# ============================================================

# StickS3 の IMU の測れる上限(**仮の値**。今のファームウェアの設定が分からないため、よくある設定にしてある)。
# この割合以上の値が出たら「頭打ち」とみなす
IMU_ACCEL_LIMIT_G = 16.0
IMU_GYRO_LIMIT_DPS = 2000.0
IMU_CLIP_RATIO = 0.98

# スイングの検出(角速度の大きさ [deg/s] で見る)。**すべて仮の値**(素振り 20 回と振らない動作 2 分で決める)
SWING_START_DPS = 400.0         # これ以上になったらスイングの始まり
SWING_END_DPS = 200.0           # これ未満が SWING_END_HOLD_SEC 続いたら終わり(始まりより低くして途中で切れないように)
SWING_END_HOLD_SEC = 0.03
SWING_MIN_PEAK_DPS = 600.0      # ピークがこれ未満なら数えない(構え・持ち替え)
# 初心者モードでは、ゆっくり当てにいく小さいスイングも数える。2026-12-22 の初心者:回転 404deg/s・加速度 6.9G の
# スイングが「振らなかった」になっていた。持ち替え・向きを変えるだけの動きは、回転 400deg/s 台でも加速度 1.6〜2.3G なので、
# 加速度でも区別する(回転が BEGINNER_SWING_MIN_PEAK_DPS 以上、かつ加速度が BEGINNER_SWING_MIN_ACCEL_G 以上)
BEGINNER_SWING_START_DPS = 300.0
BEGINNER_SWING_MIN_PEAK_DPS = 350.0
BEGINNER_SWING_MIN_ACCEL_G = 4.0
SWING_MAX_SEC = 1.0             # これより長ければ、そこで区切る
SWING_REFRACTORY_SEC = 0.3      # 終わった後この秒数は次を数えない(跳ね返り・振り戻し)
SWING_MAX_GAP_SEC = 0.1         # スイングの途中で IMU がこの秒数届かなければ、そこで終わりにする
SWING_FEED_LAG_SEC = 0.05       # 届いてからこの秒数待って、時刻の順にそろえてから検出に入れる

# 発射とスイングの結び付け:発射からこの範囲(秒)にピークがあるスイングを、その発射に対するものとする(仮の値)
# 2026-12-19:2.0 だと、ほとんどのスイングが範囲の外になり「振らなかった」になっていた。発射の指令から実際に飛び出すまで
# 約 0.9 秒(装填)、初心者モード(出力 30%)で約 2.5m 先の人に届くまで約 1.2 秒かかり、ピークは指令から 1.9〜2.6 秒に
# 集まっていた(2 回の練習、38 球)。自動発射の間隔(AUTO_FIRE_INTERVAL_SEC、5 秒)より短く保つ
SWING_MATCH_MIN_SEC = 0.2
SWING_MATCH_MAX_SEC = 3.5
# 範囲が終わってからこの秒数待って決める(スイングの終わりを見つけるのを待つ)
SWING_MATCH_SETTLE_SEC = 0.5
# swing_check.py:人の正解と検出をこの秒数以内なら同じスイングとみなす(仮の値)
SWING_TRUTH_TOLERANCE_SEC = 0.15


# ============================================================
# 打ち返せたかの自動判定(段階3。rally_result.py、rally_check.py)
# ============================================================

# 判定に使うシャトルの点:スイングのピークの前 RALLY_PRE_SEC 〜 後 RALLY_POST_SEC。ピークの前後 RALLY_GAP_SEC は使わない
# (当たった瞬間はラケットと重なって枠が乱れる)。**すべて仮の値**
RALLY_PRE_SEC = 0.4
RALLY_POST_SEC = 0.6
RALLY_GAP_SEC = 0.03
RALLY_MIN_POINTS = 4            # 前・後それぞれ、これだけの点がなければ「判定できない」
RALLY_MIN_CONFIDENCE = 0.3      # これ未満のシャトルの検出は使わない
# 動きの向きは画像の中の量だけで見る(距離 Z は実際の約 1/3 に出る問題が残っているので使わない)。
# 枠の大きさの変化の速さ d(ln 幅)/dt [1/秒]:負 = 遠ざかる(小さくなる)、正 = 近づく(大きくなる)
RALLY_SIZE_SLOPE = 0.5
# 人(両肩の中点)との画像の中の距離の変化の速さ [画像の幅の割合/秒]:正 = 人から離れていく
RALLY_PERSON_SLOPE = 0.1
# 外れた点を除く:直線から、ln 幅でこれ以上、または位置で画像の幅のこの割合以上離れた点
RALLY_OUTLIER_LOG_SIZE = 0.35
RALLY_OUTLIER_POS = 0.08
# カメラの処理の遅れを待ってから判定する秒数
RALLY_SETTLE_SEC = 0.2

# 打球音(impact_sound.py)。ラケットのマイクの音で「当たった / 空振り」を決める。**すべて仮の値**
SOUND_BUFFER_SEC = 12.0         # 音をためる秒数(発射から判定までの約 5 秒より長く)
SOUND_CLIP_SEC = 0.5            # スイングのピークの前後この秒数を残す
SOUND_SEARCH_SEC = 0.15         # ピークの前後この秒数の中で、打球音を探す
SOUND_MIN_EACH = 10             # 当たり・空振りの正解がそれぞれこの数になったら、仮の基準をやめて、正解から覚えた見分け方にする
# 仮の基準(正解が集まるまで):当たると、ガットの「ビーン」という響き(1.2〜1.7kHz)が 0.2 秒ほど残る。空振りの風切り音は残らない。
# 2026-12-21 18:39 の 6 球:響きの残った 5 球は余韻 +10〜18dB・鋭さ 17〜24dB、残らなかった 1 球は 0dB・8dB(正解の入力はない)
SOUND_DEFAULT_HIT_DB = 7.0      # 余韻がこれ以上、かつ響きの鋭さが SOUND_DEFAULT_TONE_DB 以上なら当たり
SOUND_DEFAULT_TONE_DB = 13.0
SOUND_DEFAULT_MISS_DB = 4.0     # 余韻がこれ以下なら空振り。間は「判定できない」
SOUND_MIN_PRECISION = 0.9       # 確かめで「当たり」「空振り」と言ったものが、それぞれこの割合以上正しければ使う
SOUND_MIN_DECIDED = 0.6         # 確かめで、この割合以上の球に答えられなければ使わない
SOUND_SURE = 0.8                # 当たりらしさがこれ以上なら当たり、1 − これ以下なら空振り。間は「判定できない」
# カメラのシャトル・人の点をためておく秒数
CAMERA_TRACK_SEC = 10.0


# ============================================================
# Gemini Live からの声かけ(段階4。coach.py)
# ============================================================

# いつ知らせるかはプログラムが決め、どう言うかは Gemini Live に任せる。**すべて仮の値**
COACH_MIN_INTERVAL_SEC = 4.0        # 知らせと知らせの間をこれだけ空ける(言いすぎを防ぐ)
COACH_MAX_AGE_SEC = 2.0             # 出来事からこれ以上たったら送らない(古い結果は捨てる。切断中の分も後から送らない)
COACH_STREAKS = (3, 5, 10)          # 続けて打ち返せた回数がこれになったら、知らせに入れる(10 の後は 10 ごと)
# 1 = 毎球知らせる。2 以上 = この球数ごとにまとめて知らせる(声かけが次の発射と重なるほど遅いとき。実機の秒数で決める)
COACH_BATCH_SHOTS = 1
# シャトル切れ:自動発射の間、発射の後にシャトルの検知なしがこの秒数続いたら「補充して」と知らせる
COACH_REFILL_AFTER_SEC = 4.0
COACH_REFILL_REPEAT_SEC = 60.0      # 補充されないまま、次に知らせるまでの秒数
# 選手が話し終わってからこの秒数は、知らせを送らない(話している途中に割り込まない)
COACH_QUIET_AFTER_SPEECH_SEC = 1.0


# ============================================================
# フォームの評価(段階5。form.py、form_report.py)
# ============================================================

# 関節の角度は MediaPipe の pose_world_landmarks(3 次元、腰の中心が原点、メートル)から出す。
# **カメラ 1 台なので、奥行き方向の角度は誤差が大きい。表示は「目安」。**
FORM_DOMINANT_ARM = "right"     # 利き腕("right" / "left")。--hand で変えられる
FORM_MIN_VISIBILITY = 0.5       # 角度に使う 3 点のうち、どれかの visibility がこれ未満なら、その角度は出さない(仮の値)
FORM_PRE_SEC = 0.3              # スイングのピークの前後この秒数の骨格をまとめる(仮の値)
FORM_POST_SEC = 0.3
FORM_MIN_FRAMES = 3             # 使えた骨格がこれ未満なら「測れない」(仮の値。骨格は 2 フレームに 1 回)
FORM_SETTLE_SEC = 0.3           # ピークの後、カメラの処理の遅れを待ってからまとめる秒数
FORM_COMPARE_MIN = 10           # 打ち返した・空振りの両方がこの回数以上になるまで、比較を出さない(仮の値)
FORM_COMPARE_MIN_DIFF_DEG = 5.0  # 中央値の差がこれ未満なら「差はない」とする(仮の値)
# アドバイスの材料(form.overview)。打てたかどうかの判定は使わない。**すべて仮の値**
FORM_ADVICE_MIN = 5             # 発射に結び付いたスイングがこの回数測れるまで、フォームの話はしない
FORM_BOUT_GAP_SEC = 30.0        # スイング・発射の間がこれより空いたら、別の練習とみなす(「今の」= 最後の練習)
FORM_SPREAD_DEG = {"肘": 20.0, "肩": 40.0, "膝": 12.0}   # 振るたびの違い(真ん中の半分の幅)がこれ以上なら「気づき」にする
FORM_CHANGE_DEG = {"肘": 10.0, "肩": 20.0, "膝": 7.0}    # 前からの変化(中央値の差)がこれ以上なら「気づき」にする


# ============================================================
# 練習メニューと練習後のアドバイス(段階6。menu.py、summary.py)
# ============================================================

# Gemini は提案するだけ。プログラムが検査し、人が選んで(N キー)、人が始める(F キー・M キー・「スタート」)
MENU_MAX_SETS = 5
MENU_SHOTS_MIN = 5
MENU_SHOTS_MAX = 20
MENU_INTERVAL_MAX_SEC = 15.0    # 発射の間隔の上限(下限は AUTO_FIRE_INTERVAL_SEC。今より短くはできない)
MENU_REST_MIN_SEC = 30
MENU_REST_MAX_SEC = 180
MENU_GOAL_MAX_CHARS = 30
MENU_PROPOSE_RETRIES = 1        # 検査に通らなかったとき、言い直させる回数
MENU_REPLY_TIMEOUT_SEC = 20.0   # メニューを頼んでから、この秒数 propose_menu が来なければ決まりで作る(仮の値)
# 決まりで作るときの成功率の区切り(仮の値)
MENU_RULE_HIGH_RATE = 0.7
MENU_RULE_LOW_RATE = 0.4
