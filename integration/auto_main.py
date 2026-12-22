#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
発射機の統合版(自動・学習版):カメラで見つけた人に向けて自動で狙い、撃った結果をターミナルに文章で入力して学習する。

    python auto_main.py                     実機+カメラ
    python auto_main.py --mock              偽物のモーターと Arduino +カメラ
    python auto_main.py --camera-file X.mp4 カメラの代わりに動画ファイルを使う
    python auto_main.py --no-record         録画しない
    python auto_main.py --no-camera         カメラを使わず、手動で撃つ(別のカメラアプリで撮影するとき)。2 キーで初心者モードの
                                            ドライブ(出力 30%・上下の角度)にし、左右は A/D、発射は 1。自動狙い・自動発射は使えない
    python auto_main.py --no-voice          音声を使わない(既定では StickS3 のマイクの声でも操作する。Gemini Live と会話。安全策は Whisper)
    python auto_main.py --reset-windows     画面を、覚えた位置ではなく最初の位置・大きさで開く
    python auto_main.py --speed-learn       速度学習版:ドライブの角度のまま強さ 1〜3 を順に撃って、
                                            強さと発射の速さの対応表を集め直す(speed_learn.py)

起動時は**初心者モード**(弾道はドライブだけ。ローラーの出力 BEGINNER_ROLLER_PERCENT=30%、角度 BEGINNER_PITCH_DEG。
どちらも仮の値)。G キーで 初心者モード ⇔ 通常モード(今までの動き)。--speed-learn のときは通常モードだけ。
初心者モードの間は:2/3/4 キー = 初心者モードの出力で回す(強さは変えない)、H キー = 使えない(ドライブだけ)、
練習メニュー = ドライブだけ(高い弾道のセットもドライブで撃つ)。切り替えただけでは、止まっているローラーは回さず、発射もしない。

手動版(main.py)のキー操作はすべてそのまま使える(初心者モードの 2/3/4 キーは上のとおり)。追加のキー:
    G        初心者モード ⇔ 通常モード
    M        自動狙い オン/オフ(人に向けて yaw・pitch を合わせる)
    F        自動発射 オン/オフ(自動狙いがオンのときだけ。人が止まっていて狙いが合ったら撃つ)
自動狙いがオンの間は、強さ(ローラー)も、狙う立ち位置が変わるたびに学習した速さから自動で選ぶ(aiming.choose_speed)。
5 キー(ローラー停止)とスペースで自動狙い・自動発射とも切れる。
    H        弾道 ドライブ(角度・強さ固定、左右だけ人に向ける)⇔ 高い弾道(ロブ)
    Z/X/C    直前の発射の結果:足りない / ちょうど / 超えた
    (段階5)  スイングごとの関節の角度(目安)を画面と practice_logs/<セッション>/form.csv に出す。--no-form で切る
    P        練習メニューを頼む(Gemini Live。使えなければ決まりで作る。段階6)。ふだんは声で「メニューを作って」
    N        画面に出ているメニューを選ぶ(始めるのは F キー・M キー・「スタート」。球数に達したら自動発射はオフ)。
             ふだんは声で「それでお願い」
    B        メニューをやめる。ふだんは声で「メニューをやめて」
             (P/N/B は Gemini Live が使えないときなどの予備。画面の操作の説明には出さない)
    E        練習のまとめ:集計の数字とフォームから、3 文以内のアドバイス(Gemini Live。使えなければ決まった形の一言)
    T        ラケット(StickS3)を RACKET1 → RACKET2 → … → RACKET10 → RACKET1 の順に切り替える(画面の上の「ラケット切り替え」ボタンを押しても同じ。
             押すまでは、先に届いた方を使う。押した後は、選んだ方だけを使う)
    U        利用者の切り替え(4 秒以内に 2 回押す。画面の上の「次の人へ」ボタンでも同じ):自動狙い・自動発射を切り、
             前の人の集計・連続・フォームの比較・メニュー・Gemini との会話を消す。保存した記録と、狙いの学習は消さない
    J/K/L    直前の発射を打ち返せたか:打ち返した / 空振り / 振らなかった(自動の判定より優先。段階3)
W/A/S/D を押すと自動狙いは切れる(手で合わせたいとき)。スペース(停止)で自動狙い・自動発射とも切れる。

発射の結果は自動で判定する:受け手が飛んできたシャトルを取りに行くと、撃った時の立ち位置から
取った位置までの差を結果として学習する。見送ったときなどは Z/X/C キーで直すか、
このプログラムを起動した**ターミナル**に文章を打って Enter(例:「1m足りない」「右に30cm」)。
人の入力が自動判定より優先される。「help」で入力の例が出る。

音声(既定でオン。--no-voice で切る。voice_control.py、voice/assistant.py):「ストップ」= スペースと同じ停止、「スタート」= 止める前の強さで
自動狙い・自動発射をオン。基本は Gemini Live と会話し、スタートは Gemini に任せる。ストップは Whisper が常に聞いている。
Gemini にはトランシーバー式で話しかける:「どうぞ」→ 話す → 「どうぞ」(その間の声だけを送る。--gemini-open-mic で前の動き)。
例:「どうぞ、発射を始めて、どうぞ」「どうぞ、練習メニューを作って、どうぞ」。「ストップ」は合図なしでいつでも効く。
回線が悪いときは Whisper でスタート・ストップだけ使え、VOICEVOX で「接続が切れました」「接続が戻りました」と知らせる。
StickS3 のボタンは操作に使わない(表示とログだけ)。認識結果は voice_logs/voice_<セッション>.csv。記録は shots/shots_<セッション>.csv(Git で共有する)、録画は shots/session_<セッション>.mp4。
"""

import argparse
import collections
import datetime
import logging
import queue
import secrets
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import config
import main as manual
from auto_controller import AutoController, AutoStatus, custom_output, shot_power_text
from ballistics import ARC_LABELS
from camera import CameraError
from feedback import HELP_TEXT
from gemini_window import GeminiLiveWindow, live_view
from window_layout import WindowLayout
from imu_sync import ImuSync
from practice_log import SOURCE_AUTO, SOURCE_HUMAN, PracticeLog
from rally_result import HIT, NO_SWING, RESULT_LABELS, SWING_MISS, UNKNOWN, RallyJudge
from coach import Coach
from form import FormTracker
from impact_sound import SoundJudge, SoundRing, load_examples
from menu import menu_arcs_allowed
from practice_plan import MenuPlanner
from summary import summarize
from swing import SwingMonitor
from user_reset import UserReset
from session_video import SessionVideo
from shots import MODE_LABELS, ShotLog
from speed_learn import SpeedLearnPlan
from voice_control import KIND_LABELS, VoiceControl

log = logging.getLogger("launcher.auto_main")

GRAY, WHITE, GREEN, RED, YELLOW = manual.GRAY, manual.WHITE, manual.GREEN, manual.RED, manual.YELLOW


# ============================================================
# ターミナルからの入力(別スレッドで1行ずつ読む)
# ============================================================

class ConsoleInput:
    def __init__(self, stream=None):
        self._stream = stream if stream is not None else sys.stdin
        self._queue: "queue.Queue[str]" = queue.Queue()

    def start(self) -> None:
        threading.Thread(target=self._run, name="console-input", daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                line = self._stream.readline()
            except Exception as e:
                log.warning("ターミナルからの入力を読めなくなりました: %s", e)
                return
            if not line:  # 入力が閉じられた
                return
            self._queue.put(line)

    def lines(self):
        while True:
            try:
                yield self._queue.get_nowait()
            except queue.Empty:
                return


# ============================================================
# 画面
# ============================================================

class AutoScreen(manual.Screen):
    BAR = 88                        # 上の帯(ラケットのボタン、Gemini に送っているか)の高さ
    HEIGHT = 1060 - BAR             # 帯の下の文字の部分(帯と合わせて 1060)
    RACKET_BUTTON = (16, 8, 236, 40)    # 「ラケット切り替え」ボタン(x0, y0, x1, y1。帯の中の位置 = 画面の位置)
    USER_BUTTON = (736, 8, 944, 40)     # 「次の人へ」(利用者の切り替え)ボタン
    GEMINI_BADGE = (16, 48, 944, 80)    # Gemini に声を送っているかの表示

    def __init__(self):
        super().__init__()
        self.auto: AutoStatus = None
        self.voice_lines = None     # --voice のときの表示((文字, 色) のリスト)
        self.menu_lines = []        # 練習メニュー(段階6)
        self.racket_text = "ラケット: 音声・IMU を使っていません"
        self.racket_enabled = False     # 切り替えられるか(UDP で受信しているとき)
        self.racket_clicked = False     # ボタンが押された(メインのループで処理して False に戻す)
        self.gemini_text, self.gemini_state = "Gemini: 使っていません", GEMINI_OFF
        self.user_number = 1
        self.user_armed = False         # 1 回押されて、確認を待っている
        self.user_clicked = False
        self.user_after_shot = 0        # この番号までの発射は前の人のもの(画面に出さない)

    def on_mouse(self, event, x, y, flags=0, param=None) -> None:
        """cv2.setMouseCallback 用。ボタンの中で左クリックされたら racket_clicked・user_clicked を立てる。"""
        x0, y0, x1, y1 = self.RACKET_BUTTON
        if event == cv2.EVENT_LBUTTONDOWN and x0 <= x <= x1 and y0 <= y <= y1:
            self.racket_clicked = True
        x0, y0, x1, y1 = self.USER_BUTTON
        if event == cv2.EVENT_LBUTTONDOWN and x0 <= x <= x1 and y0 <= y <= y1:
            self.user_clicked = True

    def render(self, status, camera, messages, mock):
        body = super().render(status, camera, messages, mock)
        bar = np.full((self.BAR, self.WIDTH, 3), 45, np.uint8)
        x0, y0, x1, y1 = self.RACKET_BUTTON
        cv2.rectangle(bar, (x0, y0), (x1, y1), (90, 70, 40) if self.racket_enabled else (60, 60, 60), -1)
        cv2.rectangle(bar, (x0, y0), (x1, y1), WHITE if self.racket_enabled else GRAY, 1)
        label, color = "ラケット切り替え (T)", WHITE if self.racket_enabled else GRAY
        state_color = GREEN if self.racket_enabled else GRAY
        g0, h0, g1, h1 = self.GEMINI_BADGE
        fill, gemini_color = GEMINI_BADGE_COLORS[self.gemini_state]
        cv2.rectangle(bar, (g0, h0), (g1, h1), fill, -1)
        a0, b0, a1, b1 = self.USER_BUTTON
        cv2.rectangle(bar, (a0, b0), (a1, b1), (40, 40, 200) if self.user_armed else (90, 70, 40), -1)
        cv2.rectangle(bar, (a0, b0), (a1, b1), WHITE, 1)
        user_label = "もう一度押す" if self.user_armed else f"次の人へ (U) {self.user_number}人目"
        if self._font is None:
            cv2.putText(bar, "RACKET (T)", (x0 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            cv2.putText(bar, self.racket_text.encode("ascii", "replace").decode(), (x1 + 16, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 1)
            cv2.putText(bar, "PRESS AGAIN" if self.user_armed else f"NEXT USER (U) #{self.user_number}",
                        (a0 + 10, b1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
            cv2.putText(bar, self.gemini_text.encode("ascii", "replace").decode(), (g0 + 10, h1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, gemini_color, 1)
        else:
            from PIL import Image, ImageDraw
            pil = Image.fromarray(bar)
            draw = ImageDraw.Draw(pil)
            draw.text((x0 + 12, y0 + 5), label, font=self._font, fill=color)
            draw.text((x1 + 16, y0 + 5), self.racket_text, font=self._font, fill=state_color)
            draw.text((a0 + 12, b0 + 5), user_label, font=self._font, fill=WHITE)
            draw.text((g0 + 12, h0 + 5), self.gemini_text, font=self._font, fill=gemini_color)
            bar = np.asarray(pil)
        return np.vstack([bar, body])

    def _footer_lines(self):
        voice = [] if self.voice_lines is None else [
            ("音声:Gemini には「どうぞ」→ 話す →「どうぞ」  「ストップ」= 停止(合図なしでいつでも。スペースと同じ)",
             GRAY)]
        return voice + [
            (f"G:初心者⇔通常モード(初心者:ドライブだけ・出力{config.BEGINNER_ROLLER_PERCENT}%・2/3/4 はこの出力・H なし)",
             GRAY),
            ("M:自動狙い オン/オフ  F:自動発射 オン/オフ  H:弾道 低い/高い  (W/A/S/D で自動狙いは切れる)", GRAY),
            ("結果: 受け手が取りに行けば自動判定  Z:足りない X:ちょうど C:超えた(見送ったとき)", GRAY),
            ("1:発射  2/3/4:強さ 弱/中/強  5:ローラー停止  W/S:pitch -/+  A/D:yaw -/+", GRAY),
            ("スペース:停止  R:モーター再開  Q:終了   結果はターミナルに入力(help で例)", GRAY),
            ("J/K/L:打ち返した/空振り/振らなかった  E:練習のまとめ", GRAY),
            ("メニュー:声で「メニューを作って」→「それでお願い」で選ぶ →「スタート」で始める(「メニューをやめて」でやめる)",
             GRAY),
            ("T:ラケット切り替え(RACKET1〜10 を順に)  U を 2 回:利用者の切り替え(どちらも上のボタンでも)", GRAY),
        ]

    def _build_lines(self, s, mock):
        lines = super()._build_lines(s, mock)
        if custom_output(s.feeder):     # 初心者モードの出力は、強さ 1〜3 の表示(弱 20% など)にしない
            text = f"ローラーの出力: {s.feeder.percent}%(初心者モードの出力。強さ 1〜3 ではない)"
            lines = [(text, GREEN) if t.startswith("ローラーの強さ:") else (t, c) for t, c in lines]
        a = self.auto
        if a is None:
            return lines
        lines.append(("", WHITE))
        if a.beginner:
            lines.append((f"モード: 初心者(ドライブ・出力 {config.BEGINNER_ROLLER_PERCENT}%・"
                          f"{config.BEGINNER_PITCH_DEG:+.1f}°。飛距離は未測定)  G で通常モード", GREEN))
        else:
            lines.append(("モード: 通常モード" + ("(速度学習版)" if a.speed_learn is not None
                                                  else "  G で初心者モード"), WHITE))
        lines.append((f"自動狙い: {'オン' if a.aim_enabled else 'オフ'}   自動発射: {'オン' if a.fire_enabled else 'オフ'}"
                      f"   弾道: {ARC_LABELS[a.arc]}", GREEN if a.aim_enabled else WHITE))
        if a.speed_pending:
            lines.append(("  強さ: 人を見つけたら、立ち位置から自動で決めます", YELLOW))
        sol = a.solution
        if a.person is None:
            age = "" if a.person_age_sec is None else f"({a.person_age_sec:.0f} 秒前から)"
            lines.append((f"  狙う人: 見失っています{age}", YELLOW if a.aim_enabled else WHITE))
        elif sol is not None:
            lines.append((f"  狙う人: 発射口から {sol.person_distance_cm / 100:.2f}m、方向 {sol.person_yaw_deg:+.1f}°",
                          WHITE))
            pitch = "---" if sol.pitch_deg is None else f"{sol.pitch_deg:+.1f}°"
            pred = "" if sol.predicted_distance_cm is None else f"(予想飛距離 {sol.predicted_distance_cm / 100:.2f}m)"
            lines.append((f"  計算した狙い: yaw {sol.yaw_deg:+.1f}°  pitch {pitch}{pred}"
                          + ("  合っている" if a.settled else ""), GREEN if a.settled else WHITE))
            for w in sol.warnings:
                lines.append((f"   ・{w}", YELLOW))
        if a.fire_enabled:
            if a.auto_fire_reasons:
                lines.append(("  自動発射: 待っています", YELLOW))
                for r in a.auto_fire_reasons[:4]:
                    lines.append((f"   ・{r}", YELLOW))
            else:
                lines.append(("  自動発射: 条件がそろいました", GREEN))
        if a.speed_learn is not None:
            lines.extend(speed_learn_lines(a.speed_learn))
        lines.extend(self.menu_lines)       # 声の表示より上に出す(下の方だと気づきにくい)
        if self.voice_lines is not None:
            lines.extend(self.voice_lines)
        lines.append((f"  学習: {a.model_text}", GRAY))
        lines.append((f"  録画: {a.video_name or 'していません'}", GRAY))
        for shot in reversed(a.recent_shots):
            if shot.shot_id <= self.user_after_shot:
                continue
            if shot.shot_id in a.judging_ids:
                result, color = "(受け手の動きを見て判定中…)", GRAY
            else:
                result = shot.result_text()
                color = WHITE if shot.label_source() is not None else YELLOW
                result = result or "(結果がありません。Z/X/C キーか文章で入力)"
            lines.append((f"  #{shot.shot_id} {shot_power_text(shot)} pitch {shot.pitch_deg:+.1f}° → {result}", color))
        return lines


def assistant_screen_lines(st):
    """Gemini Live と安全策のどちらで動いているか、最後の会話、VOICEVOX・スピーカーの問題。"""
    if st is None:
        return []
    if st.live is None:
        return [(f"会話: [{st.sending_label}] {st.mode_label}  ― {st.reason}", GRAY)]
    online = st.mode == "gemini"
    lat = "" if st.last_reply_latency is None else f"、返事まで {st.last_reply_latency:.1f} 秒"
    lines = [(f"会話: [{st.sending_label}] {st.mode_label}(Gemini {st.live.state}{lat})"
              + ("" if online else f"  ― {st.reason}"), GREEN if online else YELLOW)]
    if st.last_notice_latency is not None or st.interruptions:
        notice = "" if st.last_notice_latency is None else f"声かけまで {st.last_notice_latency:.1f} 秒"
        cut = f"途中で止まった {st.interruptions} 回(物音で {st.noise_interruptions})" if st.interruptions else ""
        lines.append((f"  {'、'.join(x for x in (notice, cut) if x)}", GRAY))
    if st.last_heard or st.last_reply:
        lines.append((f"  聞き取り「{st.last_heard[-30:]}」→ 返事「{st.last_reply[-40:]}」", GRAY))
    if st.last_note:
        lines.append((f"  {st.last_note}", GRAY))
    for err in (st.tts_error, st.player_error):
        if err:
            lines.append((f"  {err}", RED))
    return lines


def imu_screen_line(st):
    """IMU の受信の有無、1 秒あたりの数、推定した遅れ(段階1)。"""
    if st is None:
        return ("IMU: 使っていません", GRAY)
    if not st.receiving:
        return (f"IMU: 受信なし(これまで {st.count} 個)", YELLOW)
    delay = "---" if st.delay_ms is None else f"{st.delay_ms:.0f}ms"
    extra = "" if st.settled else "、時刻合わせの準備中"
    if st.lost or st.restarts:
        extra += f"、抜け {st.lost}・再起動 {st.restarts}"
    return (f"IMU: 受信中 {st.rate:.0f}/秒  遅れの推定 {delay}(カメラ {config.CAMERA_LATENCY_SEC * 1000:.0f}ms){extra}",
            GREEN if st.settled else YELLOW)


def swing_screen_line(mon, now: float):
    """最後のスイングの角速度と、発射からの秒数(段階2。「ラケットの速さ」は出さない)。"""
    if mon is None:
        return ("スイング: 使っていません", GRAY)
    s, m = mon.last_swing, mon.last_match
    if s is None:
        text = "スイング: まだありません"
    else:
        text = (f"スイング: 最後 {s.peak_gyro_dps:.0f}deg/s({now - s.peak_t:.0f} 秒前"
                + ("、頭打ち" if s.clipped else "") + ")")
    if m is not None:
        text += (f"  #{m.shot_id}: 発射から {m.since_fire_sec:.2f} 秒" if m.swing is not None
                 else f"  #{m.shot_id}: スイングなし({m.reason})")
    return (text, WHITE)


def form_screen_line(tracker, rally=None):
    """フォーム(段階5):最後のスイングの角度(目安)。打ち返した・空振りの両方が十分たまったら比較も 1 つ出す。"""
    if tracker is None:
        return ("フォーム: 使っていません", GRAY)
    s = tracker.last
    if s is None:
        return ("フォーム(目安): まだスイングがありません", GRAY)
    text = f"フォーム(目安): 最後のスイング {s.describe()}"
    if rally is not None:
        ready = [c for c in tracker.compare(rally.final) if c.ready]
        if ready:
            text += f"  {ready[0].text}"
    return (text, WHITE)


def coach_screen_line(coach):
    """声かけ(段階4):送った・捨てた数と、続けて打ち返せた回数。"""
    if coach is None:
        return ("声かけ: 使っていません", GRAY)
    return (f"声かけ: 送った {coach.sent}・捨てた {coach.dropped}  続けて打ち返し {coach.streak}(最高 {coach.best_streak})",
            GRAY)


def step_coach(coach, assistant, controller, launcher_status, now: float, plog=None) -> None:
    """声かけを 1 回分すすめる:シャトルの残りを見て、送ってよければ知らせを 1 つ送る(待たない)。"""
    auto_firing = controller.fire_enabled
    coach.on_feeder(launcher_status.shuttle, auto_firing, now)
    can_send = auto_firing and assistant.can_notify(now, config.COACH_QUIET_AFTER_SPEECH_SEC)
    notice = coach.next_notice(now, can_send)
    if notice is None:
        return
    if assistant.send_notice(notice.text, now):
        log.info("声かけの知らせ: %s", notice.text)
        if plog is not None:
            plog.event("声かけ", None, notice.text)
    else:
        coach.sent_failed(notice)


MENU_KEYS = ("p", "n", "b", "e")


def make_summary_fn(controller, get_rally, swing_dps, get_form, is_current=lambda shot_id: True):
    """練習の集計(数字だけ)を作る関数。rally・form はあとで None になることがあるので、関数で受け取る。
    is_current(発射番号) が False の発射(前の利用者のもの)は数えない。"""
    def build():
        rally, form = get_rally(), get_form()
        shots = [(s.shot_id, s.arc) for s in controller.shot_log.session_shots() if is_current(s.shot_id)]
        results = {}
        if rally is not None:
            for sid, _ in shots:
                r = rally.trusted(sid)
                if r is not None:
                    results[sid] = r
        notes = []
        if form is not None and rally is not None:
            notes = [c.text for c in form.compare(rally.final) if c.ready]
        s = summarize(shots, results, list(swing_dps), notes, form.overview() if form is not None else None)
        if rally is not None:
            said = [rally.final(sid) for sid, _ in shots]
            s.estimate = (said.count(HIT), said.count(SWING_MISS))
        return s
    return build


def handle_user_key(user, key: int, clicked: bool, now: float) -> bool:
    """U キーかボタンが、続けて 2 回押されたら True(利用者を切り替える)。"""
    if not clicked and (key < 0 or key == 255 or chr(key & 0xFF).lower() != config.USER_KEY):
        return False
    if user.press(now):
        return True
    log.info("利用者を切り替えるには、%.0f 秒以内にもう一度押してください。", user.confirm_sec)
    return False


def switch_user(user, controller, now: float, rally=None, coach=None, form=None, planner=None, swing_mon=None,
                swing_dps=None, voice=None, plog=None) -> None:
    """次の人にする。**最初に自動狙い・自動発射を切る**(前の人が離れ、次の人が入る間に撃たないように)。

    消すのは画面・集計・会話だけ。保存した記録と、発射機の狙いの学習・モード・ラケットの選択はそのまま。
    1 つの部品で失敗しても、残りは消す。
    """
    controller.disable("利用者を切り替えたため")
    controller.menu_interval_sec = None
    shots = controller.shot_log.session_shots()
    user.begin(shots[-1].shot_id if shots else 0)
    if swing_dps is not None:
        swing_dps.clear()
    if swing_mon is not None:
        swing_mon.linker.last_swing = swing_mon.linker.last_match = None
    for name, part, reset in (("打ち返しの判定", rally, lambda: rally.reset_user(user.after_shot)),
                              ("声かけ", coach, lambda: coach.reset_user()),
                              ("フォーム", form, lambda: form.reset_user(now)),
                              ("メニュー", planner, lambda: planner.reset_user()),
                              ("会話", voice, lambda: voice.new_conversation(f"利用者が {user.number} 人目に変わった"))):
        if part is None:
            continue
        try:
            reset()
        except Exception as e:
            log.error("%sを新しい利用者用に消せませんでした(%s: %s)。", name, type(e).__name__, e)
    if voice is not None:
        try:
            from voice import settings as voice_settings
            voice.announce(voice_settings.ANNOUNCE_USER)    # 会話を消した後に言う(先に言うと、一緒に消える)
        except Exception as e:
            log.error("利用者の切り替えを声で知らせられませんでした(%s: %s)。", type(e).__name__, e)
    text = f"{user.number} 人目(#{user.after_shot + 1} から)"
    log.info("利用者を切り替えました:%s。自動狙い・自動発射はオフです。保存した記録は消していません。", text)
    if plog is not None:
        plog.event("利用者の切り替え", None, text)


RACKET_KEY = "t"

# Gemini に声を送っているかの表示(上の帯)
GEMINI_OFF, GEMINI_WAITING, GEMINI_SENDING, GEMINI_DOWN = "off", "waiting", "sending", "down"
GEMINI_BADGE_COLORS = {     # (帯の色, 文字の色)。BGR
    GEMINI_OFF: ((55, 55, 55), GRAY),
    GEMINI_WAITING: ((50, 90, 40), WHITE),      # 緑:送っていない(「どうぞ」で話しかけられる)
    GEMINI_SENDING: ((40, 40, 200), WHITE),     # 赤:送信中
    GEMINI_DOWN: ((30, 110, 140), WHITE),       # 黄土色:つながっていない
}


def gemini_screen_state(st):
    """VoiceAssistant.status()(なければ None)→ (上の帯の文, GEMINI_*)。"""
    if st is None or st.live is None:
        return "Gemini: 使っていません(声は外に送っていません)", GEMINI_OFF
    if st.mode != "gemini":
        return "Gemini: つながっていません ― 声は送っていません(スタート・ストップは Whisper)", GEMINI_DOWN
    if st.ptt:
        if st.ptt_open:
            left = "" if st.ptt_left_sec is None else f"、あと {st.ptt_left_sec:.0f} 秒で自動で終わり"
            return f"● Gemini に送信中 ―「どうぞ」で終わり{left}", GEMINI_SENDING
        return "Gemini: 止まっています(声は送っていません)―「どうぞ」で話しかける", GEMINI_WAITING
    if st.sending:
        return "● Gemini に送信中(ずっと聞いています。--gemini-open-mic)", GEMINI_SENDING
    return "Gemini: 止まっています(声は送っていません)", GEMINI_WAITING


def racket_receiver(voice):
    """ラケットを切り替えられる受信(UDP)。音声を使っていない・TCP のときは None。"""
    receiver = getattr(getattr(voice, "pipeline", None), "receiver", None)
    return receiver if hasattr(receiver, "select_device") else None


def racket_screen_state(voice):
    """上の帯に出す (文, 切り替えられるか)。"""
    receiver = racket_receiver(voice)
    if receiver is None:
        return "ラケット: 音声・IMU を使っていません", False
    rs = receiver.status()
    using = rs.active_device if rs.receiving or rs.imu_receiving else ""
    if rs.selected_device:
        text = f"ラケット: {rs.selected_device}(選択)" + ("  受信中" if using else "  届いていません")
    else:
        text = "ラケット: 自動(先に届いた方)" + (f"  {using} を受信中" if using else "  届いていません")
    if len(receiver.choices) < 2:
        text += "(切り替え先なし)"
    return text, len(receiver.choices) >= 2


def handle_racket_key(voice, key: int, clicked: bool = False) -> bool:
    """T キーかボタンなら、ラケットを次の方に切り替えて True。"""
    if not clicked and (key < 0 or key == 255 or chr(key & 0xFF).lower() != RACKET_KEY):
        return False
    receiver = racket_receiver(voice)
    if receiver is None:
        log.warning("ラケットを切り替えられません(音声・IMU を使っていません。--no-voice のときや、受信を始められなかったとき)。")
        return True
    if len(receiver.choices) < 2:
        log.warning("切り替え先のラケットがありません(受け付けるのは %s だけ。--voice-device-id で 2 つ指定する)。",
                    ",".join(receiver.choices))
        return True
    receiver.select_device(receiver.next_device())
    return True


def handle_menu_key(planner, controller, key: int, now: float) -> bool:
    """P/N/B/E なら処理して True。発射機は動かさない(メニューを選んでも、自動発射は始まらない)。"""
    if planner is None or key < 0 or key == 255:
        return False
    ch = chr(key & 0xFF).lower()
    if ch not in MENU_KEYS:
        return False
    if ch == "p":
        planner.request(now)
    elif ch == "n":
        select_menu(planner, controller)
    elif ch == "b":
        cancel_menu(planner, controller)
    elif ch == "e":
        planner.request_advice(now)
    log.info("メニュー: %s", planner.note)
    return True


def select_menu(planner, controller):
    """画面に出ている提案を選ぶ(N キー・声の accept_menu)。発射は始めない。選べなければ None。"""
    runner = planner.accept()
    if runner is not None:
        # 選んだ時点の発射の数から数える(選んだ後の最初の発射も数え漏れないように)
        planner._seen_runner, planner._seen_shots = runner, len(controller.shot_log.session_shots())
        apply_menu_set(planner, controller, force=True)
    return runner


def cancel_menu(planner, controller) -> None:
    """メニューをやめる(B キー・声の cancel_menu)。"""
    planner.cancel()
    controller.menu_interval_sec = None


def handle_menu_call(planner, controller, voice, call, now: float) -> None:
    """Gemini の propose_menu / accept_menu / cancel_menu を受け持つ。発射機は動かさない。"""
    if planner is None:
        voice.answer_tool(call, False, "練習メニューは使っていません(--no-menu)")
        return
    if call.kind == "menu":
        planner.on_menu_call(call, now)
    elif call.kind == "menu_accept":
        if select_menu(planner, controller) is None:
            voice.answer_tool(call, False, "選べるメニューがありません。先に propose_menu で提案してください")
        else:
            voice.answer_tool(call, True, "選びました。発射はまだ始まりません。始めるときは、選手に「スタート」と"
                                          "言ってもらってください")
    elif call.kind == "menu_cancel":
        cancel_menu(planner, controller)
        voice.answer_tool(call, True, "メニューをやめました")
    log.info("メニュー: %s", planner.note)


def apply_menu_set(planner, controller, force: bool = False) -> None:
    """今のセットの間隔と弾道を発射機の設定に入れる(セットが変わったときだけ弾道を変える)。撃ち始めはしない。"""
    runner = planner.runner
    if runner is None or runner.finished:
        controller.menu_interval_sec = None
        return
    controller.menu_interval_sec = runner.interval_sec()
    key = (id(runner), runner.p.index)
    if force or getattr(planner, "_applied_set", None) != key:
        planner._applied_set = key
        controller.set_arc(runner.arc())


def step_menu(planner, controller, now: float, plog=None) -> None:
    """メニューを 1 回分すすめる:球数に達したら自動発射をオフにし、次のセットの設定を入れる。"""
    runner = planner.runner
    if runner is not None:
        # 撃った数は発射の記録から数える(出来事の知らせ先が壊れても、数え漏れないように)
        shots = controller.shot_log.session_shots()
        seen = getattr(planner, "_seen_shots", None)
        if seen is None or getattr(planner, "_seen_runner", None) is not runner:
            planner._seen_runner, planner._seen_shots, seen = runner, len(shots), len(shots)
        for _ in range(len(shots) - seen):
            runner.on_fire(now)
        planner._seen_shots = len(shots)
        stop = runner.take_stop()
        if stop:
            controller.disable(stop)            # **球数に達したら必ず自動発射をオフ**。次のセットも人が始める
            log.info("%s。自動発射をオフにしました。", stop)
            if plog is not None:
                plog.event("メニュー", None, f"{stop}。自動発射をオフ")
            if runner.finished:
                planner.runner = None
                controller.menu_interval_sec = None
                planner.note = "メニューが終わりました"
                planner.request_advice(now)
        apply_menu_set(planner, controller)
    for kind, text in planner.poll(now):
        log.info("%s: %s", kind, text)


RALLY_KEYS = {"j": HIT, "k": SWING_MISS, "l": NO_SWING}


def rally_screen_line(judge):
    """打ち返せたかの判定(段階3):直前の判定と、これまでの数。"""
    if judge is None:
        return ("打ち返し: 使っていません", GRAY)
    c = judge.counts()
    total = (f"打ち返し {c[HIT]}・空振り {c[SWING_MISS]}・振らず {c[NO_SWING]}・不明 {c[UNKNOWN]}"
             "  [J・声「当たり」/ K・「空振り」/ L・「見送り」]")
    sid = judge.latest_shot()
    if sid is None:
        return (f"打ち返し: まだ発射していません  {total}", GRAY)
    final = judge.final(sid)
    if final is None:
        return (f"打ち返し: #{sid} 判定中  {total}", GRAY)
    who = "人" if sid in judge.human else "自動"
    color = GREEN if final == HIT else (YELLOW if final == UNKNOWN else WHITE)
    return (f"打ち返し: #{sid} {RESULT_LABELS[final]}({who})  {total}", color)


def handle_rally_key(judge, key: int, plog=None) -> bool:
    """J/K/L なら、直前の発射に人の判定を付けて True。"""
    if judge is None or key < 0 or key == 255:
        return False
    result = RALLY_KEYS.get(chr(key & 0xFF).lower())
    if result is None:
        return False
    sid = judge.latest_shot()
    if sid is None:
        log.warning("まだ発射していないので、打ち返せたかは入力できません。")
        return True
    set_rally_result(judge, sid, result, "キーで入力", plog)
    return True


def set_rally_result(judge, sid: int, result: str, how: str, plog=None) -> None:
    """人の正解を付ける(J/K/L キー、または声)。"""
    judge.set_human(sid, result)
    log.info("#%d: 打ち返せたか =「%s」(人の入力:%s。自動の判定より優先)", sid, RESULT_LABELS[result], how)
    if plog is not None:
        plog.rally(sid, result, SOURCE_HUMAN, how)
        plog.event("打ち返し判定", sid, f"人: {RESULT_LABELS[result]}({how})")


def handle_rally_voice(judge, item, voice, plog=None) -> None:
    """声の「当たり」「空振り」「見送り」:言い始めたときの直前の発射に付ける。付いたら短い音(当たり 1 回・ほか 2 回)。"""
    if judge is None or not item.rally:
        return
    sid = judge.shot_at(item.said_t)
    if sid is None:
        log.info("「%s」と聞こえましたが、その前に発射がないので付けません。", item.whisper.text)
        return
    set_rally_result(judge, sid, item.rally, f"声「{item.whisper.text}」", plog)
    voice.beep(1 if item.rally == HIT else 2)


class EventFanout:
    """AutoController.on_event を複数の先(練習の記録、スイングの結び付け)へ配る。壊れた先だけを外す。"""

    def __init__(self):
        self.listeners = []

    def add(self, f) -> None:
        self.listeners.append(f)

    def __call__(self, kind, shot_id, text, t) -> None:
        for f in list(self.listeners):
            try:
                f(kind, shot_id, text, t)
            except Exception as e:
                log.error("出来事を渡せませんでした(%s: %s)。この先には渡すのをやめます。", type(e).__name__, e)
                self.listeners.remove(f)


def start_practice_log(args, session):
    """練習の記録を始める。作れなければ記録なしで続ける。"""
    if args.no_practice_log:
        return None
    try:
        plog = PracticeLog(args.practice_dir, session)
    except OSError as e:
        log.error("練習の記録を作れませんでした: %s(記録なしで続けます)", e)
        return None
    log.info("練習の記録: %s(IMU と出来事。Git の管理外)", plog.dir)
    return plog


def speed_learn_lines(st):
    """速度学習版の進み具合:強さごとの集まった数、学習した速さ、立つ位置の目安。"""
    if st.finished:
        lines = [("速度学習: 全部の強さで集まりました(自動発射はオフ)。Q で終了してください", GREEN)]
    else:
        lines = [(f"速度学習: いまは強さ {st.current} を集めています(角度 {config.DRIVE_PITCH_DEG:+.1f}° 固定)", GREEN)]
    for r in st.rows:
        v = "---" if r.speed_ms is None else f"{r.speed_ms:.1f}m/s"
        guess = "" if r.catch_distance_cm is None else f"  目安 約{r.catch_distance_cm / 100:.1f}m"
        mark = "▶ " if r.speed == st.current else "  "
        color = WHITE if r.speed == st.current else GRAY
        lines.append((f"  {mark}強さ{r.speed}: {r.done}/{r.target} 発  学習した速さ {v}({r.learned_count}件){guess}",
                      color))
    return lines


def voice_screen_lines(vs, control: VoiceControl, last_result, assistant_status=None):
    """音声の受信・Whisper・最後の判定と、発射機にしたこと。"""
    rs, ws = vs.receiver, vs.whisper
    if rs.receiving:
        problems = rs.filled_packets + rs.big_gaps + rs.restarts
        who = f"{rs.active_device} " if rs.active_device else ""
        recv = f"受信中 {who}{rs.peer}({rs.audio_rate:.0f}/秒" + (f"、抜け {rs.filled_packets}" if problems else "") + ")"
    else:
        recv = f"受信なし(UDP {rs.audio_port}、装置 {rs.device_id})"
    speak = "  話しています…" if vs.segment_active else ""
    color = GREEN if rs.receiving and ws.state == "準備完了" else YELLOW
    lines = [(f"音声: {recv}  Whisper {ws.state}({ws.device}){speak}", color)]
    if ws.error:
        lines.append((f"  {ws.error}", RED))
    lines.extend(assistant_screen_lines(assistant_status))
    if last_result is not None:
        r = last_result
        label = f"捨てた({r.dropped_reason.split('(')[0]})" if r.dropped else r.command.label
        lines.append((f"  最後に認識: {r.wall_time:%H:%M:%S}「{r.text}」→ {label}(遅れ {r.latency_sec:.2f} 秒)", GRAY))
    if control.history:
        a = control.history[-1]
        stamp = datetime.datetime.fromtimestamp(a.wall_time).strftime("%H:%M:%S")
        what = KIND_LABELS[a.kind]
        by = "Gemini の" if a.source == "Gemini" else ""
        if a.accepted:
            lines.append((f"  {stamp} {by}音声で{what}: {a.detail}", RED if a.kind == "stop" else GREEN))
        else:
            lines.append((f"  {stamp} {by}音声で{what}: 受け付けませんでした({a.detail})", YELLOW))
    return lines


def start_voice(args, session):
    """--voice のとき、音声の受信・Whisper・Gemini Live を始める。

    (VoiceAssistant, 認識結果の記録, Gemini の記録) を返す。受信できなければ (None, None, None)(発射機はキーで操作できる)。
    Gemini Live・VOICEVOX・スピーカーが使えなくても止めない(Whisper のスタート・ストップは使える)。
    """
    try:
        from voice import settings as voice_settings
        from voice.assistant import VoiceAssistant
        from voice.pipeline import VoicePipeline
        from voice.records import EventLog, ResultLog
        from voice.transcriber import WhisperEngine
    except Exception as e:
        log.error("音声の部品を読み込めませんでした: %s(requirements-voice.txt を入れる。音声なしで続けます)", e)
        return None, None, None
    live = player = announcer = event_log = None
    if not args.no_gemini_live:
        from voice.live import GeminiLive
        from voice.llm import load_gemini_config
        from voice.player import AudioPlayer
        cfg = load_gemini_config()
        if cfg.has_key:
            player = AudioPlayer()
            live = GeminiLive(cfg, on_audio_out=player.play_pcm16, on_interrupted=player.clear,
                              ptt=not args.gemini_open_mic)
            from voice.tts import Announcer, Voicevox
            # VOICEVOX が使えないとき・--no-voicevox のときは、知らせの代わりに通知音を鳴らす
            announcer = Announcer(None if args.no_voicevox else Voicevox(), player)
            event_log = EventLog(voice_settings.LOG_DIR, session)
        else:
            log.warning("Gemini の API キーがないので、Gemini Live は使いません(Whisper のスタート・ストップだけ)。"
                        "使うにはリポジトリ直下の .env に GEMINI_API_KEY を書く。")
    engine = WhisperEngine(model_name=args.voice_model or voice_settings.WHISPER_MODEL, device=args.voice_device)
    pipeline = VoicePipeline(engine=engine, device_id=args.voice_device_id, audio_port=args.voice_audio_port,
                             imu_port=args.voice_imu_port, audio_listener=live.feed_audio if live else None)
    assistant = VoiceAssistant(pipeline, live=live, announcer=announcer, player=player, event_log=event_log,
                               start_max_latency_sec=config.VOICE_START_MAX_LATENCY_SEC,
                               ptt=not args.gemini_open_mic)
    try:
        assistant.start()
    except OSError as e:
        log.error("音声の受信ポート(UDP %d・%d)を開けませんでした: %s(ノートブックや voice_test.py が使っていないか確認。"
                  "音声なしで続けます)", args.voice_audio_port, args.voice_imu_port, e)
        assistant.stop()
        if event_log is not None:
            event_log.close()
        return None, None, None
    result_log = ResultLog(voice_settings.LOG_DIR, session)
    log.info("音声で操作できます(Whisper %s を準備中。認識結果: %s)。", engine.model_name, result_log.path)
    if live is not None:
        if live.ptt:
            log.info("Gemini Live(%s)に接続します。トランシーバー式:「どうぞ」と言ってから、もう一度「どうぞ」と"
                     "言うまでの声だけを Google に送ります(それ以外は無音を送る)。記録: %s", live.cfg.live_model, event_log.path)
        else:
            log.info("Gemini Live(%s)に接続します。つながっている間は、StickS3 の声を Google に送ります"
                     "(送らないなら --no-gemini-live)。記録: %s", live.cfg.live_model, event_log.path)
    else:
        log.info("Gemini Live は使いません。声は外部に送りません(Whisper は PC の中で動きます)。")
    return assistant, result_log, event_log


def draw_auto_overlay(frame, a: AutoStatus):
    """カメラ映像に、自動版の状態を書き込む(表示用のコピーに描く。録画には入らない)。"""
    if frame is None or a is None:
        return frame
    frame = frame.copy()
    text = (f"{'BEGINNER' if a.beginner else 'NORMAL'}  AUTO AIM {'ON' if a.aim_enabled else 'OFF'}"
            f"  AUTO FIRE {'ON' if a.fire_enabled else 'OFF'}  ARC {a.arc.upper()}")
    if a.video_name:
        text += "  REC"
    cv2.putText(frame, text, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if a.aim_enabled else (200, 200, 200), 2)
    if a.last_shot is not None:
        cv2.putText(frame, f"last shot #{a.last_shot.shot_id}", (10, frame.shape[0] - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


# ============================================================
# キー操作
# ============================================================

QUICK_KEYS = {"z": "short", "x": "ok", "c": "long"}


def handle_auto_key(controller: AutoController, launcher, key: int):
    if key < 0 or key == 255:
        return None
    ch = chr(key & 0xFF).lower()
    if ch == config.MODE_KEY:
        controller.toggle_beginner()
        return None
    if ch in ("2", "3", "4") and getattr(controller, "beginner", False) is True:
        # 初心者モード:強さは変えず、初心者モードの出力で回す(停止の後なら、これで発射できる状態に戻る)
        controller.beginner_roller(f"{ch} キー。初心者モードなので強さは変えません(変えるには G で通常モード)")
        if controller.manual_only is True:
            controller.beginner_pitch()      # カメラなし:自動狙いの代わりに、上下だけ合わせる
        return None
    if ch == "m":
        controller.toggle_aim()
        return None
    if ch == "f":
        controller.toggle_fire()
        return None
    if ch == "h":
        controller.toggle_arc()
        return None
    if ch == "1":
        controller.fire("key")   # 記録を残すため、launcher.fire() を直接呼ばない
        return None
    if ch in QUICK_KEYS:
        controller.quick_label(QUICK_KEYS[ch])
        return None
    if ch in ("w", "a", "s", "d"):
        controller.disable("手で向きを変えたため")
    elif ch == " ":
        controller.disable("停止したため")
    elif ch == "5":   # ローラー停止。自動狙いのままだと、狙い直すときに強さを選んでローラーが回り直すので切る
        controller.disable("ローラーを止めたため")
    return manual.handle_key(launcher, key)


def menu_arcs_for(controller):
    """練習メニューで使える弾道:初心者モード・速度学習版はドライブだけ。"""
    return menu_arcs_allowed(controller.speed_learn is not None or controller.beginner)


def start_in_beginner(args) -> bool:
    """起動時のモード:初心者モード。--speed-learn のときだけ通常モード。"""
    return not args.speed_learn


def gemini_unused_reason(args, voice) -> str:
    """Gemini Live を使っていない理由(灰色で出す)。使っている・キーが無い(赤)ときは空。"""
    if not args.voice:
        return "音声を使っていません(--no-voice)"
    if voice is None:
        return "音声を始められませんでした(部品・受信ポート。ターミナルのログを見る)"
    if args.no_gemini_live:
        return "使わない設定です(--no-gemini-live。声は外に送っていません)"
    return ""


def gemini_window_view(args, voice):
    """Gemini Live の状態ウィンドウに出す内容。"""
    unused = gemini_unused_reason(args, voice)
    if unused:
        return live_view(None, unused)
    if not voice.uses_gemini:
        return live_view(None, no_key=True)     # キーがないので Gemini Live を作らなかった(start_voice)
    return live_view(voice.status())


# ============================================================
# 起動
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="発射機の統合版(自動・学習版)")
    parser.add_argument("--mock", action="store_true", help="実機の代わりに偽物のモーターと Arduino を使う")
    parser.add_argument("--serial-port", default=config.SERIAL_PORT)
    parser.add_argument("--can-interface", default=config.CAN_INTERFACE, choices=config.CAN_INTERFACES,
                        help="USB-CAN の種類:slcan(CANable 系。COM ポート)/ pcan(PCAN-USB・XCAN-USB。"
                             f"--can-channel を省くと {config.PCAN_DEFAULT_CHANNEL})")
    parser.add_argument("--can-channel", default=config.CAN_CHANNEL)
    parser.add_argument("--mock-can-fail-after", type=float, default=None, metavar="SEC")
    parser.add_argument("--camera-file", type=Path, default=None, metavar="VIDEO",
                        help="カメラの代わりに動画ファイルを使う")
    parser.add_argument("--no-camera", action="store_true",
                        help="カメラを使わず、手動で撃つ(録画・自動狙い・自動発射なし。2 キーで初心者モードのドライブ、"
                             "A/D で左右、1 で発射)")
    parser.add_argument("--no-record", action="store_true", help="録画しない")
    parser.add_argument("--reset-windows", action="store_true",
                        help="画面を、覚えた位置・大きさではなく最初の位置・大きさで開く(別のディスプレイを外したときなど)")
    parser.add_argument("--motor-trace", action="store_true",
                        help="モーターの制御の記録(角度・目標・速さ・電流)を logs/motor_trace_<日時>.csv に残す")
    parser.add_argument("--voice", action=argparse.BooleanOptionalAction, default=True,
                        help="StickS3 のマイクの声(「スタート」「ストップ」)でも操作する(UDP で受信。voice/settings.py)。"
                             "既定でオン。--no-voice で使わない。使えないとき(部品が無い・ポートが開けない)は音声なしで続ける")
    parser.add_argument("--voice-model", default=None, help="--voice の Whisper のモデル(既定 large-v3-turbo)")
    parser.add_argument("--voice-device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="--voice の Whisper を動かす装置(既定 auto)")
    parser.add_argument("--voice-device-id", default="RACKET1,RACKET2,RACKET3,RACKET4,RACKET5,RACKET6,RACKET7,RACKET8,RACKET9,RACKET10",
                        help="--voice で受け付ける StickS3 の装置ID(カンマ区切り。使うのは届いている 1 本ずつ)")
    parser.add_argument("--voice-audio-port", type=int, default=5004, help="--voice の音声の UDP ポート")
    parser.add_argument("--voice-imu-port", type=int, default=5001, help="--voice の IMU・ボタンの UDP ポート")
    parser.add_argument("--no-gemini-live", action="store_true",
                        help="Gemini Live を使わない(Whisper のスタート・ストップだけ。声を外に送らない)")
    parser.add_argument("--no-voicevox", action="store_true", help="接続の知らせを VOICEVOX で言わない")
    parser.add_argument("--gemini-open-mic", action="store_true",
                        help="トランシーバー式(「どうぞ」で話しかけ始め・終わり)をやめ、声をずっと Gemini Live に送る"
                             "(前の動き。スピーカーの Gemini の声をマイクが拾うと、返事が途切れる)")
    parser.add_argument("--speed-learn", nargs="?", type=int, const=config.SPEED_LEARN_SHOTS, default=None,
                        metavar="N", help="速度学習版:ドライブの角度のまま、強さ 1〜3 を N 発ずつ撃って"
                                          f"強さと発射の速さの対応表を集め直す(既定 {config.SPEED_LEARN_SHOTS} 発)")
    parser.add_argument("--no-swing", action="store_true", help="IMU によるスイングの検出を使わない")
    parser.add_argument("--no-menu", action="store_true",
                        help="練習メニューと練習後のアドバイス(P/N/B/E キー、propose_menu、get_practice_summary)を使わない")
    parser.add_argument("--no-form", action="store_true", help="フォームの評価(関節の角度)を使わない")
    parser.add_argument("--hand", choices=["right", "left"], default=config.FORM_DOMINANT_ARM,
                        help="利き腕(フォームの肘・肩の角度に使う)")
    parser.add_argument("--no-coach", action="store_true",
                        help="Gemini Live からの声かけ(結果・補充の知らせ)を使わない(会話は残る)")
    parser.add_argument("--no-sound", action="store_true",
                        help="打球音の判定を使わない(スイングの前後約 1 秒の音も残さない)")
    parser.add_argument("--no-rally", action="store_true", help="打ち返せたかの判定(自動と J/K/L キー)を使わない")
    parser.add_argument("--no-practice-log", action="store_true",
                        help="練習の記録(IMU と出来事。practice_logs/)を書かない")
    parser.add_argument("--practice-dir", type=Path, default=config.PRACTICE_LOG_DIR,
                        help=f"練習の記録のフォルダ。既定: {config.PRACTICE_LOG_DIR}")
    parser.add_argument("--shots-dir", type=Path, default=config.SHOTS_DIR,
                        help=f"発射の記録と録画のフォルダ(学習はここの shots_*.csv すべてから)。既定: {config.SHOTS_DIR}")
    args = parser.parse_args(argv)
    if args.no_camera and (args.speed_learn or args.camera_file):
        parser.error("--no-camera は --speed-learn・--camera-file と一緒に使えません")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    recent = manual.setup_logging()
    if not args.no_camera:
        manual.start_yolo_preload()   # YOLO の準備は遅いので、最初に別のスレッドで始める
    log.info("自動版を起動します(%s)。", "MOCK" if args.mock else
             f"実機 CAN={args.can_interface} {config.can_channel_for(args.can_interface, args.can_channel)} "
             f"Arduino={args.serial_port}")

    # 複数の PC で同じ秒に起動しても重ならないよう、日時に乱数 4 桁を付ける
    session = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
    shot_log = ShotLog(args.shots_dir, session)
    video = None if args.no_record or args.no_camera else SessionVideo(args.shots_dir, session)
    launcher = manual.build_launcher(args)
    plan = SpeedLearnPlan(args.speed_learn) if args.speed_learn else None
    controller = AutoController(launcher, shot_log, video=video, speed_learn=plan, beginner=start_in_beginner(args))
    controller.manual_only = args.no_camera
    log.info("%sで起動しました。G キーで切り替えます%s。", MODE_LABELS[controller.mode],
             "(速度学習版は通常モードだけ)" if plan is not None else "")
    if plan is not None:
        log.info("速度学習版です。M(自動狙い)と F(自動発射)か、声の「スタート」で始めます。"
                 "受け手は、画面の「目安」の距離あたりに立って、飛んできたシャトルを取ってください。")
    plog = start_practice_log(args, session)
    events = EventFanout()
    controller.on_event = events
    if plog is not None:
        events.add(plog.event)
    imu_sync = swing_mon = rally = coach = form = planner = None
    swing_dps = collections.deque(maxlen=500)
    user = UserReset()
    console = ConsoleInput()
    voice = voice_log = gemini_log = None
    voice_control = VoiceControl(launcher, controller)
    last_voice_result = None

    camera_worker = None
    camera_note = None
    layout = WindowLayout("auto_main", use_saved=not args.reset_windows)
    exit_code = 0
    try:
        try:
            if args.no_camera:
                camera_note = "使わない(--no-camera。2:ドライブで回す、A/D:左右、1:発射)"
                log.info("カメラなしで起動します。録画・自動狙い・自動発射は使えません。")
            else:
                camera_worker = manual.build_camera(args, on_raw_frame=video.write if video is not None else None)
        except Exception as e:
            if not isinstance(e, CameraError):
                e = f"{type(e).__name__}: {e}"
            camera_note = f"起動できませんでした: {e}"
            log.error("カメラを起動できませんでした: %s(自動で狙えません。手動の操作はできます)", e)
        launcher.start()
        if camera_worker is not None:
            camera_worker.start()
            manual.open_camera_window(layout)
            camera_worker.form_hand = args.hand
            camera_worker.form_enabled = not args.no_form
            if not args.no_form:
                form = FormTracker(camera_worker.form_frames)
        if not args.no_rally:
            if camera_worker is not None:
                rally = RallyJudge(camera_worker.shuttle_track, camera_worker.person_track, camera_worker.width)
            else:
                rally = RallyJudge(lambda a, b: [], lambda a, b: [], 1.0)
            events.add(rally.on_event)
        if args.voice:
            voice, voice_log, gemini_log = start_voice(args, session)
            if voice is not None:
                imu_sync = ImuSync()    # IMU は音声と同じ受信(UDP 5001)で届く
                if not args.no_swing:
                    swing_mon = SwingMonitor(imu_sync.buffer)
                    events.add(swing_mon.on_event)
                    if rally is not None and not args.no_sound:
                        ring = SoundRing()
                        rally.sound = SoundJudge(ring, plog.dir if plog is not None else None,
                                                 load_examples(args.practice_dir))
                        voice.pipeline.sound_listener = ring.feed
                        log.info("打球音: %s。スイングの前後約 1 秒の音を、この PC にだけ残します(--no-sound で切る)。",
                                 rally.sound.check.describe())
                if not args.no_coach and voice.uses_gemini:
                    coach = Coach()
                    events.add(lambda kind, shot_id, text, t: coach.on_fire(t) if kind == "発射" else None)
        if not args.no_menu:
            planner = MenuPlanner(voice if voice is not None and voice.uses_gemini else None,
                                  make_summary_fn(controller, lambda: rally, swing_dps, lambda: form, user.is_current),
                                  menu_arcs_for(controller),
                                  record=(lambda k, t: plog.event(k, None, t)) if plog is not None else None)
        console.start()
        print(HELP_TEXT, flush=True)
        screen = AutoScreen()
        layout.open(config.WINDOW_NAME, config.WINDOW_POSITION, (AutoScreen.WIDTH, AutoScreen.BAR + AutoScreen.HEIGHT))
        cv2.setMouseCallback(config.WINDOW_NAME, screen.on_mouse)
        gemini_window = GeminiLiveWindow(layout=layout)
        while True:
            camera_status = camera_worker.status() if camera_worker is not None else camera_note
            person = camera_status.person if camera_worker is not None else None
            screen.auto = controller.tick(person)
            for line in console.lines():
                controller.handle_line(line)
            if voice is not None:
                voice_control.observe(launcher.status())
                for item in voice.poll():
                    if item.whisper is not None:
                        voice_log.write(item.whisper)
                        last_voice_result = item.whisper
                        handle_rally_voice(rally, item, voice, plog)
                    if item.menu_call is not None:
                        handle_menu_call(planner, controller, voice, item.menu_call, time.monotonic())
                    if item.summary_call is not None:
                        if planner is not None:
                            planner.on_summary_call(item.summary_call, time.monotonic())
                            log.info("アドバイス: %s", planner.note)
                        else:
                            voice.answer_tool(item.summary_call, False, "練習の集計は使っていません(--no-menu)")
                    if item.command is not None:
                        action = voice_control.handle(item.command, camera_ok=camera_worker is not None)
                        voice.report(item.command, action)
                        if action is not None and plog is not None:
                            plog.event("声の操作", None,
                                       f"{item.command.source}「{item.command.text}」→ "
                                       f"{'受け付けた' if action.accepted else '受け付けなかった'}: {action.detail}")
                for sample in voice.pipeline.imu_samples():
                    if imu_sync is None:
                        continue
                    try:
                        item = imu_sync.add(sample)
                        if plog is not None:
                            plog.imu(item)
                    except Exception as e:      # 時刻合わせの不具合で、発射機の操作を止めない
                        log.error("IMU の時刻合わせでエラー(%s: %s)。IMU を使うのをやめます。", type(e).__name__, e)
                        imu_sync = swing_mon = None
                if swing_mon is not None:
                    try:
                        swing_mon.detector.beginner = controller.beginner is True
                        swings, matches = swing_mon.update(time.monotonic())
                        if plog is not None:
                            for ev in swings:
                                plog.event("スイング", None, ev.describe(), ev.peak_t)
                            for m in matches:
                                plog.event("発射とスイング", m.shot_id, m.describe(), m.fire_t)
                        if form is not None:
                            for ev in swings:
                                form.add_swing(ev)
                            for m in matches:
                                form.add_match(m)
                        for m in matches:
                            if m.swing is not None and user.is_current(m.shot_id):
                                swing_dps.append(m.swing.peak_gyro_dps)
                            log.info("%s", m.describe())
                            if rally is not None:
                                rally.add_match(m, time.monotonic())
                    except Exception as e:      # スイングの検出の不具合で、発射機の操作を止めない
                        log.error("スイングの検出でエラー(%s: %s)。スイングの検出をやめます。", type(e).__name__, e)
                        swing_mon = None
                for _ in voice.pipeline.button_commands():
                    pass    # ボタンは操作に使わない方針(受信のログにだけ出る)
                screen.voice_lines = voice_screen_lines(voice.pipeline.status(), voice_control, last_voice_result,
                                                        voice.status())
                screen.voice_lines.append(imu_screen_line(
                    imu_sync.status(time.monotonic()) if imu_sync is not None else None))
                screen.voice_lines.append(swing_screen_line(swing_mon, time.monotonic()))
                screen.voice_lines.append(rally_screen_line(rally))
                if rally is not None and rally.sound is not None:
                    screen.voice_lines.append((rally.sound.screen_text(),
                                               GRAY if rally.sound.error else GREEN if rally.sound.check.usable else
                                               YELLOW if not rally.sound.check.enough else GRAY))
                screen.voice_lines.append(coach_screen_line(coach))
                screen.voice_lines.append(form_screen_line(form, rally))
            if planner is not None:
                try:
                    planner.allowed_arcs = menu_arcs_for(controller)    # モードを切り替えたら、提案もそれに合わせる
                    step_menu(planner, controller, time.monotonic(), plog)
                    screen.menu_lines = [(t, YELLOW) for t in planner.screen_lines(time.monotonic())]
                except Exception as e:      # メニューの不具合:安全側に倒して自動発射を切り、メニューだけをやめる
                    log.error("練習メニューでエラー(%s: %s)。自動発射をオフにして、メニューをやめます。", type(e).__name__, e)
                    controller.disable("練習メニューの不具合")
                    controller.menu_interval_sec = None
                    planner = None
                    screen.menu_lines = []
            if form is not None:
                try:
                    for summary in form.poll(time.monotonic()):
                        sid = form.shot_of(summary)
                        log.info("フォーム(目安)%s: %s", "" if sid is None else f" #{sid}", summary.describe())
                        if plog is not None:
                            plog.form(sid, summary)
                except Exception as e:      # フォームの不具合で、発射機の操作を止めない
                    log.error("フォームの評価でエラー(%s: %s)。フォームの評価をやめます。", type(e).__name__, e)
                    form = None
            if rally is not None:
                try:
                    for r in rally.poll(time.monotonic()):
                        log.info("打ち返せたか(自動): %s。%s", r.describe(), r.evidence.describe())
                        if coach is not None and user.is_current(r.shot_id):
                            coach.on_rally(r.result, time.monotonic())
                        if plog is not None:
                            plog.rally(r.shot_id, r.result, SOURCE_AUTO, r.reason, r.evidence)
                            plog.event("打ち返し判定", r.shot_id, f"自動: {r.label}({r.reason})")
                except Exception as e:      # 判定の不具合で、発射機の操作を止めない
                    log.error("打ち返せたかの判定でエラー(%s: %s)。判定をやめます。", type(e).__name__, e)
                    rally = None
            screen.racket_text, screen.racket_enabled = racket_screen_state(voice)
            screen.user_number, screen.user_after_shot = user.number, user.after_shot
            screen.user_armed = user.armed(time.monotonic())
            screen.gemini_text, screen.gemini_state = gemini_screen_state(
                voice.status() if voice is not None else None)
            cv2.imshow(config.WINDOW_NAME, screen.render(launcher.status(), camera_status, recent.items(), args.mock))
            if camera_worker is not None:
                frame = camera_worker.latest_frame()
                cv2.imshow(config.CAMERA_WINDOW_NAME,
                           draw_auto_overlay(frame, screen.auto) if frame is not None else manual.WAITING_FRAME)
            try:
                gemini_window.update(gemini_window_view(args, voice))
            except Exception as e:      # 状態ウィンドウの不具合で、発射機の操作を止めない(update の中でも止める)
                log.error("Gemini Live の状態ウィンドウでエラー: %s", e)
                gemini_window.enabled = False
            key = cv2.waitKey(config.UI_REFRESH_MS)
            layout.track()
            if coach is not None and voice is not None:
                try:
                    step_coach(coach, voice, controller, launcher.status(), time.monotonic(), plog)
                except Exception as e:      # 声かけの不具合で、発射機の操作・会話を止めない
                    log.error("声かけでエラー(%s: %s)。声かけをやめます。", type(e).__name__, e)
                    coach = None
            clicked, screen.user_clicked = screen.user_clicked, False
            if handle_user_key(user, key, clicked, time.monotonic()):
                switch_user(user, controller, time.monotonic(), rally, coach, form, planner, swing_mon, swing_dps,
                            voice, plog)
                last_voice_result = None
                voice_control.history.clear()
            clicked, screen.racket_clicked = screen.racket_clicked, False
            if handle_racket_key(voice, key, clicked) and not clicked:
                continue
            if handle_menu_key(planner, controller, key, time.monotonic()):
                continue
            if handle_rally_key(rally, key, plog):
                continue
            if handle_auto_key(controller, launcher, key) == manual.QUIT:
                break
            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                log.info("操作画面が閉じられたので終了します。")
                break
            if camera_worker is not None and cv2.getWindowProperty(config.CAMERA_WINDOW_NAME,
                                                                   cv2.WND_PROP_VISIBLE) < 1:
                log.info("カメラの画面が閉じられたので終了します。")
                break
    except KeyboardInterrupt:
        log.info("Ctrl+C が押されたので終了します。")
    except ConnectionError as e:
        log.error("発射機に接続できなかったので終了します: %s", e)
        exit_code = 1
    except Exception:
        log.exception("エラーで終了します。")
        exit_code = 1
    finally:
        if voice is not None:
            try:
                voice.stop()
                for result in voice.pipeline.results():
                    voice_log.write(result)
                voice_log.close()
                if gemini_log is not None:
                    gemini_log.close()
            except Exception as e:
                log.error("音声の終了処理でエラー: %s", e)
        controller.disable("終了するため")
        try:
            controller.finish()
        except Exception as e:
            log.error("自動判定の終了処理でエラー: %s", e)
        launcher.shutdown()
        if camera_worker is not None:
            try:
                camera_worker.stop()
            except Exception as e:
                log.error("カメラの終了処理でエラー: %s", e)
        if video is not None:
            try:
                video.close()
            except Exception as e:
                log.error("録画の終了処理でエラー: %s", e)
        if plog is not None:
            try:
                plog.close()
                log.info("練習の記録: IMU %d 個、出来事 %d 件(%s)", plog.imu_count, plog.event_count, plog.dir)
            except Exception as e:
                log.error("練習の記録の終了処理でエラー: %s", e)
        layout.save()
        cv2.destroyAllWindows()
        n = len(shot_log.session_shots())
        if n:
            log.info("このセッションの発射: %d 回(記録: %s)", n, shot_log.path)
            log.info("記録を共有するには: git add integration/shots → git status で shots_*.csv だけか確認 → commit → push")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
