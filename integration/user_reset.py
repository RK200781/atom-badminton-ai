# -*- coding: utf-8 -*-
"""利用者の切り替え(U キー・画面の「次の人へ」ボタン)。

    user = UserReset()
    if user.press(now): ...     # 1 回目は確認待ち、USER_RESET_CONFIRM_SEC 秒以内の 2 回目で True(押し間違い対策)
    user.begin(last_shot_id)    # 次の人にする。この番号までの発射は前の人のもの
    user.is_current(shot_id)    # 今の人の発射か(前の人の最後の球の判定は、切り替えの後に届くことがある)

保存した記録(practice_logs/、shots/、録画)と、発射機の狙いの学習には触らない。時刻は引数で渡す。
"""

from typing import Optional

import config


class UserReset:
    def __init__(self, confirm_sec: float = config.USER_RESET_CONFIRM_SEC):
        self.confirm_sec = confirm_sec
        self.number = 1             # 起動してから何人目か
        self.after_shot = 0         # この番号までの発射は、前の人のもの(発射番号は 1 から)
        self._armed_t: Optional[float] = None

    def armed(self, now: float) -> bool:
        return self._armed_t is not None and now - self._armed_t <= self.confirm_sec

    def press(self, now: float) -> bool:
        if self.armed(now):
            self._armed_t = None
            return True
        self._armed_t = now
        return False

    def begin(self, last_shot_id: int) -> None:
        self.number += 1
        self.after_shot = last_shot_id
        self._armed_t = None

    def is_current(self, shot_id: int) -> bool:
        return shot_id > self.after_shot
