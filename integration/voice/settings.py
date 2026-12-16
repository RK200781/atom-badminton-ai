# -*- coding: utf-8 -*-
"""音声テスト版(voice/)の設定値。

発射機の設定(integration/config.py)とは分けてある。
音量の値は dBFS(16bit の最大値を 0 とした dB。無音ほど小さい負の値)。
"""

from pathlib import Path

# ============================================================
# 受信の方式
# ============================================================

# "udp" = 今の StickS3 のファームウェア(IMU と音声を UDP で送る。PC の IP は StickS3 側で設定する)
# "tcp" = integration/sticks3/sticks3_voice/sticks3_voice.ino(別のファームウェアを使う場合)
PROTOCOL = "udp"

# ============================================================
# 受信(StickS3 → PC、UDP。今のファームウェア)
# ============================================================

UDP_LISTEN_HOST = "0.0.0.0"
UDP_AUDIO_PORT = 5004       # 音声(見出し 18 バイト + PCM 320 サンプル)
UDP_IMU_PORT = 5001         # IMU の行(100 回/秒)と、ボタンのコマンドの行
DEVICE_ID = "RACKET2"       # 受け付ける装置ID。ほかの装置ID のパケットは数えるだけで捨てる
UDP_RCVBUF_BYTES = 1024 * 1024
UDP_AUDIO_SAMPLES = 320     # 1 パケットのサンプル数(20ms)。これ以外は捨てる

# 最後のパケットからこの秒数以内なら「受信中」。届かなくなったら、区切り中の発話を捨てる
UDP_ALIVE_SEC = 1.0
# 連番が飛んだとき、この秒数分までは無音で埋める。それより大きく飛んだら、区切り中の発話を捨てて新しく始める
UDP_FILL_MAX_SEC = 0.5
# 連番がこのパケット数より大きく戻ったら、StickS3 の再起動とみなして受け付け直す(それ以下なら順番違い・重複として捨てる)
UDP_RESTART_BACK_PACKETS = 50

# pipeline から取り出せる IMU とボタンのコマンドの数(取り出さなければ古いものから消える)
IMU_QUEUE_MAX = 2000
BUTTON_QUEUE_MAX = 100

# ============================================================
# 受信(StickS3 → PC、TCP。sticks3_voice.ino を使う場合)
# ============================================================

LISTEN_HOST = "0.0.0.0"     # すべてのネットワークで待つ(StickS3 専用ネットワークの IP だけにしたいなら、その IP)
LISTEN_PORT = 5005          # StickS3 の secrets.h の PC_PORT と同じにする

# この秒数データが届かなければ、接続が切れたとみなして切断する(StickS3 は自動でつなぎ直す)
RECV_IDLE_TIMEOUT_SEC = 3.0

# ============================================================
# 音声の形式(StickS3 のファームウェアと同じ)
# ============================================================

SAMPLE_RATE = 16000         # 16kHz・16bit・モノラル

# パケットの種類(1 バイト)。2 以降は将来用(IMU など)
PACKET_TYPE_AUDIO = 1

# ============================================================
# 発話の区切り(segmenter.py)
# ============================================================

SEG_FRAME_SEC = 0.02            # この長さごとに音量を測る
SEG_START_DBFS = -35.0          # これ以上の音量で発話が始まったとみなす
SEG_CONTINUE_DBFS = -41.0       # 発話中は、これ以上なら「まだ話している」とみなす(語尾が小さくなっても切れないように)
SEG_END_SILENCE_SEC = 0.8       # この時間静かになったら発話の終わり
SEG_MIN_SPEECH_SEC = 0.4        # 発話の長さがこれ未満なら捨てる(打球音や物音)
SEG_MAX_SEC = 15.0              # これより長くなったら、そこで区切る
SEG_PREROLL_SEC = 0.3           # 話し始めの直前のこの時間も含める(言葉の頭が切れないように)
SEG_TAIL_SEC = 0.2              # 最後に音があった後、この時間も含める

# ============================================================
# 文字起こし(transcriber.py、faster-whisper)
# ============================================================

WHISPER_MODEL = "large-v3-turbo"    # 比較用に "small"、"medium" なども指定できる
WHISPER_DEVICE = "auto"             # "auto"(CUDA が使えれば GPU)/"cuda"/"cpu"
WHISPER_COMPUTE_TYPE = {"cuda": "float16", "cpu": "int8"}
WHISPER_LANGUAGE = "ja"
WHISPER_BEAM_SIZE = 5
# 自信のない結果のとき、温度を上げてやり直すか(faster-whisper の既定は やり直す)。
# やり直すと、雑音の多い発話で文字起こしが数倍遅くなることがある。voice_eval.py --no-fallback で比べる。
WHISPER_TEMPERATURE_FALLBACK = True
# 言葉のヒント(initial_prompt)。例 "スタート、ストップ"。認識率は上がるかもしれないが、
# 言っていない言葉が出る誤反応も増えるかもしれないので、既定はオフ(空)。voice_eval.py で比べる。
WHISPER_HINT = ""

# 発話のキューに溜められる数。文字起こしが追いつかずこれを超えたら、古い発話から捨てる
UTTERANCE_QUEUE_MAX = 8

# 無音・雑音から Whisper が作りがちな文。これを含む文は捨てる(ただしストップと判定された文は捨てない)
HALLUCINATION_PHRASES = (
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご清聴ありがとうございました",
    "チャンネル登録",
    "高評価",
    "字幕",
    "最後までご覧",
    "次の動画",
    "次回の動画",
    "おやすみなさい",
)

# ============================================================
# コマンドの判定(commands.py)
# ============================================================

# スタート:発話全体がほぼこの言葉だけのとき(1〜2 回続けて言った場合も可)
START_WORDS = ("スタート", "start")
START_MAX_REPEAT = 2
# ストップ:発話のどこかに含まれていればよい(安全のため緩く判定する)
STOP_WORDS = ("ストップ", "止まれ", "とまれ", "止めて", "とめて", "停止", "やめて", "stop")

# ============================================================
# Gemini(キーの準備と voice_test.py --check-gemini。Gemini Live は下の「Gemini Live」)
# ============================================================

# API キーは リポジトリ直下の .env の GEMINI_API_KEY から読む。無ければ環境変数 GEMINI_API_KEY。
# **キーをこのファイルやコードに書かない。**
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"     # .env の GEMINI_MODEL が空のとき(mic_IMU.ipynb と同じ)
GEMINI_CHECK_PROMPT = "接続の確認です。「OK」とだけ返してください。"

# ============================================================
# Gemini Live(auto_main.py --voice。声の会話の基本。voice/live.py)
# ============================================================

# 方針(2026-12-09):基本は Gemini Live。「ストップ」は Whisper が常に聞く。
# 回線が悪いときは Whisper で「スタート」「ストップ」だけ使える(安全策。会話の代わりはしない)。
# 切り替わったとき・戻ったときは VOICEVOX で知らせる。
GEMINI_LIVE_DEFAULT_MODEL = "gemini-4-live"     # .env の GEMINI_LIVE_MODEL が空のとき
GEMINI_LIVE_LANGUAGE = "ja-JP"                  # 返事の声の言語。空なら送らない(接続でエラーになるときは空にする)
GEMINI_LIVE_VOICE = ""                          # 声の名前(例 "Kore")。空なら既定の声
GEMINI_LIVE_SYSTEM_PROMPT = (
    "あなたはバドミントンのシャトル発射機の音声アシスタントです。相手は練習中の選手です。"
    "日本語で、短く(1〜2文で)答えてください。"
    "選手が発射を始めてほしいと言ったら start_launcher を、止めてほしいと言ったら stop_launcher を呼んでください。"
    "止める指示は少しでもそう聞こえたらすぐに呼んでください。始める指示ははっきり言われたときだけ呼んでください。"
    "関数の結果に受け付けなかった理由があれば、それを短く伝えてください。"
    "返事の中では「スタート」「ストップ」という言葉を使わず、「始めます」「止めました」のように言ってください"
    "(あなたの声をマイクが拾って、別の仕組みが命令と取り違えないようにするためです)。"
    "プレー中の打球音や息づかいには返事をしないでください。"
    # 段階4:声かけ(装置からの知らせ)
    "「[システム通知]」で始まる文は、選手の言葉ではなく装置からの知らせです。そのまま読み上げず、選手への声かけに直してください。"
    "結果への声かけは 1 文、15 文字くらいまでにしてください。打ち返せたら褒め、空振りなら責めずに励ましてください。"
    "毎回、言い方を変えてください。"
    "知らせに書かれていないこと(フォームの良し悪し、球の速さなど)を、見たように言わないでください。"
    "「[システム通知]」をきっかけに start_launcher を呼ばないでください。"
    "シャトルの補充の知らせなら、補充をお願いしてください。"
    "相手には運動に自信がない人や高齢の人もいます。子ども扱いせず、丁寧に話してください。"
)
# 段階4:装置からの知らせの頭に付ける文字(GEMINI_LIVE_SYSTEM_PROMPT と合わせる)
NOTICE_PREFIX = "[システム通知]"
# 装置からの知らせを送る方法(gemini-4-live のドキュメントで確認、2026-12-16):
#   "client_content" = send_client_content(role=user、turn_complete=True)。順番どおりに会話に入る。
#   "realtime"       = send_realtime_input(text=...)。速いが順番は保証されない
GEMINI_NOTICE_METHOD = "client_content"
# Gemini の start_launcher は、Gemini がこの秒数以内に選手の声を聞き取っていて(文字起こし)、
# 装置からの知らせへの返事の途中でないときだけ受け付ける(**仮の値**)
GEMINI_START_HEARD_SEC = 5.0
GEMINI_LIVE_SEND_MAX_PACKETS = 5        # 一度に送る音声のパケット数(20ms × 5 = 100ms)
GEMINI_LIVE_AUDIO_QUEUE_MAX = 50        # 送る前に溜められるパケット数(約 1 秒。超えたら古いものから捨てる)
GEMINI_LIVE_RETRY_SEC = (1.0, 2.0, 5.0, 10.0)   # つなぎ直すまでの待ち時間(失敗が続くほど長く。最後の値を繰り返す)
GEMINI_LIVE_CONNECT_TIMEOUT_SEC = 10.0
# StickS3 の音声がこの秒数届かなければ、Gemini Live との接続を自分から切って待つ(**仮の値**)。
# Gemini は何も届かないと約 120 秒で(予告なしに)切ってくるので、それより短くする。
GEMINI_LIVE_IDLE_SEC = 60.0
# 待っている間、この秒数以内に音声が届いていれば、つなぎ直す
GEMINI_LIVE_RESUME_SEC = 2.0
# Gemini の start_launcher を受け付けるのは、StickS3 のマイクで声(区切りの音量以上)が見つかり、
# それが PC のスピーカーが鳴り終わってからこの秒数より後のときだけ(**仮の値**)。
# スピーカーの声(Gemini 自身の声)をマイクが拾ったのを、選手の声と取り違えないように。
# 声からの遅れの上限は config.VOICE_START_MAX_LATENCY_SEC(Whisper のスタートと同じ)。
GEMINI_START_ECHO_MARGIN_SEC = 0.3
GEMINI_OUTPUT_RATE = 24000              # Gemini の返事の音声(16bit・モノラル)

# ============================================================
# Gemini Live → 安全策(Whisper)への切り替え(voice/link.py)
# ============================================================

# **仮の値**(実測してから決める。GitHub issue #5)
# 話し終わってから、この秒数 Gemini から何も来なければ(聞き取りの文字起こしも返事もなし)回線が悪いとみなす。
# 接続が切れた・エラーのときは待たずに切り替える。
LINK_NO_REPLY_SEC = 10.0
# 安全策になった後、この秒数つながり続けたら Gemini Live に戻す(切れたり戻ったりを繰り返して、知らせがうるさくならないように)
LINK_RECOVER_STABLE_SEC = 10.0
# 返事を待つのは、Whisper がこの文字数以上の文を聞き取ったときだけ(物音を「話した」と数えないように)
LINK_MIN_TEXT_CHARS = 2

# ============================================================
# VOICEVOX(安全策になったときの知らせ。voice/tts.py)
# ============================================================

VOICEVOX_URL = "http://127.0.0.1:50021"     # VOICEVOX(アプリまたはエンジン)を起動しておく
VOICEVOX_SPEAKER = 3                        # 話者の番号(3 = ずんだもん ノーマル)
VOICEVOX_TIMEOUT_SEC = 5.0
# 文に「スタート」「ストップ」を入れない(スピーカーの声をマイクが拾って、Whisper が命令と取り違えないように。
# tests/test_voice_live.py で、voice/commands.py の classify() がコマンドと判定しないことを確かめている)
ANNOUNCE_LOST = "接続が切れました。声の操作だけ使えます。"
ANNOUNCE_BACK = "接続が戻りました。"
ANNOUNCE_NO_CONNECT = "ジェミニにつながりません。声の操作だけ使えます。"

# VOICEVOX が使えないとき(起動していない・--no-voicevox)は、代わりに短い通知音を鳴らす(voice/player.py)
ANNOUNCE_BEEPS = {ANNOUNCE_LOST: 2, ANNOUNCE_BACK: 1, ANNOUNCE_NO_CONNECT: 2}     # 鳴らす回数
BEEP_FREQ_HZ = 880.0
BEEP_SEC = 0.15
BEEP_GAP_SEC = 0.12
BEEP_VOLUME = 0.3           # 0〜1

# ============================================================
# スピーカー(Gemini の返事と VOICEVOX の知らせを鳴らす。voice/player.py)
# ============================================================

PLAYBACK_RATE = 24000
PLAYBACK_DEVICE = None      # None = 既定のスピーカー。sounddevice の装置の番号か名前

# ============================================================
# 記録(voice_test.py、voice_eval.py)
# ============================================================

# 認識結果の CSV、ログ、(--save-audio のときの)発話の wav。Git の管理外
LOG_DIR = Path(__file__).resolve().parent.parent / "voice_logs"

# 画面
WINDOW_NAME = "voice test"
UI_REFRESH_MS = 30
HISTORY_SIZE = 10
