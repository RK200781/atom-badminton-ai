// StickS3 音声テスト版:マイクの音を Wi-Fi(TCP)で PC に送る。
//
//   音声:16kHz・16bit・モノラルの PCM を 20ms(320 サンプル)ごとに 1 パケットで送る。
//   形式(リトルエンディアン):種類 1 バイト(音声 = 1)/長さ 2 バイト/起動からのミリ秒 4 バイト/データ本体
//   (PC 側の integration/voice/protocol.py と同じ。2 以降の種類は将来の IMU など用)
//
//   StickS3 が PC に接続しにいく(PC はサーバーとして待つ)。Wi-Fi や TCP が切れたら自動でつなぎ直す。
//   画面には Wi-Fi・PC との接続・電池・マイクの音量を出す。
//
// 接続先は secrets.h に書く(secrets.example.h をコピーして作る。Git には入れない)。
// 書き込み方は integration/README.md の「音声テスト版」を参照。

#include <M5Unified.h>
#include <WiFi.h>

#include "secrets.h"

// ============================================================
// 設定
// ============================================================

static constexpr uint32_t SAMPLE_RATE = 16000;
static constexpr size_t CHUNK_SAMPLES = 320;          // 20ms
static constexpr uint8_t PACKET_TYPE_AUDIO = 1;

// マイクの音量(ゲイン)。M5Unified の magnification(大きいほど大きく録れる)。
// PC の画面の音量メーターを見て、普通に話して -30〜-15 dBFS くらいになるように合わせる。
// 打球音で割れる(0 dBFS に張り付く)なら下げる。
static constexpr uint8_t MIC_MAGNIFICATION = 16;
static constexpr uint8_t MIC_NOISE_FILTER = 0;        // 0〜255。大きいほどなめらか(高い音が弱くなる)

static constexpr uint32_t WIFI_RETRY_MS = 3000;       // Wi-Fi をつなぎ直す間隔
static constexpr uint32_t TCP_RETRY_MS = 1000;        // PC への接続をやり直す間隔
static constexpr uint32_t TCP_CONNECT_TIMEOUT_MS = 500;
static constexpr uint32_t DISPLAY_INTERVAL_MS = 200;  // 画面の更新間隔

// ============================================================

static constexpr size_t NUM_BUFFERS = 4;
static int16_t rec_buf[NUM_BUFFERS][CHUNK_SAMPLES];
static uint8_t packet[7 + CHUNK_SAMPLES * 2];

static WiFiClient client;
static M5Canvas canvas(&M5.Display);

static size_t rec_index = 0;
static uint32_t rec_count = 0;
static uint32_t last_wifi_try = 0;
static uint32_t last_tcp_try = 0;
static uint32_t last_display = 0;
static uint32_t sent_packets = 0;
static uint32_t connect_count = 0;
static float level_dbfs = -120.0f;
static float peak_dbfs = -120.0f;

static void put_u16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
static void put_u32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (v >> (8 * i)) & 0xFF; }

static float chunk_dbfs(const int16_t* s, size_t n) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) sum += (double)s[i] * s[i];
  double rms = sqrt(sum / n);
  if (rms < 1e-6) return -120.0f;
  float db = 20.0f * log10f((float)(rms / 32768.0));
  return db < -120.0f ? -120.0f : db;
}

static void setup_wifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);              // 省電力モードを切る(遅延を減らす)
  WiFi.setAutoReconnect(true);
#if USE_STATIC_IP
  IPAddress ip, gw, mask;
  ip.fromString(STICK_IP);
  gw.fromString(GATEWAY_IP);
  mask.fromString(SUBNET_MASK);
  WiFi.config(ip, gw, mask);
#endif
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  last_wifi_try = millis();
}

static void keep_connected() {
  uint32_t now = millis();
  if (WiFi.status() != WL_CONNECTED) {
    if (client.connected()) client.stop();
    if (now - last_wifi_try > WIFI_RETRY_MS) {
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      last_wifi_try = now;
    }
    return;
  }
  if (!client.connected() && now - last_tcp_try > TCP_RETRY_MS) {
    last_tcp_try = now;
    client.stop();
    if (client.connect(PC_IP, PC_PORT, TCP_CONNECT_TIMEOUT_MS)) {
      client.setNoDelay(true);       // 小さなパケットもすぐ送る
      connect_count++;
    }
  }
}

static void send_audio(const int16_t* samples, uint32_t stamp_ms) {
  if (!client.connected()) return;
  packet[0] = PACKET_TYPE_AUDIO;
  put_u16(packet + 1, CHUNK_SAMPLES * 2);
  put_u32(packet + 3, stamp_ms);
  for (size_t i = 0; i < CHUNK_SAMPLES; i++) put_u16(packet + 7 + i * 2, (uint16_t)samples[i]);
  size_t n = client.write(packet, sizeof(packet));
  if (n != sizeof(packet)) {
    client.stop();                   // 送れなければ切って、つなぎ直す
  } else {
    sent_packets++;
  }
}

static void draw_screen() {
  canvas.fillSprite(TFT_BLACK);
  canvas.setFont(&fonts::lgfxJapanGothic_16);
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(4, 2);
  canvas.print("音声テスト版");

  bool wifi = WiFi.status() == WL_CONNECTED;
  canvas.setCursor(4, 24);
  canvas.setTextColor(wifi ? TFT_GREEN : TFT_YELLOW);
  if (wifi) {
    canvas.printf("Wi-Fi: 接続 %s", WiFi.localIP().toString().c_str());
  } else {
    canvas.print("Wi-Fi: 接続中…");
  }

  bool pc = client.connected();
  canvas.setCursor(4, 44);
  canvas.setTextColor(pc ? TFT_GREEN : TFT_YELLOW);
  canvas.printf(pc ? "PC: 接続(%lu回目)" : "PC: 待っています", (unsigned long)connect_count);

  int bat = M5.Power.getBatteryLevel();
  canvas.setCursor(4, 64);
  canvas.setTextColor(bat >= 0 && bat < 20 ? TFT_RED : TFT_WHITE);
  if (bat >= 0) {
    canvas.printf("電池: %d%%%s", bat, M5.Power.isCharging() ? " 充電中" : "");
  } else {
    canvas.print("電池: ---");
  }

  // 音量のバー(-80〜0 dBFS)
  int w = canvas.width() - 8;
  int x0 = 4, y0 = 92, h = 16;
  auto to_x = [&](float db) {
    float t = (db + 80.0f) / 80.0f;
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return x0 + (int)(t * w);
  };
  canvas.drawRect(x0, y0, w, h, TFT_DARKGREY);
  canvas.fillRect(x0 + 1, y0 + 1, to_x(level_dbfs) - x0, h - 2, level_dbfs > -35 ? TFT_GREEN : TFT_DARKGREEN);
  canvas.drawFastVLine(to_x(peak_dbfs), y0, h, TFT_WHITE);
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(4, 112);
  canvas.printf("音量 %.0f dBFS", level_dbfs);
  canvas.pushSprite(0, 0);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.setRotation(1);
  M5.Display.setBrightness(80);
  canvas.createSprite(M5.Display.width(), M5.Display.height());

  // スピーカーとマイクは同じコーデック(ES8311)を使うので、スピーカーを止めてからマイクを使う
  M5.Speaker.end();
  auto mic_cfg = M5.Mic.config();
  mic_cfg.sample_rate = SAMPLE_RATE;
  mic_cfg.magnification = MIC_MAGNIFICATION;
  mic_cfg.noise_filter_level = MIC_NOISE_FILTER;
  M5.Mic.config(mic_cfg);
  M5.Mic.begin();

  setup_wifi();
  draw_screen();
}

void loop() {
  M5.update();
  keep_connected();

  // マイクは裏で録り続けている。record() は録音の予約で、予約がいっぱいなら前の録音が終わるまで待つ。
  // バッファを順に回し、2 つ前に予約したもの(もう録り終わっている)を送る。
  if (M5.Mic.record(rec_buf[rec_index], CHUNK_SAMPLES, SAMPLE_RATE)) {
    if (rec_count >= 2) {
      const int16_t* done = rec_buf[(rec_index + NUM_BUFFERS - 2) % NUM_BUFFERS];
      level_dbfs = chunk_dbfs(done, CHUNK_SAMPLES);
      peak_dbfs = level_dbfs > peak_dbfs ? level_dbfs : peak_dbfs - 0.5f;
      send_audio(done, millis());
    }
    rec_index = (rec_index + 1) % NUM_BUFFERS;
    rec_count++;
  }

  uint32_t now = millis();
  if (now - last_display > DISPLAY_INTERVAL_MS) {
    last_display = now;
    draw_screen();
  }
}
