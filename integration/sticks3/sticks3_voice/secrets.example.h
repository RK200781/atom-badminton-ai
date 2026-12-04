// StickS3 音声テスト版の接続設定の見本。
// このファイルを同じフォルダに secrets.h という名前でコピーし、値を書き換える。
// secrets.h は Git に入れない(.gitignore で除外してある)。

#pragma once

// PC と StickS3 だけの専用ネットワーク(2.4GHz)
#define WIFI_SSID      "your-ssid"
#define WIFI_PASSWORD  "your-password"

// 接続先の PC(固定 IP)と、voice_test.py の --port(既定 5005)
#define PC_IP          "192.168.10.2"
#define PC_PORT        5005

// StickS3 自身の IP を固定するなら 1(0 なら DHCP)
#define USE_STATIC_IP  1
#define STICK_IP       "192.168.10.20"
#define GATEWAY_IP     "192.168.10.1"
#define SUBNET_MASK    "255.255.255.0"
