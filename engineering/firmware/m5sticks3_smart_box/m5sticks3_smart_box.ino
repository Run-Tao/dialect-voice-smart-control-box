#include <HTTPClient.h>
#include <M5Unified.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <math.h>

// DialectVoice · 方言智居 M5StickS3 多房间无线语音终端固件 (v0.6.0)
//
// 支持「同一局域网 Wi-Fi 无线双向直连（不依赖数据线）」+「USB 串口自动回退」双模运行：
//   - 无线模式：长按 BtnA 用板载 ES8311 麦克风录音，经 Wi-Fi HTTP POST 原始 16kHz PCM 至 PC SenseVoice，
//     同时每 650ms 轻量轮询 PC 全屋状态，Web 与板端实时双向同步（拔掉 USB 线靠内置电池自由手持演示）。
//   - 免烧录配网：插线时在 Web 控制台「Wi-Fi 无线配网」一键下发 WIFI_SET_B64，永久写入 NVS Flash。
//   - 兼容模式：100% 兼容原有 USB CDC 串口协议（CMD / HOME / ROOM / ROOM_OFF / INFO / RESET / MIC_PROBE）。

namespace {

constexpr uint32_t kSerialBaud = 115200;
constexpr size_t kMaxLineLen = 256;
constexpr uint8_t kSeenSeqSlots = 64;
constexpr const char *kFirmwareVersion = "0.6.0";
constexpr uint32_t kHoldRecordMs = 260;
constexpr uint32_t kToastDurationMs = 1800;
constexpr uint32_t kIdleTipDelayMs = 20000;
constexpr uint32_t kIdleTipIntervalMs = 7000;
constexpr uint32_t kIdleOverviewMs = 35000;
constexpr uint32_t kWifiPollIntervalMs = 650;
constexpr uint32_t kWifiRetryPollMs = 2500;
constexpr uint32_t kWifiReconnectMs = 12000;

constexpr uint32_t kMicSampleRate = 16000;
constexpr size_t kMicChunkSamples = 512;      // 32 ms / 块
constexpr size_t kMicMaxSeconds = 6;
constexpr size_t kMicMaxSamples = kMicSampleRate * kMicMaxSeconds;
constexpr size_t kMicMinSamples = 3200;       // 0.2 s 下限
constexpr int kWaveBars = 16;

constexpr int kNumRooms = 5;
constexpr int kNumDevices = 6;

enum RoomId : int {
  kRoomLiving = 0,
  kRoomBedroom = 1,
  kRoomKitchen = 2,
  kRoomBathroom = 3,
  kRoomStudy = 4,
};

enum DeviceId : int {
  kDevLight = 0,
  kDevAc = 1,
  kDevCurtain = 2,
  kDevTv = 3,
  kDevFan = 4,
  kDevSocket = 5,
};

const char *kRoomKeys[kNumRooms] = {
    "living_room", "bedroom", "kitchen", "bathroom", "study"};
const char *kRoomNames[kNumRooms] = {"客厅", "卧室", "厨房", "浴室", "书房"};

const char *kDevNames[kNumDevices] = {"灯", "空调", "窗帘", "电视", "风扇", "插座"};
const char *kDevShort[kNumDevices] = {"灯", "冷", "帘", "视", "风", "插"};

struct RoomState {
  bool light_on = false;
  int light_brightness = 60;
  bool ac_on = false;
  int ac_temp = 26;
  bool curtain_open = false;
  bool tv_on = false;
  int tv_channel = 1;
  int tv_volume = 20;
  bool fan_on = false;
  int fan_speed = 1;
  bool socket_on = false;
};

struct SeenSequences {
  uint32_t values[kSeenSeqSlots] = {};
  uint8_t count = 0;
  uint8_t next = 0;
};

RoomState rooms[kNumRooms];
SeenSequences seen_sequences;
M5Canvas canvas(&M5.Display);
bool use_sprite = false;

String line_buffer;
int current_room = kRoomLiving;
int highlight_room = -1;
int highlight_dev = -1;
bool overview_mode = false;
bool speaker_muted = false;
uint32_t cmd_count = 0;
String footer_text = "方言智居 · 等待指令";
uint16_t footer_color = TFT_CYAN;
String toast_title = "";
String toast_body = "";
uint16_t toast_accent = TFT_CYAN;
uint32_t toast_until_ms = 0;

int16_t *mic_pcm = nullptr;
size_t mic_capacity = 0;
size_t mic_samples = 0;
bool mic_recording = false;
bool mic_uploading = false;
uint32_t mic_seq = 0;
uint32_t mic_started_ms = 0;
uint8_t mic_bars[kWaveBars] = {};
uint32_t last_activity_ms = 0;
uint32_t last_idle_tip_ms = 0;
uint8_t idle_tip_idx = 0;

Preferences wifi_prefs;
String wifi_ssid = "";
String wifi_pass = "";
String server_host = "";
uint16_t server_port = 8000;
bool wifi_configured = false;
bool wifi_server_ok = false;
bool wifi_prev_connected = false;
int32_t wifi_last_rev = -1;
int32_t wifi_last_toast_id = -1;
uint32_t last_wifi_poll_ms = 0;
uint32_t last_wifi_reconnect_ms = 0;

const char *kIdleTips[3] = {
    "长按前键说粤语 · 试试: 返到屋企",
    "试试粤语: 冷气较低两度 / 观影模式",
    "短按前键切房 · 侧键切全屋总览",
};

void markActivity() {
  last_activity_ms = millis();
  last_idle_tip_ms = last_activity_ms;
}

void showToast(const String &title, const String &body, uint16_t accent) {
  toast_title = title;
  toast_body = body;
  toast_accent = accent;
  toast_until_ms = millis() + kToastDurationMs;
}

void clearToast() {
  toast_until_ms = 0;
}

int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

void resetAllRooms() {
  for (int r = 0; r < kNumRooms; ++r) {
    rooms[r] = RoomState{};
  }
  highlight_room = -1;
  highlight_dev = -1;
}

bool isDeviceActive(const RoomState &st, int dev) {
  switch (dev) {
    case kDevLight:   return st.light_on;
    case kDevAc:      return st.ac_on;
    case kDevCurtain: return st.curtain_open;
    case kDevTv:      return st.tv_on;
    case kDevFan:     return st.fan_on;
    case kDevSocket:  return st.socket_on;
    default:          return false;
  }
}

int countRoomActive(int r) {
  int n = 0;
  for (int d = 0; d < kNumDevices; ++d) {
    if (isDeviceActive(rooms[r], d)) {
      ++n;
    }
  }
  return n;
}

int countTotalActive() {
  int n = 0;
  for (int r = 0; r < kNumRooms; ++r) {
    n += countRoomActive(r);
  }
  return n;
}

int parseRoom(const String &s) {
  if (s == "living_room" || s == "客厅" || s == "0") return kRoomLiving;
  if (s == "bedroom" || s == "卧室" || s == "1") return kRoomBedroom;
  if (s == "kitchen" || s == "厨房" || s == "2") return kRoomKitchen;
  if (s == "bathroom" || s == "浴室" || s == "3") return kRoomBathroom;
  if (s == "study" || s == "书房" || s == "4") return kRoomStudy;
  return -1;
}

int parseDevice(const String &s) {
  if (s == "light" || s == "灯") return kDevLight;
  if (s == "ac" || s == "空调") return kDevAc;
  if (s == "curtain" || s == "窗帘") return kDevCurtain;
  if (s == "tv" || s == "电视") return kDevTv;
  if (s == "fan" || s == "风扇") return kDevFan;
  if (s == "socket" || s == "插座") return kDevSocket;
  return -1;
}

bool isAllowedLegacyIntent(const String &intent) {
  return intent == "LIGHT_ON" || intent == "LIGHT_OFF" ||
         intent == "CURTAIN_OPEN" || intent == "CURTAIN_CLOSE" ||
         intent == "ALL_OFF" || intent == "STATUS_ALL";
}

bool seenSequence(uint32_t seq) {
  for (uint8_t i = 0; i < seen_sequences.count; ++i) {
    if (seen_sequences.values[i] == seq) {
      return true;
    }
  }
  return false;
}

void rememberSequence(uint32_t seq) {
  seen_sequences.values[seen_sequences.next] = seq;
  seen_sequences.next = (seen_sequences.next + 1) % kSeenSeqSlots;
  if (seen_sequences.count < kSeenSeqSlots) {
    ++seen_sequences.count;
  }
}

void sendAck(uint32_t seq, const char *status = "OK") {
  Serial.printf("ACK,%lu,%s\n", static_cast<unsigned long>(seq), status);
}

void sendError(uint32_t seq, const char *code) {
  Serial.printf("ERR,%lu,%s\n", static_cast<unsigned long>(seq), code);
}

void sendState(uint32_t seq) {
  const RoomState &st = rooms[current_room];
  Serial.printf("STATE,%lu,LIGHT=%s,CURTAIN=%s\n",
                static_cast<unsigned long>(seq),
                st.light_on ? "on" : "off",
                st.curtain_open ? "open" : "closed");
}

void playTone(uint16_t freq_hz, uint32_t duration_ms) {
  if (speaker_muted || mic_recording || mic_uploading) {
    return;
  }
  const bool mic_was_running = M5.Mic.isRunning();
  if (mic_was_running) {
    M5.Mic.end();
  }
  if (!M5.Speaker.isRunning()) {
    M5.Speaker.begin();
    M5.Speaker.setVolume(96);
  }
  M5.Speaker.tone(freq_hz, duration_ms);
  const uint32_t wait_until = millis() + duration_ms + 15U;
  while (M5.Speaker.isPlaying() &&
         static_cast<int32_t>(millis() - wait_until) < 0) {
    delay(2);
  }
  M5.Speaker.end();
  if (mic_was_running) {
    M5.Mic.begin();
  }
}

uint16_t deviceActiveBg(LovyanGFX &g, int dev) {
  switch (dev) {
    case kDevLight:   return g.color565(205, 145, 12);   // 暖琥珀
    case kDevAc:      return g.color565(20, 125, 195);   // 冰蓝
    case kDevCurtain: return g.color565(18, 138, 122);   // 青绿
    case kDevTv:      return g.color565(92, 76, 188);    // 靛紫
    case kDevFan:     return g.color565(34, 148, 72);    // 翠绿
    case kDevSocket:  return g.color565(198, 78, 36);    // 暖橙红
    default:          return g.color565(50, 90, 140);
  }
}

uint16_t deviceActiveDot(LovyanGFX &g, int dev) {
  switch (dev) {
    case kDevLight:   return g.color565(255, 224, 90);
    case kDevAc:      return g.color565(120, 220, 255);
    case kDevCurtain: return g.color565(90, 245, 215);
    case kDevTv:      return g.color565(195, 175, 255);
    case kDevFan:     return g.color565(125, 245, 150);
    case kDevSocket:  return g.color565(255, 165, 120);
    default:          return TFT_WHITE;
  }
}

String deviceValueText(const RoomState &st, int dev) {
  char buf[24];
  switch (dev) {
    case kDevLight:
      if (!st.light_on) return "关闭";
      snprintf(buf, sizeof(buf), "开 %d%%", st.light_brightness);
      return String(buf);
    case kDevAc:
      if (!st.ac_on) return "关闭";
      snprintf(buf, sizeof(buf), "%d°C", st.ac_temp);
      return String(buf);
    case kDevCurtain:
      return st.curtain_open ? "已开" : "已关";
    case kDevTv:
      if (!st.tv_on) return "关闭";
      snprintf(buf, sizeof(buf), "CH%d 音%d", st.tv_channel, st.tv_volume);
      return String(buf);
    case kDevFan:
      if (!st.fan_on) return "关闭";
      snprintf(buf, sizeof(buf), "%d档", st.fan_speed);
      return String(buf);
    case kDevSocket:
      return st.socket_on ? "通电" : "关闭";
    default:
      return "—";
  }
}

void drawTopBar(LovyanGFX &g) {
  const uint16_t bar_bg = g.color565(14, 22, 38);
  g.fillRect(0, 0, 240, 22, bar_bg);

  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);

  // 左侧 5 个房间标签 (每个 39 px，x=2..197)
  for (int r = 0; r < kNumRooms; ++r) {
    const int x = 2 + r * 39;
    const bool selected = (!overview_mode && r == current_room);
    const bool has_active = countRoomActive(r) > 0;
    const uint16_t tab_bg = selected ? g.color565(37, 99, 235) : bar_bg;
    const uint16_t tab_fg = selected ? TFT_WHITE : g.color565(155, 170, 192);

    if (selected) {
      g.fillRoundRect(x, 2, 37, 18, 4, tab_bg);
    }
    g.setTextDatum(middle_center);
    g.setTextColor(tab_fg, tab_bg);
    g.drawString(kRoomNames[r], x + 18, 11);

    if (has_active) {
      g.fillCircle(x + 34, 5, 2, selected ? TFT_YELLOW : g.color565(45, 212, 130));
    }
  }

  // 右侧总运行台数徽章 (x=199..238)
  const int total_on = countTotalActive();
  const uint16_t pill_bg = overview_mode
                               ? g.color565(180, 105, 15)
                               : (total_on > 0 ? g.color565(16, 118, 84)
                                               : g.color565(34, 42, 58));
  g.fillRoundRect(199, 2, 39, 18, 4, pill_bg);
  g.setTextDatum(middle_center);
  g.setTextColor(TFT_WHITE, pill_bg);
  char badge[16];
  if (overview_mode) {
    snprintf(badge, sizeof(badge), "全屋");
  } else {
    snprintf(badge, sizeof(badge), "%d台", total_on);
  }
  g.drawString(badge, 218, 11);
}

void drawRoomDetail(LovyanGFX &g) {
  const RoomState &st = rooms[current_room];
  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);

  for (int d = 0; d < kNumDevices; ++d) {
    const int col = d % 3;
    const int row = d / 3;
    const int x = 4 + col * 79;
    const int y = 26 + row * 42;
    const int w = 74;
    const int h = 38;

    const bool active = isDeviceActive(st, d);
    const bool is_hi = (highlight_room == current_room && highlight_dev == d);
    const uint16_t bg = active ? deviceActiveBg(g, d) : g.color565(26, 32, 44);
    const uint16_t border = is_hi
                                ? TFT_YELLOW
                                : (active ? deviceActiveDot(g, d)
                                          : g.color565(52, 62, 80));
    const uint16_t title_fg = active ? TFT_WHITE : g.color565(160, 172, 190);
    const uint16_t val_fg = active ? TFT_WHITE : g.color565(105, 118, 138);

    g.fillRoundRect(x, y, w, h, 6, bg);
    g.drawRoundRect(x, y, w, h, 6, border);
    if (is_hi) {
      g.drawRoundRect(x + 1, y + 1, w - 2, h - 2, 5, border);
    }

    // 上行：设备名 + 状态指示圆点
    g.setTextDatum(top_left);
    g.setTextColor(title_fg, bg);
    g.drawString(kDevNames[d], x + 6, y + 4);
    g.fillCircle(x + w - 9, y + 10, 3,
                 active ? deviceActiveDot(g, d) : g.color565(64, 72, 88));

    // 下行：设备实时数值/状态
    g.setTextDatum(bottom_left);
    g.setTextColor(val_fg, bg);
    g.drawString(deviceValueText(st, d), x + 6, y + h - 4);
  }
}

void drawOverview(LovyanGFX &g) {
  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);

  for (int r = 0; r < kNumRooms; ++r) {
    const int y = 25 + r * 17;
    const bool is_cur = (r == current_room);
    const uint16_t row_bg = is_cur ? g.color565(24, 34, 54) : g.color565(14, 18, 26);
    g.fillRoundRect(4, y, 232, 15, 3, row_bg);

    g.setTextDatum(middle_left);
    g.setTextColor(is_cur ? TFT_WHITE : g.color565(170, 182, 200), row_bg);
    g.drawString(kRoomNames[r], 8, y + 7);

    for (int d = 0; d < kNumDevices; ++d) {
      const int px = 46 + d * 31;
      const bool active = isDeviceActive(rooms[r], d);
      const uint16_t pbg = active ? deviceActiveBg(g, d) : g.color565(30, 36, 48);
      const uint16_t pfg = active ? TFT_WHITE : g.color565(92, 102, 118);
      g.fillRoundRect(px, y + 1, 28, 13, 3, pbg);
      g.setTextDatum(middle_center);
      g.setTextColor(pfg, pbg);
      g.drawString(kDevShort[d], px + 14, y + 7);
    }
  }
}

void drawFooter(LovyanGFX &g) {
  const uint16_t bg = g.color565(18, 23, 34);
  g.fillRoundRect(4, 111, 232, 21, 4, bg);
  g.drawRoundRect(4, 111, 232, 21, 4, g.color565(42, 52, 72));

  g.fillCircle(12, 121, 3, footer_color);

  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);
  g.setTextDatum(middle_left);
  g.setTextColor(footer_color, bg);
  g.setClipRect(18, 112, 184, 19);
  g.drawString(footer_text, 20, 121);
  g.clearClipRect();

  // 右下角静音/无线电量/序号指示
  g.setTextDatum(middle_right);
  char tag[18];
  if (speaker_muted) {
    snprintf(tag, sizeof(tag), "静音");
    g.setTextColor(TFT_ORANGE, bg);
  } else if (wifi_configured && WiFi.status() == WL_CONNECTED) {
    int32_t bat = M5.Power.getBatteryLevel();
    if (bat >= 0 && bat <= 100) {
      snprintf(tag, sizeof(tag), "W%d%%", static_cast<int>(bat));
    } else {
      snprintf(tag, sizeof(tag), "WiFi");
    }
    g.setTextColor(wifi_server_ok ? g.color565(92, 232, 165) : TFT_YELLOW, bg);
  } else if (wifi_configured) {
    snprintf(tag, sizeof(tag), "W..");
    g.setTextColor(TFT_ORANGE, bg);
  } else {
    snprintf(tag, sizeof(tag), "#%lu", static_cast<unsigned long>(cmd_count));
    g.setTextColor(g.color565(125, 140, 165), bg);
  }
  g.drawString(tag, 232, 121);
}

// UTF-8 安全双行拆分，确保中文 Toast 反馈在 188px 宽内完整显示不裁切
void splitUtf8TwoLines(LovyanGFX &g, const String &src, int max_width,
                       String &line1, String &line2) {
  line1 = "";
  line2 = "";
  const size_t n = src.length();
  size_t i = 0;
  size_t split_pos = n;
  while (i < n) {
    const uint8_t b = static_cast<uint8_t>(src[i]);
    size_t step = 1;
    if ((b & 0xE0) == 0xC0) step = 2;
    else if ((b & 0xF0) == 0xE0) step = 3;
    else if ((b & 0xF8) == 0xF0) step = 4;
    if (i + step > n) step = n - i;
    String candidate = src.substring(0, i + step);
    if (g.textWidth(candidate) > max_width) {
      split_pos = (i > 0) ? i : (i + step);
      break;
    }
    i += step;
  }
  line1 = src.substring(0, split_pos);
  if (split_pos < n) {
    line2 = src.substring(split_pos);
  }
}

void drawToast(LovyanGFX &g) {
  if (toast_until_ms == 0) {
    return;
  }
  const int x = 12, y = 30, w = 216, h = 74;
  const uint16_t card_bg = g.color565(16, 24, 38);
  g.fillRoundRect(x, y, w, h, 8, card_bg);
  g.drawRoundRect(x, y, w, h, 8, toast_accent);
  g.drawRoundRect(x + 1, y + 1, w - 2, h - 2, 7, toast_accent);

  g.fillRoundRect(x + 8, y + 8, 4, h - 16, 2, toast_accent);

  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);
  g.setTextDatum(top_left);
  g.setTextColor(toast_accent, card_bg);
  g.setClipRect(x + 18, y + 8, w - 24, 16);
  g.drawString(toast_title, x + 18, y + 9);
  g.clearClipRect();

  String line1, line2;
  splitUtf8TwoLines(g, toast_body, w - 26, line1, line2);
  g.setTextColor(TFT_WHITE, card_bg);
  g.setClipRect(x + 18, y + 29, w - 24, 38);
  if (line2.length() == 0) {
    g.drawString(line1, x + 18, y + 38);
  } else {
    g.drawString(line1, x + 18, y + 31);
    g.drawString(line2, x + 18, y + 48);
  }
  g.clearClipRect();
}

void drawMicOverlay(LovyanGFX &g) {
  if (!mic_recording && !mic_uploading) {
    return;
  }
  const int x = 10, y = 26, w = 220, h = 82;
  const uint16_t accent = mic_recording ? g.color565(245, 92, 122) : TFT_CYAN;
  const uint16_t card_bg = g.color565(16, 22, 34);
  g.fillRoundRect(x, y, w, h, 8, card_bg);
  g.drawRoundRect(x, y, w, h, 8, accent);
  g.drawRoundRect(x + 1, y + 1, w - 2, h - 2, 7, accent);

  g.setFont(&fonts::efontCN_12);
  g.setTextSize(1);
  g.setTextDatum(top_left);
  g.setTextColor(accent, card_bg);
  if (mic_recording) {
    g.fillCircle(x + 14, y + 14, 4, accent);
    g.drawString("板载麦克风收音中", x + 24, y + 8);
    char tbuf[20];
    const float sec = static_cast<float>(mic_samples) / static_cast<float>(kMicSampleRate);
    snprintf(tbuf, sizeof(tbuf), "%.1fs / %ds", sec, static_cast<int>(kMicMaxSeconds));
    g.setTextDatum(top_right);
    g.setTextColor(TFT_WHITE, card_bg);
    g.drawString(tbuf, x + w - 10, y + 8);

    // 16 柱实时音频波形电平条
    const int bx0 = x + 14;
    const int base_y = y + 60;
    for (int i = 0; i < kWaveBars; ++i) {
      const int bh = 3 + (static_cast<int>(mic_bars[i]) * 28) / 100;
      const uint16_t bcol = (mic_bars[i] > 65) ? g.color565(250, 195, 75)
                                               : g.color565(92, 225, 175);
      g.fillRoundRect(bx0 + i * 12, base_y - bh, 8, bh, 2, bcol);
    }
    g.setTextDatum(bottom_center);
    g.setTextColor(g.color565(155, 170, 192), card_bg);
    g.drawString("松开正面按键立即识别", x + w / 2, y + h - 4);
  } else {
    g.drawString("语音已上传 -> PC AI", x + 16, y + 12);
    g.setTextColor(TFT_WHITE, card_bg);
    g.drawString("SenseVoice 正在识别粤语...", x + 16, y + 36);
    g.setTextColor(g.color565(145, 165, 188), card_bg);
    g.drawString("识别结果将自动同步双屏", x + 16, y + 58);
  }
}

void renderUi() {
  LovyanGFX &g = use_sprite ? static_cast<LovyanGFX &>(canvas)
                            : static_cast<LovyanGFX &>(M5.Display);
  if (!use_sprite) {
    M5.Display.startWrite();
  }
  g.fillScreen(g.color565(10, 14, 22));
  drawTopBar(g);
  if (overview_mode) {
    drawOverview(g);
  } else {
    drawRoomDetail(g);
  }
  drawFooter(g);
  drawToast(g);
  drawMicOverlay(g);

  if (use_sprite) {
    canvas.pushSprite(0, 0);
  } else {
    M5.Display.endWrite();
  }
}

bool parseUnsigned(const String &text, uint32_t &value) {
  if (text.length() == 0) {
    return false;
  }
  uint64_t parsed = 0;
  for (size_t i = 0; i < text.length(); ++i) {
    const char c = text[i];
    if (c < '0' || c > '9') {
      return false;
    }
    parsed = parsed * 10U + static_cast<uint8_t>(c - '0');
    if (parsed > 0xFFFFFFFFULL) {
      return false;
    }
  }
  value = static_cast<uint32_t>(parsed);
  return true;
}

void applyLegacyIntent(const String &intent) {
  RoomState &st = rooms[current_room];
  const char *rname = kRoomNames[current_room];
  if (intent == "LIGHT_ON") {
    st.light_on = true;
    highlight_room = current_room;
    highlight_dev = kDevLight;
    footer_text = String(rname) + ": 已打开灯";
    footer_color = TFT_YELLOW;
    playTone(1047, 55);
  } else if (intent == "LIGHT_OFF") {
    st.light_on = false;
    highlight_room = current_room;
    highlight_dev = kDevLight;
    footer_text = String(rname) + ": 已关闭灯";
    footer_color = TFT_LIGHTGREY;
    playTone(659, 55);
  } else if (intent == "CURTAIN_OPEN") {
    st.curtain_open = true;
    highlight_room = current_room;
    highlight_dev = kDevCurtain;
    footer_text = String(rname) + ": 已打开窗帘";
    footer_color = TFT_CYAN;
    playTone(1175, 55);
  } else if (intent == "CURTAIN_CLOSE") {
    st.curtain_open = false;
    highlight_room = current_room;
    highlight_dev = kDevCurtain;
    footer_text = String(rname) + ": 已关上窗帘";
    footer_color = TFT_LIGHTGREY;
    playTone(587, 55);
  } else if (intent == "ALL_OFF") {
    resetAllRooms();
    footer_text = "全屋设备已全部关闭";
    footer_color = TFT_ORANGE;
    playTone(440, 80);
  } else if (intent == "STATUS_ALL") {
    footer_text = String(rname) + "状态查询 [OK]";
    footer_color = TFT_GREENYELLOW;
    playTone(1319, 30);
  }
}

bool applyHomeAction(int r, int d, const String &act, int val, bool has_val,
                     const String &custom_fb) {
  RoomState &st = rooms[r];
  bool ok = true;
  bool turn_on_sound = true;

  if (d == kDevLight) {
    if (act == "turn_on") {
      st.light_on = true;
    } else if (act == "turn_off") {
      st.light_on = false;
      turn_on_sound = false;
    } else if (act == "brighter") {
      st.light_on = true;
      st.light_brightness = clampInt(st.light_brightness + (has_val ? val : 10), 10, 100);
    } else if (act == "dimmer") {
      st.light_brightness = clampInt(st.light_brightness - (has_val ? val : 10), 10, 100);
      turn_on_sound = false;
    } else if (act == "set_brightness" && has_val) {
      st.light_on = true;
      st.light_brightness = clampInt(val, 10, 100);
    } else {
      ok = false;
    }
  } else if (d == kDevAc) {
    if (act == "turn_on") {
      st.ac_on = true;
    } else if (act == "turn_off") {
      st.ac_on = false;
      turn_on_sound = false;
    } else if (act == "temp_up") {
      st.ac_on = true;
      st.ac_temp = clampInt(st.ac_temp + (has_val ? val : 1), 16, 30);
    } else if (act == "temp_down") {
      st.ac_on = true;
      st.ac_temp = clampInt(st.ac_temp - (has_val ? val : 1), 16, 30);
    } else if (act == "set_temp" && has_val) {
      st.ac_on = true;
      st.ac_temp = clampInt(val, 16, 30);
    } else {
      ok = false;
    }
  } else if (d == kDevCurtain) {
    if (act == "open" || act == "turn_on") {
      st.curtain_open = true;
    } else if (act == "close" || act == "turn_off") {
      st.curtain_open = false;
      turn_on_sound = false;
    } else {
      ok = false;
    }
  } else if (d == kDevTv) {
    if (act == "turn_on") {
      st.tv_on = true;
    } else if (act == "turn_off") {
      st.tv_on = false;
      turn_on_sound = false;
    } else if (act == "channel_up") {
      st.tv_on = true;
      st.tv_channel = (st.tv_channel % 99) + 1;
    } else if (act == "channel_down") {
      st.tv_on = true;
      st.tv_channel = ((st.tv_channel - 2 + 99) % 99) + 1;
    } else if (act == "volume_up") {
      st.tv_volume = clampInt(st.tv_volume + (has_val ? val : 5), 0, 100);
    } else if (act == "volume_down") {
      st.tv_volume = clampInt(st.tv_volume - (has_val ? val : 5), 0, 100);
      turn_on_sound = false;
    } else if (act == "set_channel" && has_val) {
      st.tv_on = true;
      st.tv_channel = clampInt(val, 1, 99);
    } else if (act == "set_volume" && has_val) {
      st.tv_volume = clampInt(val, 0, 100);
    } else {
      ok = false;
    }
  } else if (d == kDevFan) {
    if (act == "turn_on") {
      st.fan_on = true;
    } else if (act == "turn_off") {
      st.fan_on = false;
      turn_on_sound = false;
    } else if (act == "speed_up") {
      st.fan_on = true;
      st.fan_speed = clampInt(st.fan_speed + 1, 1, 3);
    } else if (act == "speed_down") {
      st.fan_speed = clampInt(st.fan_speed - 1, 1, 3);
      turn_on_sound = false;
    } else if (act == "set_speed" && has_val) {
      st.fan_on = true;
      st.fan_speed = clampInt(val, 1, 3);
    } else {
      ok = false;
    }
  } else if (d == kDevSocket) {
    if (act == "turn_on") {
      st.socket_on = true;
    } else if (act == "turn_off") {
      st.socket_on = false;
      turn_on_sound = false;
    } else {
      ok = false;
    }
  } else {
    ok = false;
  }

  if (!ok) {
    return false;
  }

  const bool silent_sync = (custom_fb == "__SYNC__");
  if (!silent_sync) {
    current_room = r;
    overview_mode = false;
  }
  highlight_room = r;
  highlight_dev = d;

  if (silent_sync) {
    footer_text = "全屋状态已同步";
    footer_color = TFT_CYAN;
    return true;
  }

  if (custom_fb.length() > 0) {
    footer_text = custom_fb;
  } else {
    footer_text = String(kRoomNames[r]) + String(kDevNames[d]) + " · " +
                  deviceValueText(st, d);
  }
  footer_color = isDeviceActive(st, d) ? deviceActiveDot(M5.Display, d)
                                       : TFT_LIGHTGREY;
  showToast(String(kRoomNames[r]) + " · " + kDevNames[d], footer_text, footer_color);
  playTone(turn_on_sound ? 1047 : 622, 55);
  return true;
}

int splitFields(const String &line, String *out, int max_fields) {
  int count = 0;
  int start = 0;
  while (count < max_fields - 1) {
    const int comma = line.indexOf(',', start);
    if (comma < 0) {
      break;
    }
    out[count++] = line.substring(start, comma);
    start = comma + 1;
  }
  out[count++] = line.substring(start);
  return count;
}

bool probeMicSample(int32_t &peak_out, int32_t &rms_out);
String decodeBase64String(const String &in);
void saveWifiConfig(const String &ssid, const String &pass, const String &host, uint16_t port);
void clearWifiConfig();
void startWifiConnect();
bool applyServerSyncText(const String &body);

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) {
    return;
  }
  markActivity();

  String fields[7];
  const int nf = splitFields(line, fields, 7);
  if (nf < 2) {
    sendError(0, "BAD_FORMAT");
    footer_text = "协议错误: BAD_FORMAT";
    footer_color = TFT_RED;
    playTone(330, 70);
    renderUi();
    return;
  }

  const String &head = fields[0];
  uint32_t seq = 0;
  if (!parseUnsigned(fields[1], seq)) {
    sendError(0, "BAD_SEQ");
    footer_text = "协议错误: BAD_SEQ";
    footer_color = TFT_RED;
    playTone(330, 70);
    renderUi();
    return;
  }

  // 1) 兼容原 CMD,<seq>,<intent>
  if (head == "CMD") {
    if (nf != 3) {
      sendError(0, "BAD_FORMAT");
      footer_text = "协议错误: BAD_FORMAT";
      footer_color = TFT_RED;
      playTone(330, 70);
      renderUi();
      return;
    }
    const String &intent = fields[2];
    if (!isAllowedLegacyIntent(intent)) {
      sendError(seq, "UNKNOWN_CMD");
      footer_text = "未知命令: " + intent;
      footer_color = TFT_RED;
      playTone(330, 70);
      renderUi();
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      footer_text = "重复指令 DUP";
      footer_color = TFT_ORANGE;
      playTone(330, 45);
      renderUi();
      return;
    }
    rememberSequence(seq);
    ++cmd_count;
    applyLegacyIntent(intent);
    sendAck(seq);
    if (intent == "STATUS_ALL") {
      sendState(seq);
    }
    Serial.flush();
    renderUi();
    return;
  }

  // 2) 多房间设备指令 HOME,<seq>,<room>,<device>,<action>[,<val>[,<feedback>]]
  if (head == "HOME") {
    if (nf < 5) {
      sendError(seq, "BAD_FORMAT");
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    const int r = parseRoom(fields[2]);
    const int d = parseDevice(fields[3]);
    if (r < 0 || d < 0) {
      sendError(seq, "UNKNOWN_ENTITY");
      footer_text = "未知房间/设备";
      footer_color = TFT_RED;
      playTone(330, 70);
      renderUi();
      return;
    }
    bool has_val = (nf >= 6 && fields[5].length() > 0);
    int val = has_val ? fields[5].toInt() : 0;
    String custom_fb = (nf >= 7) ? fields[6] : "";
    if (!applyHomeAction(r, d, fields[4], val, has_val, custom_fb)) {
      sendError(seq, "UNKNOWN_ACTION");
      footer_text = "不支持动作: " + fields[4];
      footer_color = TFT_RED;
      playTone(330, 70);
      renderUi();
      return;
    }
    rememberSequence(seq);
    ++cmd_count;
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  // 3) 切换显示房间 ROOM,<seq>,<room|overview>
  if (head == "ROOM") {
    if (nf != 3) {
      sendError(seq, "BAD_FORMAT");
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    if (fields[2] == "overview" || fields[2] == "all") {
      overview_mode = true;
      footer_text = "全屋 5 房状态总览";
      footer_color = TFT_CYAN;
    } else {
      const int r = parseRoom(fields[2]);
      if (r < 0) {
        sendError(seq, "UNKNOWN_ROOM");
        return;
      }
      current_room = r;
      overview_mode = false;
      footer_text = String("已切换到") + kRoomNames[r];
      footer_color = TFT_CYAN;
    }
    rememberSequence(seq);
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  // 4) 仅更新底部识别状态 INFO,<seq>,<tag>,<text>
  if (head == "INFO") {
    if (nf < 4) {
      sendError(seq, "BAD_FORMAT");
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    rememberSequence(seq);
    const String &tag = fields[2];
    String msg = fields[3];
    for (int i = 4; i < nf; ++i) {
      msg += "," + fields[i];
    }
    footer_text = msg;
    if (tag == "ok" || tag == "executed") {
      footer_color = TFT_GREENYELLOW;
    } else if (tag == "scene") {
      footer_color = M5.Display.color565(115, 228, 195);
      showToast("场景模式", msg, M5.Display.color565(115, 228, 195));
      playTone(1175, 65);
    } else if (tag == "listen") {
      clearToast();
      footer_color = M5.Display.color565(255, 115, 145);
      playTone(880, 22);
    } else if (tag == "busy") {
      clearToast();
      footer_color = TFT_CYAN;
    } else if (tag == "warn" || tag == "rejected" || tag == "clarify") {
      footer_color = TFT_ORANGE;
      showToast("未执行 · 提示", msg, TFT_ORANGE);
      playTone(392, 50);
    } else if (tag == "err" || tag == "failed") {
      footer_color = TFT_RED;
      showToast("执行异常", msg, TFT_RED);
      playTone(330, 70);
    } else {
      footer_color = TFT_CYAN;
    }
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  // 5) 单房间全部关闭 ROOM_OFF,<seq>,<room>[,<feedback>]
  if (head == "ROOM_OFF") {
    if (nf < 3) {
      sendError(seq, "BAD_FORMAT");
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    const int r = parseRoom(fields[2]);
    if (r < 0) {
      sendError(seq, "UNKNOWN_ROOM");
      return;
    }
    rememberSequence(seq);
    ++cmd_count;
    rooms[r] = RoomState{};
    current_room = r;
    overview_mode = false;
    highlight_room = -1;
    highlight_dev = -1;
    String fb = (nf >= 4 && fields[3].length() > 0)
                    ? fields[3]
                    : (String("已关闭") + kRoomNames[r] + "所有设备");
    footer_text = fb;
    footer_color = TFT_ORANGE;
    showToast(String(kRoomNames[r]) + " · 全部关闭", fb, TFT_ORANGE);
    playTone(440, 75);
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  // 6) 全屋重置 RESET,<seq>[,<feedback>]
  if (head == "RESET") {
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    rememberSequence(seq);
    resetAllRooms();
    String fb = (nf >= 3 && fields[2].length() > 0) ? fields[2] : "虚拟家居状态已重置";
    footer_text = fb;
    footer_color = TFT_CYAN;
    if (nf >= 3 && fields[2].length() > 0) {
      showToast("全屋总控", fb, TFT_ORANGE);
      playTone(440, 80);
    } else {
      clearToast();
      playTone(523, 45);
    }
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  // 7) 硬件麦克风自检 MIC_PROBE,<seq>（采集 0.25s 样本并返回峰/RMS统计）
  if (head == "MIC_PROBE") {
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    rememberSequence(seq);
    int32_t peak = 0;
    int32_t rms_val = 0;
    bool ok = probeMicSample(peak, rms_val);
    if (ok) {
      Serial.printf("ACK,%lu,OK,peak=%ld,rms=%ld\n",
                    static_cast<unsigned long>(seq),
                    static_cast<long>(peak),
                    static_cast<long>(rms_val));
    } else {
      sendError(seq, "MIC_UNAVAILABLE");
    }
    Serial.flush();
    return;
  }

  // 8) 无线配网 WIFI_SET_B64,<seq>,<ssid_b64>,<pass_b64>,<host>,<port>（持久化到 NVS Flash）
  if (head == "WIFI_SET_B64") {
    if (nf < 6) {
      sendError(seq, "BAD_FORMAT");
      return;
    }
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    rememberSequence(seq);
    String dec_ssid = decodeBase64String(fields[2]);
    String dec_pass = decodeBase64String(fields[3]);
    String host = fields[4];
    host.trim();
    uint16_t port = (nf >= 6 && fields[5].toInt() > 0) ? static_cast<uint16_t>(fields[5].toInt()) : 8000;
    if (dec_ssid.length() == 0 || host.length() == 0) {
      sendError(seq, "BAD_WIFI_ARGS");
      return;
    }
    saveWifiConfig(dec_ssid, dec_pass, host, port);
    footer_text = "正在连接 Wi-Fi: " + dec_ssid;
    footer_color = TFT_CYAN;
    showToast("无线配网已保存", dec_ssid + " -> " + host, TFT_CYAN);
    sendAck(seq);
    Serial.flush();
    renderUi();
    startWifiConnect();
    return;
  }

  // 9) 查询/清除无线配置
  if (head == "WIFI_STATUS") {
    const bool connected = (WiFi.status() == WL_CONNECTED);
    String ip = connected ? WiFi.localIP().toString() : "";
    int rssi = connected ? WiFi.RSSI() : 0;
    Serial.printf("ACK,%lu,OK,wifi=%d,server=%d,ip=%s,rssi=%d,host=%s:%u\n",
                  static_cast<unsigned long>(seq),
                  connected ? 1 : 0,
                  wifi_server_ok ? 1 : 0,
                  ip.c_str(),
                  rssi,
                  server_host.c_str(),
                  static_cast<unsigned>(server_port));
    Serial.flush();
    return;
  }

  if (head == "WIFI_CLEAR") {
    if (seenSequence(seq)) {
      sendAck(seq, "DUP");
      return;
    }
    rememberSequence(seq);
    clearWifiConfig();
    footer_text = "已清除 Wi-Fi，切回 USB 模式";
    footer_color = TFT_ORANGE;
    sendAck(seq);
    Serial.flush();
    renderUi();
    return;
  }

  sendError(0, "BAD_FORMAT");
  footer_text = "协议错误: BAD_FORMAT";
  footer_color = TFT_RED;
  playTone(330, 70);
  renderUi();
}

void writeBase64Chunk(const uint8_t *data, size_t len, uint32_t mseq) {
  static constexpr char kB64[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  char out[1040];
  size_t o = 0;
  for (size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
    const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out[o++] = kB64[(triple >> 18) & 0x3F];
    out[o++] = kB64[(triple >> 12) & 0x3F];
    out[o++] = (i + 1 < len) ? kB64[(triple >> 6) & 0x3F] : '=';
    out[o++] = (i + 2 < len) ? kB64[triple & 0x3F] : '=';
  }
  out[o] = '\0';
  Serial.printf("MIC_CHUNK,%lu,%s\n", static_cast<unsigned long>(mseq), out);
}

bool probeMicSample(int32_t &peak_out, int32_t &rms_out) {
  if (!M5.Mic.isEnabled()) {
    return false;
  }
  if (!M5.Mic.isRunning()) {
    M5.Speaker.end();
    if (!M5.Mic.begin()) {
      return false;
    }
  }
  static int16_t probe_buf[512];
  int32_t peak = 0;
  double sq_sum = 0.0;
  int total = 0;
  for (int blk = 0; blk < 8; ++blk) {
    if (!M5.Mic.record(probe_buf, 512, kMicSampleRate, false)) {
      return false;
    }
    while (M5.Mic.isRecording()) {
      delay(2);
    }
    for (int i = 0; i < 512; ++i) {
      int32_t v = probe_buf[i];
      int32_t av = v < 0 ? -v : v;
      if (av > peak) peak = av;
      sq_sum += static_cast<double>(v) * static_cast<double>(v);
      ++total;
    }
  }
  peak_out = peak;
  rms_out = total > 0 ? static_cast<int32_t>(sqrt(sq_sum / total)) : 0;
  return true;
}

void runHandheldRecording() {
  if (!mic_pcm || mic_capacity < kMicChunkSamples || !M5.Mic.isEnabled()) {
    footer_text = "板载麦克风未就绪";
    footer_color = TFT_RED;
    renderUi();
    return;
  }
  if (!M5.Mic.isRunning()) {
    M5.Speaker.end();
    M5.Mic.begin();
  }
  clearToast();
  mic_recording = true;
  mic_uploading = false;
  mic_samples = 0;
  mic_started_ms = millis();
  memset(mic_bars, 0, sizeof(mic_bars));
  footer_text = "正在用板载麦克风收音...";
  footer_color = M5.Display.color565(245, 92, 122);
  Serial.printf("MIC_STATE,recording\n");
  Serial.flush();
  renderUi();

  while (mic_samples + kMicChunkSamples <= mic_capacity) {
    M5.update();
    if (!M5.BtnA.isPressed()) {
      break;
    }
    int16_t *dst = mic_pcm + mic_samples;
    if (!M5.Mic.record(dst, kMicChunkSamples, kMicSampleRate, false)) {
      break;
    }
    while (M5.Mic.isRecording()) {
      delay(2);
    }
    double sq_sum = 0.0;
    for (size_t i = 0; i < kMicChunkSamples; ++i) {
      double v = static_cast<double>(dst[i]);
      sq_sum += v * v;
    }
    const double rms = sqrt(sq_sum / static_cast<double>(kMicChunkSamples));
    int level = static_cast<int>((rms / 5500.0) * 100.0);
    if (level < 0) level = 0;
    if (level > 100) level = 100;
    for (int i = 0; i < kWaveBars - 1; ++i) {
      mic_bars[i] = mic_bars[i + 1];
    }
    mic_bars[kWaveBars - 1] = static_cast<uint8_t>(level);
    mic_samples += kMicChunkSamples;
    renderUi();
  }

  mic_recording = false;
  if (mic_samples < kMicMinSamples) {
    Serial.printf("MIC_STATE,idle\n");
    Serial.flush();
    footer_text = "录音太短，请长按前键说粤语";
    footer_color = TFT_ORANGE;
    renderUi();
    return;
  }

  mic_uploading = true;
  footer_text = "上传语音至 PC 识别中...";
  footer_color = TFT_CYAN;
  renderUi();

  const size_t total_bytes = mic_samples * sizeof(int16_t);
  // 优先走同一局域网 Wi-Fi HTTP 上传（完全不依赖数据线，~40ms 传完 3s 音频）
  if (wifi_configured && WiFi.status() == WL_CONNECTED && server_host.length() > 0) {
    HTTPClient http;
    String url = "http://" + server_host + ":" + String(server_port) +
                 "/api/m5/audio?sr=" + String(kMicSampleRate) +
                 "&fmt=txt&ver=" + kFirmwareVersion +
                 "&ip=" + WiFi.localIP().toString() +
                 "&rssi=" + String(WiFi.RSSI()) +
                 "&bat=" + String(M5.Power.getBatteryLevel());
    http.setConnectTimeout(1500);
    http.setTimeout(15000);
    if (http.begin(url)) {
      http.addHeader("Content-Type", "application/octet-stream");
      const int code = http.POST(reinterpret_cast<uint8_t *>(mic_pcm), total_bytes);
      if (code == 200) {
        wifi_server_ok = true;
        String resp = http.getString();
        http.end();
        mic_uploading = false;
        applyServerSyncText(resp);
        return;
      }
      http.end();
    }
    wifi_server_ok = false;
    mic_uploading = false;
    footer_text = "局域网识别失败，请检查电脑服务";
    footer_color = TFT_RED;
    showToast("无线连接异常", "无法访问 " + server_host + ":" + String(server_port), TFT_RED);
    playTone(330, 70);
    renderUi();
    return;
  }

  // 未配网/离线时自动回退至 USB CDC 串口上行
  ++mic_seq;
  Serial.printf("MIC_START,%lu,%lu,%lu\n",
                static_cast<unsigned long>(mic_seq),
                static_cast<unsigned long>(kMicSampleRate),
                static_cast<unsigned long>(mic_samples));
  const uint8_t *raw_bytes = reinterpret_cast<const uint8_t *>(mic_pcm);
  constexpr size_t kRawChunk = 768;  // 768 B -> 1024 B base64
  for (size_t off = 0; off < total_bytes; off += kRawChunk) {
    const size_t n = (off + kRawChunk <= total_bytes) ? kRawChunk : (total_bytes - off);
    writeBase64Chunk(raw_bytes + off, n, mic_seq);
    if ((off / kRawChunk) % 8 == 7) {
      Serial.flush();
      delay(1);
    }
  }
  Serial.printf("MIC_END,%lu\n", static_cast<unsigned long>(mic_seq));
  Serial.flush();

  mic_uploading = false;
  footer_text = "PC SenseVoice 识别中...";
  footer_color = TFT_CYAN;
  renderUi();
}

int b64Val(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

String decodeBase64String(const String &in) {
  String out;
  out.reserve((in.length() * 3) / 4);
  int val = 0, valb = -8;
  for (size_t i = 0; i < in.length(); ++i) {
    const char c = in[i];
    if (c == '=') break;
    const int d = b64Val(c);
    if (d < 0) continue;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out += static_cast<char>((val >> valb) & 0xFF);
      valb -= 8;
    }
  }
  return out;
}

void loadWifiConfig() {
  if (!wifi_prefs.begin("dialect_wifi", true)) {
    return;
  }
  wifi_ssid = wifi_prefs.getString("ssid", "");
  wifi_pass = wifi_prefs.getString("pass", "");
  server_host = wifi_prefs.getString("host", "");
  server_port = wifi_prefs.getUShort("port", 8000);
  wifi_prefs.end();
  wifi_configured = (wifi_ssid.length() > 0 && server_host.length() > 0);
}

void saveWifiConfig(const String &ssid, const String &pass, const String &host, uint16_t port) {
  wifi_ssid = ssid;
  wifi_pass = pass;
  server_host = host;
  server_port = port;
  wifi_configured = (wifi_ssid.length() > 0 && server_host.length() > 0);
  wifi_last_rev = -1;
  wifi_last_toast_id = -1;
  if (wifi_prefs.begin("dialect_wifi", false)) {
    wifi_prefs.putString("ssid", wifi_ssid);
    wifi_prefs.putString("pass", wifi_pass);
    wifi_prefs.putString("host", server_host);
    wifi_prefs.putUShort("port", server_port);
    wifi_prefs.end();
  }
}

void clearWifiConfig() {
  wifi_ssid = "";
  wifi_pass = "";
  server_host = "";
  server_port = 8000;
  wifi_configured = false;
  wifi_server_ok = false;
  wifi_last_rev = -1;
  wifi_last_toast_id = -1;
  WiFi.disconnect(true);
  if (wifi_prefs.begin("dialect_wifi", false)) {
    wifi_prefs.clear();
    wifi_prefs.end();
  }
}

void startWifiConnect() {
  if (!wifi_configured) {
    return;
  }
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(wifi_ssid.c_str(), wifi_pass.c_str());
  last_wifi_reconnect_ms = millis();
}

bool applyServerSyncText(const String &body) {
  int32_t new_rev = wifi_last_rev;
  int32_t new_tid = wifi_last_toast_id;
  String new_view = "";
  String new_ttag = "";
  String new_ttitle = "";
  String new_tbody = "";
  bool parsed_any = false;

  int start = 0;
  const int total_len = body.length();
  while (start < total_len) {
    int nl = body.indexOf('\n', start);
    if (nl < 0) nl = total_len;
    String line = body.substring(start, nl);
    line.trim();
    start = nl + 1;
    if (line.length() == 0) continue;
    int eq = line.indexOf('=');
    if (eq <= 0) continue;
    String key = line.substring(0, eq);
    String val = line.substring(eq + 1);
    if (key == "REV") {
      new_rev = val.toInt();
      parsed_any = true;
    } else if (key == "VIEW") {
      new_view = val;
    } else if (key == "TID") {
      new_tid = val.toInt();
    } else if (key == "TTAG") {
      new_ttag = val;
    } else if (key == "TTITLE") {
      new_ttitle = val;
    } else if (key == "TBODY") {
      new_tbody = val;
    } else if (key.length() == 2 && key[0] == 'R' && key[1] >= '0' && key[1] <= '4') {
      const int idx = key[1] - '0';
      int l_on = 0, l_br = 60, a_on = 0, a_t = 26, c_op = 0;
      int tv_on = 0, tv_ch = 1, tv_v = 20, f_on = 0, f_sp = 1, s_on = 0;
      if (sscanf(val.c_str(), "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                 &l_on, &l_br, &a_on, &a_t, &c_op,
                 &tv_on, &tv_ch, &tv_v, &f_on, &f_sp, &s_on) == 11) {
        RoomState &st = rooms[idx];
        st.light_on = (l_on != 0);
        st.light_brightness = clampInt(l_br, 10, 100);
        st.ac_on = (a_on != 0);
        st.ac_temp = clampInt(a_t, 16, 30);
        st.curtain_open = (c_op != 0);
        st.tv_on = (tv_on != 0);
        st.tv_channel = clampInt(tv_ch, 1, 99);
        st.tv_volume = clampInt(tv_v, 0, 100);
        st.fan_on = (f_on != 0);
        st.fan_speed = clampInt(f_sp, 1, 3);
        st.socket_on = (s_on != 0);
        parsed_any = true;
      }
    }
  }
  if (!parsed_any) {
    return false;
  }

  const bool first_sync = (wifi_last_rev < 0);
  wifi_last_rev = new_rev;

  if (new_view == "overview") {
    overview_mode = true;
  } else if (new_view.length() > 0) {
    const int r = parseRoom(new_view);
    if (r >= 0) {
      current_room = r;
      overview_mode = false;
    }
  }

  if (new_tid != wifi_last_toast_id) {
    wifi_last_toast_id = new_tid;
    if (!first_sync && new_tbody.length() > 0) {
      footer_text = new_tbody;
      if (new_ttag == "listen") {
        clearToast();
        footer_color = M5.Display.color565(255, 115, 145);
      } else if (new_ttag == "busy") {
        clearToast();
        footer_color = TFT_CYAN;
      } else if (new_ttag == "warn") {
        footer_color = TFT_ORANGE;
        showToast(new_ttitle.length() ? new_ttitle : "未执行 · 提示", new_tbody, TFT_ORANGE);
        playTone(392, 50);
      } else if (new_ttag == "err") {
        footer_color = TFT_RED;
        showToast(new_ttitle.length() ? new_ttitle : "执行异常", new_tbody, TFT_RED);
        playTone(330, 70);
      } else if (new_ttag == "scene") {
        const uint16_t acc = M5.Display.color565(115, 228, 195);
        footer_color = acc;
        showToast(new_ttitle.length() ? new_ttitle : "场景模式", new_tbody, acc);
        playTone(1175, 65);
      } else if (new_ttag == "ok") {
        footer_color = TFT_GREENYELLOW;
        showToast(new_ttitle.length() ? new_ttitle : "执行成功", new_tbody, TFT_GREENYELLOW);
        playTone(1047, 50);
      } else {
        footer_color = TFT_CYAN;
      }
      ++cmd_count;
      markActivity();
    }
  } else if (first_sync) {
    footer_text = "Wi-Fi 已直连 " + server_host;
    footer_color = M5.Display.color565(92, 232, 165);
  }
  renderUi();
  return true;
}

void processWifiSync() {
  if (!wifi_configured || mic_recording || mic_uploading) {
    return;
  }
  const uint32_t now = millis();
  const bool connected = (WiFi.status() == WL_CONNECTED);
  if (!connected) {
    if (wifi_prev_connected) {
      wifi_prev_connected = false;
      wifi_server_ok = false;
      footer_text = "Wi-Fi 重连中: " + wifi_ssid;
      footer_color = TFT_ORANGE;
      renderUi();
    }
    if (now - last_wifi_reconnect_ms >= kWifiReconnectMs) {
      startWifiConnect();
    }
    return;
  }
  if (!wifi_prev_connected) {
    wifi_prev_connected = true;
    footer_text = "Wi-Fi 已连 " + WiFi.localIP().toString();
    footer_color = TFT_CYAN;
    renderUi();
  }
  const uint32_t interval = wifi_server_ok ? kWifiPollIntervalMs : kWifiRetryPollMs;
  if (now - last_wifi_poll_ms < interval) {
    return;
  }
  last_wifi_poll_ms = now;

  HTTPClient http;
  String url = "http://" + server_host + ":" + String(server_port) +
               "/api/m5/poll?fmt=txt&ver=" + kFirmwareVersion +
               "&ip=" + WiFi.localIP().toString() +
               "&rssi=" + String(WiFi.RSSI()) +
               "&bat=" + String(M5.Power.getBatteryLevel()) +
               "&since=" + String(wifi_last_rev);
  http.setConnectTimeout(600);
  http.setTimeout(900);
  if (!http.begin(url)) {
    wifi_server_ok = false;
    return;
  }
  const int code = http.GET();
  if (code == 204) {
    if (!wifi_server_ok) {
      wifi_server_ok = true;
      renderUi();
    }
  } else if (code == 200) {
    wifi_server_ok = true;
    String body = http.getString();
    http.end();
    applyServerSyncText(body);
    return;
  } else {
    if (wifi_server_ok) {
      wifi_server_ok = false;
      renderUi();
    }
  }
  http.end();
}

void processSerial() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      handleLine(line_buffer);
      line_buffer = "";
      continue;
    }
    if (line_buffer.length() >= kMaxLineLen) {
      line_buffer = "";
      sendError(0, "LINE_TOO_LONG");
      footer_text = "协议错误: LINE_TOO_LONG";
      footer_color = TFT_RED;
      renderUi();
      continue;
    }
    line_buffer += c;
  }
}

void handleButtons() {
  // 正面主键 BtnA (GPIO11)：长按(≥260ms)板载麦克风说粤语；短按循环切换 5 个房间
  if (M5.BtnA.wasHold() && M5.BtnA.isPressed()) {
    markActivity();
    runHandheldRecording();
    markActivity();
    return;
  }
  if (M5.BtnA.wasClicked()) {
    markActivity();
    clearToast();
    if (overview_mode) {
      overview_mode = false;
    } else {
      current_room = (current_room + 1) % kNumRooms;
    }
    footer_text = String("查看") + kRoomNames[current_room] + "状态";
    footer_color = TFT_CYAN;
    playTone(880, 25);
    renderUi();
  }

  // 侧边键 BtnB (GPIO12)：单击切换单房/全屋总览；双击切换提示音静音（长按留给硬件下载模式）
  if (M5.BtnB.wasSingleClicked()) {
    markActivity();
    clearToast();
    overview_mode = !overview_mode;
    footer_text = overview_mode ? "全屋 5 房状态总览"
                                : (String("当前房间: ") + kRoomNames[current_room]);
    footer_color = TFT_CYAN;
    playTone(784, 35);
    renderUi();
  } else if (M5.BtnB.wasDoubleClicked()) {
    markActivity();
    clearToast();
    speaker_muted = !speaker_muted;
    footer_text = speaker_muted ? "提示音已静音" : "提示音已开启";
    footer_color = speaker_muted ? TFT_ORANGE : TFT_GREENYELLOW;
    if (!speaker_muted) {
      playTone(988, 35);
    }
    renderUi();
  }
}

}  // namespace

void setup() {
  auto cfg = M5.config();
  cfg.internal_mic = true;
  cfg.internal_spk = true;
  M5.begin(cfg);
  M5.Display.setRotation(1);  // 横屏 240x135
  M5.Display.setBrightness(215);
  M5.Speaker.setVolume(96);
  M5.BtnA.setHoldThresh(kHoldRecordMs);

  // 配置 16 kHz 单声道板载 ES8311 麦克风，并在待机期保持热身，按住前键零延迟收音
  auto mic_cfg = M5.Mic.config();
  mic_cfg.sample_rate = kMicSampleRate;
  mic_cfg.over_sampling = 1;
  mic_cfg.magnification = 16;
  M5.Mic.config(mic_cfg);
  M5.Speaker.end();
  M5.Mic.begin();

  mic_pcm = static_cast<int16_t *>(
      heap_caps_malloc(kMicMaxSamples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (mic_pcm) {
    mic_capacity = kMicMaxSamples;
  } else {
    mic_capacity = kMicSampleRate * 2;
    mic_pcm = static_cast<int16_t *>(malloc(mic_capacity * sizeof(int16_t)));
  }

  canvas.setColorDepth(16);
  use_sprite = (canvas.createSprite(240, 135) != nullptr);

  Serial.begin(kSerialBaud);
  const uint32_t started = millis();
  while (!Serial && millis() - started < 2000U) {
    delay(10);
  }
  line_buffer.reserve(kMaxLineLen);
  loadWifiConfig();
  if (wifi_configured) {
    footer_text = "连接无线局域网: " + wifi_ssid;
    startWifiConnect();
  } else {
    footer_text = "长按前键说粤语 · 短按切房";
  }
  markActivity();

  renderUi();

  Serial.printf("\nBOOT,M5STICKS3_DIALECTVOICE,READY,version=%s,rooms=%d,devices=%d,mic=1,wifi=%d\n",
                kFirmwareVersion, kNumRooms, kNumDevices, wifi_configured ? 1 : 0);
  sendState(0);
}

void loop() {
  M5.update();
  processSerial();
  handleButtons();
  processWifiSync();
  const uint32_t now = millis();
  if (toast_until_ms != 0 && static_cast<int32_t>(now - toast_until_ms) >= 0) {
    toast_until_ms = 0;
    renderUi();
  }
  if (!mic_recording && !mic_uploading && toast_until_ms == 0) {
    const uint32_t idle_ms = now - last_activity_ms;
    bool need_redraw = false;
    if (!overview_mode && idle_ms >= kIdleOverviewMs) {
      overview_mode = true;
      need_redraw = true;
    }
    if (idle_ms >= kIdleTipDelayMs && (now - last_idle_tip_ms) >= kIdleTipIntervalMs) {
      last_idle_tip_ms = now;
      footer_text = kIdleTips[idle_tip_idx % 3];
      footer_color = TFT_CYAN;
      idle_tip_idx = (idle_tip_idx + 1) % 3;
      need_redraw = true;
    }
    if (need_redraw) {
      renderUi();
    }
  }
  delay(2);
}
