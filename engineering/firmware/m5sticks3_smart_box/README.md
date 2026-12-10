# M5StickS3 方言智居多房间无线语音终端固件（v0.6.0）

本固件面向 **M5StickS3（ESP32-S3-PICO-1-N8R8，8 MB Flash + 8 MB OPI PSRAM，240×135 横屏 + 板载 ES8311 麦克风与扬声器 + 2.4 GHz Wi-Fi）**，
支持 **同一局域网 Wi-Fi 无线双向直连（不依赖数据线）** 与 **USB 串口自动回退** 双模运行：插线时在 Web 控制台「无线配网」写入一次 2.4 GHz Wi-Fi / 热点并存入 NVS Flash，连上后即可拔掉数据线手持演示，同时 100% 兼容 `DialectVoice_Engineering` 原有串口协议。

## 屏幕与交互设计（240×135 横屏，内置 `efontCN_12` 中文点阵）

- **顶部房间栏**：`客厅` | `卧室` | `厨房` | `浴室` | `书房`（当前房间蓝底高亮；有运行设备的房间右上角亮绿点；最右显示全屋运行台数或「全屋」徽章）。
- **单房间详情视图（默认）**：3×2 彩色状态卡片——**灯**（开 + 亮度%）、**空调**（温度 °C）、**窗帘**（已开/已关）、**电视**（频道/音量）、**风扇**（1–3 档）、**插座**（通电/关闭）；刚变化的设备自动高亮金边并跳转至对应房间。
- **全屋 5 房总览视图**：单击侧边 `BtnB` 或发送 `ROOM,<seq>,overview` 切换，一屏 5 行同时查看全屋 30 个设备开关灯点。
- **手持收音实时波形**：长按正面 `BtnA`（≥260 ms）直接调用板载 ES8311 I2S 麦克风（16 kHz 单声道，8 MB PSRAM 最长 6 s），屏幕弹出 16 柱动态音频波形与录音计时；松开后经原生 USB CDC Base64 高速上传至 PC SenseVoice 识别（不依赖展台 Wi-Fi）。
- **双行自动折行大字弹窗（Toast）**：收到语音执行、场景切换或拒识提示时，屏幕中央非阻塞弹出 UTF-8 自动折行提示卡（1.8 秒自动淡出，按键或新指令立即切换）；批量同步（`__SYNC__`）自动静默不弹窗、不连响。
- **展台待机自动引导**：空闲 20 秒起在底部轮播操作提示，空闲 35 秒自动切回全屋 5 房总览（零串口杂音）。
- **按键交互**：
  - 正面 `BtnA`（GPIO11）**长按（≥260 ms）**：手持按住说粤语；**短按**：循环切换 5 个房间（总览下回单房）。
  - 侧边 `BtnB`（GPIO12）**单击**：切换单房详情 / 全屋总览；**双击**：切换扬声器提示音静音（长按保留给硬件下载模式）。

## 串口协议（115200，原生 USB CDC）

1. **兼容原 6 类命令（`DialectVoice_Engineering`）**：
   - `CMD,<seq>,LIGHT_ON|LIGHT_OFF|CURTAIN_OPEN|CURTAIN_CLOSE|ALL_OFF|STATUS_ALL`
   - 回复 `ACK,<seq>,OK`（重复 seq 回 `ACK,<seq>,DUP`）；`STATUS_ALL` 另回 `STATE,<seq>,LIGHT=...,CURTAIN=...`。
2. **多房间与场景扩展下行协议（PC → M5）**：
   - `HOME,<seq>,<room>,<device>,<action>[,<val>[,<feedback_utf8>]]`
     - `<room>`: `living_room`/`bedroom`/`kitchen`/`bathroom`/`study`（亦支持中文名）
     - `<device>`: `light`/`ac`/`curtain`/`tv`/`fan`/`socket`
     - `<action>`: `turn_on`/`turn_off`/`brighter`/`dimmer`/`temp_up`/`temp_down`/`set_temp`/`open`/`close`/`channel_up`/`channel_down`/`volume_up`/`volume_down`/`speed_up`/`speed_down`；无损同步动作：`set_brightness`/`set_channel`/`set_volume`/`set_speed`
   - `ROOM,<seq>,<room|overview>`：切换显示房间或全屋总览。
   - `ROOM_OFF,<seq>,<room>[,<feedback>]`：关闭指定房间全部 6 类设备并弹出提示。
   - `INFO,<seq>,<ok|warn|err|listen|busy|scene|info>,<utf8_text>`：更新底部状态条（`warn`/`err`/`scene` 触发双行 Toast；`listen`/`busy` 用于聆听/识别实时提示）。
   - `RESET,<seq>[,<feedback>]`：重置全屋 5 房间 × 6 设备状态（带 feedback 时弹出全屋总控提示）。
   - `MIC_PROBE,<seq>`：板载 ES8311 麦克风 0.25 s 硬件自检，回复 `ACK,<seq>,OK,peak=...,rms=...`。
3. **无线配网与局域网协议（v0.6.0，脱离数据线）**：
   - `WIFI_SET_B64,<seq>,<ssid_b64>,<pass_b64>,<host>,<port>`：通过 USB 一次写入 Wi-Fi 与电脑局域网 IP 至 NVS Flash（免重新烧录）；
   - `WIFI_STATUS,<seq>` / `WIFI_CLEAR,<seq>`：查询或清除无线配置；
   - 无线连接后通过 `GET http://<host>:<port>/api/m5/poll?fmt=txt`（650 ms 轮询 / `204` 零负载）与 `POST /api/m5/audio`（原始 16 kHz PCM）实现完全无线双向联动。
4. **板载麦克风 USB 回退上行语音协议（未连 Wi-Fi 且长按 `BtnA` 时触发）**：
   - `MIC_STATE,recording|idle`
   - `MIC_START,<mic_seq>,<sample_rate>,<num_samples>`
   - `MIC_CHUNK,<mic_seq>,<base64_pcm_s16le>`
   - `MIC_END,<mic_seq>`

## 编译、烧录与实机验收

```powershell
$env:HTTP_PROXY=""; $env:HTTPS_PROXY=""; $env:ALL_PROXY=""; $env:NO_PROXY="*"
$CLI = "D:\Run_Tao\M5StickS3_Hello\_tools\arduino-cli.exe"
$FQBN = "esp32:esp32:esp32s3:FlashSize=8M,PartitionScheme=default_8MB,PSRAM=opi,CDCOnBoot=cdc"

# 编译
& $CLI compile --fqbn $FQBN `
  --build-path "D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\build" `
  --output-dir "D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\dist" `
  "D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box"

# 烧录（开启硬件 HWCDC 后支持自动复位，无需手动按键；本机实测端口 COM14）
& $CLI upload -p COM14 --fqbn $FQBN `
  --input-dir "D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\dist"

# 若烧录后仍停留在下载模式（boot:0x3），补跑一次 watchdog-reset 即可启动应用：
& "C:\Users\Taoli\AppData\Local\Arduino15\packages\esp32\tools\esptool_py\5.3.0-cn\esptool.exe" `
  --chip esp32s3 --port COM14 --after watchdog-reset run
```

> 已知硬件陷阱（2026-12-09 实测）：
> 1. 出厂 TinyUSB 固件为 `VID_303A&PID_832B`，首次刷机需长按侧边键约 2 秒（绿灯闪）进下载模式；刷入本固件后转为 `PID_1001`，后续可自动复位烧录。
> 2. 原生 USB-Serial/JTAG 烧录后若停在 `boot:0x3`，用 `--after watchdog-reset run` 软件退出即可。
> 3. Windows 打开 USB CDC 串口可能触发板卡重启并输出 `BOOT,...`/`STATE,0,...` 横幅；PC 侧 `SerialExecutor.wait_ack()` 已自动跳过横幅行。
