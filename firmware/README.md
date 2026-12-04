# 固件：M5StickS3 方言语音终端

默认硬件为 **M5StickS3**（ESP32-S3-PICO-1-N8R8，8MB Flash / 8MB OPI PSRAM）。
按住侧键 A 说话、松开结束（最长 10 秒）→ 板端缓存 WAV → Wi-Fi multipart 上传
PC 云端 → 展示识别/执行状态 → A 键标注“正确”、B 键标注“有误”回传。

## 目录

```
firmware/
  m5sticks3/
    m5sticks3.ino      M5Unified 录音、双任务上传、状态界面与执行门
    config.h           Wi-Fi、云端地址、设备 ID、录音/置信度参数
    build/ dist/       本机编译产物（不入库）
  main/                立创·实战派 ESP32-S3 的 ESP-IDF 参考实现
  CMakeLists.txt       仅用于立创 ESP-IDF 参考实现
```

## M5StickS3 构建与烧录

依赖：arduino-cli、`esp32:esp32@3.3.10-cn`（Arduino ESP32 3.3.x）、
M5Unified 0.3.0、M5GFX 0.3.0、ArduinoJson 7.x。
本机已用以下参数**实际编译通过**：

```bat
D:\Run_Tao\M5StickS3_Hello\_tools\arduino-cli.exe compile ^
  --fqbn "esp32:esp32:esp32s3:FlashSize=8M,PartitionScheme=default_8MB,PSRAM=opi,CDCOnBoot=cdc" ^
  --build-path firmware\m5sticks3\build ^
  --output-dir firmware\m5sticks3\dist firmware\m5sticks3
```

首次使用先修改 `m5sticks3/config.h`：

- `WIFI_SSID` / `WIFI_PASSWORD`：仅支持 2.4GHz Wi-Fi。
- `CLOUD_BASE_URL`：运行 `backend` 的 PC 局域网地址，例如 `http://192.168.1.100:8001`。
- `DEVICE_ID`：每块板使用不同 ID。

烧录（将 COMx 替换为实际串口；应用与 Bootloader 可能使用相同 VID/PID，
若写入超时，长按侧键约 2 秒进入下载模式）：

```bat
D:\Run_Tao\M5StickS3_Hello\_tools\arduino-cli.exe upload ^
  -p COMx --fqbn "esp32:esp32:esp32s3:FlashSize=8M,PartitionScheme=default_8MB,PSRAM=opi,CDCOnBoot=cdc" ^
  firmware\m5sticks3
```

本机尚未连接 M5StickS3，**只完成编译，未烧录、未做真机录音验证**。

## 硬件与实现说明

- M5Unified 自动管理 M5StickS3 的 ST7789P3（135×240）、数字麦克风、扬声器、
  PM1 电源和 A/B 按键；板型不是触摸屏，因此交互全部使用侧键。
- 录音任务固定在 core1，上传任务固定在 core0；录音期间 UI 与 Wi-Fi 状态刷新继续运行。
- WAV 与 multipart 请求体均为约 320KB，显式分配在 PSRAM；不在内部 SRAM 中放置大块连续缓冲。
- WAV 固定为 16kHz / 16bit / 单声道，严格匹配云端 10 秒上限。
- `sample_id` 使用启动时间/SNTP 时间加序号；网络恢复后自动重连并校时。
- 云端契约复用 `/api/v1/speech/understand` 与 `/api/v1/speech/feedback`。
- 执行门仍要求 `intent=device_control`、`status=executed`、`confidence>=0.85`。
  **M5StickS3 不连接真实执行器，门控通过仅表示云端模拟家居已执行；板端只展示状态。**
- M5StickS3 无 MicroSD 槽，录音保存在 PSRAM，上传成功后由云端留存；不写内部 Flash，避免磨损。
- 未配置 TLS，当前仅用于可信局域网 HTTP；公网部署须改为 HTTPS 并增加鉴权。

## 与 PC Web 控制台联调

1. 先运行 `backend/run_cloud.bat`：FastAPI 云端引擎监听 `8001`，M5 与 Web 共用同一 Simulator。
2. 再运行 `D:\Projects\dialect-smart-home\run_web.bat`：Flask 页面监听 `8000`，自动代理到 `8001`。
3. 将 `firmware/m5sticks3/config.h` 的 `CLOUD_BASE_URL` 改为 PC 局域网 IP 的 `8001` 端口，并填写 Wi-Fi。
4. M5 按住 A 键录音、松开上传；PC 页面在 5 秒内显示识别结果、执行状态和设备状态。M5 的 A/B 标注也会同步到记录。
5. 电脑麦克风和文本调试同样走云端引擎；页面“重置状态”同时重置 M5 与 Web 的模拟家居。

## 立创 ESP-IDF 参考实现

`main/` 保留原立创·实战派 ESP32-S3（LCKFB-SZPI-ESP32-S3 V1.0）实现，包含
TCA9557、ES7210 TDM、ES8311、MicroSD、FT6336 和 LVGL。它不是 M5StickS3 固件，
不能在 M5StickS3 上直接烧录。

该参考实现需要 ESP-IDF v5.1+，本机未安装 ESP-IDF，未做编译/真机验证：

```bash
idf.py set-target esp32s3
# 修改 main.c 顶部宏：WIFI_SSID / WIFI_PASSWORD / CLOUD_BASE_URL / DEVICE_ID
idf.py build
idf.py -p COMx flash monitor
```

组件由 `main/idf_component.yml` 拉取。GPIO 集中于 `main/board_pins.h`；
其中 GPIO10/11 为立创板外扩口推断值，烧录前务必对照原理图核实。
