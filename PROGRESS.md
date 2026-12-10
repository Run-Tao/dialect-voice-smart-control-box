# DialectHome_PC · 项目进度

**一句话状态**：已从 `DialectVoice_SZPI` 的 `origin/pc-dialect-engine` 检出至独立目录 `D:\Run_Tao\DialectHome_PC`，新增 `M5StickS3SerialExecutor` 串口同步执行器并切换为全屋 5 房间 × 6 设备模式，独立 `.venv` 依赖与 SenseVoice-Small + FSMN-VAD 模型均已就绪（**117 passed**）；**SenseVoice-Small 粤语音频 → NLU → M5StickS3 (`COM14`) 全链路实机通过（4/4，串口同步 2.5–5.4 ms）**，本地 Web 控制台（`http://127.0.0.1:8000`）已实测联动通过并处于运行中。

**最后更新**：2026-12-10 20:26（第 6 轮展台兜底与全链路音频调理升级完成：① `audio.py` 新增 `condition_mic_audio()`（去直流 + 80 Hz 一阶高通去喷麦 + 安全峰值 AGC），接入浏览器与 M5 两条收音链路；② `server.py` 新增 `/api/demo_audio` 粤语音频实跑接口（直走本地 SenseVoice-Small ASR + M5 同步），`run_web.bat` 升级为开机双击自动弹浏览器；③ Web 新增「展台大屏」一键高对比大字模式与「粤语音频实跑」兜底按钮区；④ M5StickS3 固件升级至 **v0.5.1**（空闲 20s 轮播引导文案 + 35s 自动回全屋总览，免按键烧录 `COM14` 通过，`MIC_PROBE` 返回 `peak=1320, rms=364`）；实测 **127 passed** + 6/6 粤语音频实跑 + 弱音(0.08x) AGC 实测通过。）

---

## 目录地图

| 路径 | 作用 |
|---|---|
| `config/commands.yaml` | 5 房间 × 6 设备命令库（客厅/卧室/厨房/浴室/书房 × 灯/空调/电视/窗帘/风扇/插座） |
| `config/settings.yaml` | 本机运行配置（已切换 `command_profile: full`、`executor.type: m5_serial`、`cloud_api_url: ""`） |
| `src/dialect_home/executor/m5_serial.py` | **新增**：包装 `SimulatorExecutor`，自动发现 `VID_303A:1001` 并通过 `HOME`/`INFO`/`RESET` 同步至 M5StickS3 |
| `src/dialect_home/pipeline.py` | 语音/文本识别流水线（已接入非执行态 `notify_info` 同步 M5 底部栏） |
| `src/dialect_home/server.py` | Flask Web 控制台（`http://127.0.0.1:8000`，浏览器录音 + 文本调试 + 虚拟家居面板） |
| `web/` | 浏览器前端（`index.html` / `app.js` / `style.css`） |
| `models/` | SenseVoice-Small + FSMN-VAD 本地离线模型目录 |
| `.venv/` | 独立虚拟环境（`--system-site-packages`，不污染 `D:\anaconda3`） |

## 关键文件

- 启动脚本：`run_web.bat`（已设置 `KMP_DUPLICATE_LIB_OK=TRUE` 与 `PYTHONUTF8=1`）
- 串口同步执行器：`src/dialect_home/executor/m5_serial.py`
- 串口单测：`tests/test_m5_serial_executor.py`
- M5StickS3 端对应固件：`D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\m5sticks3_smart_box.ino`（v0.2.0）

## 已完成

- 从本地 `DialectVoice_SZPI` 克隆 `pc-dialect-engine` 分支至 `D:\Run_Tao\DialectHome_PC`。
- 新建 `.venv`（`--system-site-packages`）并安装 `pypinyin`、`opencc-python-reimplemented`、`rapidfuzz`、`pyttsx3`、`sounddevice`、`funasr`、`modelscope`、`torchaudio`。
- 实现 `M5StickS3SerialExecutor` 并接入 `executor/__init__.py`、`pipeline.py`、`config/settings.yaml`、`web/index.html`、`run_web.bat`。
- 全量单测实跑：`pytest tests -q` → **117 passed**（含新增 2 条 M5 串口单测）。
- 实机同步验证：`Pipeline.process_text` 依次运行「帮我开客厅盏灯 / 冷气较低两度 / 打开卧室窗帘 / 书房风扇风大啲 / 今日天气真系好好」，自动识别 `COM14`，5/5 同步 `sync_ok=True`。

## 下一步

1. 等待 `scripts/download_models.py` 完成 SenseVoice-Small（936 MB）与 FSMN-VAD 下载。
2. 用 `data/corpus/yue*.wav` 实跑 SenseVoice-Small 语音识别 → NLU → M5StickS3（`COM14`）全链路。
3. 启动 `server.py`（`http://127.0.0.1:8000`），浏览器按住说话直接联动 Web 与 M5StickS3。

## 已知陷阱

- 本机 `D:\anaconda3` 存在 OpenMP 冲突，启动 Python/Flask 前必须设置 `KMP_DUPLICATE_LIB_OK=TRUE`。
- `config/settings.yaml` 原先设置了 `cloud_api_url: http://127.0.0.1:8001` 且 `command_profile: core`，已分别改为空串（本机直跑）和 `full`（放行全部 5 房间 × 6 设备）。
- M5StickS3 串口仅允许单进程占用；运行 `server.py` 时不要同时运行其他占用 `COM14` 的脚本。

### 2026-12-09 18:50 追加：SenseVoice-Small 实机语音识别 + Web 控制台全链路跑通

- **模型下载完成**：`scripts/download_models.py` 已将 `iic/SenseVoiceSmall`（936 MB）与 `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` 落盘至 `models/`，二次加载命中本地缓存。
- **SenseVoice-Small 粤语 WAV → NLU → M5StickS3 (`COM14`) 实机验收（4/4 PASS）**：
  - `yue02.wav` → `'帮我开客厅盏灯。'` → `已为你打开客厅的灯`（exec 3.6 ms，`sync_ok=True`）
  - `yue07.wav` → `'冷气降低两度。'` → `客厅空调温度已调低2度，当前24度`（exec 5.4 ms，`sync_ok=True`）
  - `yue04.wav` → `'卧室灯校暗啲。'` → `卧室的灯已调暗`（拼音模糊域吸收同音错字，exec 2.5 ms，`sync_ok=True`）
  - `yue01.wav` → `'唔该帮我熄咗客厅盏灯。'` → `已关闭客厅的灯`（exec 4.9 ms，`sync_ok=True`）
- **Web 控制台实机联调**：`src/dialect_home/server.py` 监听 `http://127.0.0.1:8000`（已更新 `run_web.bat` 清空代理变量）；实测 `GET /healthz` 200、`POST /api/text`（`帮我开客厅盏灯`）→ `executed` 并同步点亮 M5StickS3 客厅灯卡片、`GET /api/state` 返回 `executor=m5_serial`。

### 2026-12-09 19:00 追加：三轮迭代优化与全量实测验收

- **第 1 轮（离线化 + Web↔M5 双向状态与视图联动）**：
  - `src/dialect_home/asr/sensevoice.py` 新增 `_resolve_local_model()`，优先直载本地 `models/models/iic--*/snapshots/master/model.pt`，消除每次启动联网核查；
  - `m5_serial.py` 新增 `status_dict()`、`resync_all()`；`server.py` 在 `/healthz`、`/api/state` 暴露 `m5` 实时状态，新增 `POST /api/m5/view`、`POST /api/m5/resync`；
  - `web/index.html` / `app.js` / `style.css` 新增顶部 M5StickS3 状态芯片、房间卡片点击切 M5 视图、「M5 全屋总览」「重同步 M5」按钮。
- **第 2 轮（全屋/单房总控 NLU + M5StickS3 v0.3.0 大字 Toast 弹窗）**：
  - `normalize.py`、`config/commands.yaml`、`understand.py`、`simulator.py`、`m5_serial.py` 补齐 `all.turn_off`（`scope=house|room`，支持粤语「熄晒 / 关晒 / 把客厅全部关掉 / 全部关闭」）；
  - M5StickS3 固件升级至 v0.3.0（非阻塞 1.6 s 中央大字中文 Toast 弹窗、`ROOM_OFF`、带文案 `RESET`、`__SYNC__` 静默批量同步），免按键自动烧录 `COM14` 并实机通过。
- **第 3 轮（评测/CLI 串口隔离 + 断线重连自愈 + 全量基准验收）**：
  - `scripts/run_eval.py`、`run_eval_robust.py` 默认切 `simulator` 避免抢占 `COM14`；`cli.py` 新增 `--executor` 并在 `finally` 关闭串口；
  - `m5_serial.py` 追踪 `reconnect_count` 并在断线重连后自动执行全屋状态静默恢复；
  - **实测结果**：`pytest tests -q` → **122 passed**；`scripts/run_eval_robust.py` → 38/38 正样本 **100.0%**、37/37 拒识 **100.0%**；`scripts/run_eval.py --backend sensevoice --profile full`（TTS 合成语料，非真实录音）→ **40/40（意图/房间/槽位/完全正确率均 100.0%）**，ASR 均值 666.3 ms / P95 820.8 ms，端到端均值 671.4 ms / P95 829.5 ms。

### 2026-12-10 19:56 追加：第 4 轮软硬协同体验与无损同步升级

- **M5StickS3 固件 v0.4.0**（`D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\m5sticks3_smart_box.ino`）：
  - `drawToast()` 增加 UTF-8 安全双行自动折行，长中文反馈不再被右边缘裁切；
  - `applyHomeAction()` 新增 `set_brightness`/`set_channel`/`set_volume`/`set_speed` 无损精确同步指令；
  - `INFO` 支持 `listen` / `busy` 实时状态，Web 按住麦克风时 M5 屏幕底部同步亮起「正在聆听... / 本地识别中...」。
- **`M5StickS3SerialExecutor`**（`src/dialect_home/executor/m5_serial.py`）：
  - `_resync_state_locked()` 全量无损恢复灯亮度、空调温度、电视频道/音量、风扇档位；
  - 新增 `probe_reconnect()` 热插拔节流探针与 `_dirty_since_disconnect` 标记（支持冷启动后插入 USB 自动恢复状态），并透出 `current_view`。
- **Flask 后端与 Web 前端**（`src/dialect_home/server.py`、`web/index.html`、`web/app.js`、`web/style.css`）：
  - 新增 20 条会话历史环形缓冲（刷新页面保留联调记录）、`POST /api/device` 面板直控开关、`POST /api/tts` 语音播报开关、`POST /api/m5/notify`、`/api/recognize` 纯静音 RMS 拦截；
  - Web 前端新增实时麦克风音量电平条（RMS）、空格键按住说话、点击设备行直接开关、点击房间标题切换并高亮 M5 当前视角、顶部语音播报开关，补齐 `#textBtn` `.primary-btn` 样式。
- **实测验收**：`pytest tests -q` → **124 passed**（7.83 s）；`scripts/run_eval_robust.py` → 38/38 正样本 **100.0%**、37/37 拒识 **100.0%**；M5StickS3 v0.4.0 `COM14` 无损同步与 `listen`/`busy`/双行 Toast 实机通过。

### 2026-12-10 20:08 追加：第 5 轮现场演示升级（板载麦克风手持收音 + 场景模式 + 展台自动演示）

- **M5StickS3 固件 v0.5.0**（`D:\Run_Tao\DialectVoice_Engineering\firmware\m5sticks3_smart_box\m5sticks3_smart_box.ino`）：
  - 接入板载 ES8311 I2S 麦克风（`M5.Mic`，16 kHz 单声道，8 MB OPI PSRAM 缓冲最长 6 s），待机保持热身零延迟收音，与 `M5.Speaker` 互斥安全切换；
  - **长按正面键 `BtnA`（≥260 ms）直接对着 M5 说粤语**，屏幕实时渲染 16 柱动态音频波形与计时，松开后经原生 USB CDC Base64 高速上传至 PC SenseVoice；`BtnA` 短按切房、`BtnB` 单击切全屋总览、双击静音；
  - 实机 `MIC_PROBE` 验证 ES8311 采音正常：`ACK,9001,OK,peak=1272,rms=352`。
- **PC 双工串口与场景模式**（`m5_serial.py`、`server.py`、`normalize.py`、`commands.yaml`、`understand.py`、`simulator.py`）：
  - `M5StickS3SerialExecutor` 升级为后台读线程双工收发，自动装配 `MIC_START`/`MIC_CHUNK`/`MIC_END` 并回调 `server.py` 送入 SenseVoice-Small，结果同步弹窗到 M5 并刷新 Web 大屏（标为 `M5StickS3 · COM14`）；
  - 新增 4 大粤语场景模式（`返到屋企/回家模式`、`观影模式`、`准备瞓觉/睡眠模式`、`出门模式/离家模式`），带否定/混说防误伤守卫。
- **Web 展台级控制台**（`web/index.html`、`web/app.js`、`web/style.css`）：
  - 新增场景模式快捷区、运行中设备 `−/+` 精细微调按钮（亮度/温度/风速/音量）、一键 6 步「自动演示」剧本模式、顶部 M5 手持收音脉冲状态与 1.2 s 实时同步轮询。
- **实测验收**：`pytest tests -q` → **126 passed**（3.06 s）；`scripts/run_eval_robust.py` → 正样本 **38/38 (100.0%)**、拒识 **37/37 (100.0%)**；M5 v0.5.0 4 大场景实机同步 & `MIC_PROBE` & 旧协议冒烟全部 PASS。

### 2026-12-10 20:26 追加：第 6 轮展台兜底与麦克风音频调理升级

- **麦克风前端调理**（`src/dialect_home/audio.py`、`server.py`）：新增 `condition_mic_audio()`（去直流 + 80 Hz 一阶高通 + `0.015 < peak < 0.70` 安全峰值 AGC，最大增益 8× 且不放大底噪），覆盖 Web 与 M5StickS3 双语音入口。
- **展台大屏 + 粤语音频实跑 + 自启脚本**（`server.py`、`web/`、`run_web.bat`）：
  - 新增 `GET/POST /api/demo_audio` 及 WAV 流接口，点击后同步播放并送入本地 SenseVoice-Small 完整识别（嘈杂展台真实 ASR 兜底）；
  - Web 顶部新增「展台大屏」一键切换（`Esc` 退出），面向 1.5–2 米远距离投影展示；
  - `run_web.bat` 升级为启动服务后自动探测 `/healthz` 并弹出浏览器控制台。
- **M5StickS3 固件 v0.5.1**：新增展台待机自动引导（空闲 20 s 轮播中文操作提示，35 s 自动切回全屋 5 房总览），产物 `847,488 B`（SHA-256 `1B81A456F48D4FA36FA3CF09645AF1C0DF08F4D05FD99DE3EBE7F833D56527C2`）。
- **实测验收**：`pytest tests -q` → **127 passed**（7.66 s）；`run_eval_robust.py` → **75/75 (100.0%)**；M5 v0.5.1 `MIC_PROBE` → `peak=1320, rms=364`；在线 SenseVoice 实跑 6/6 粤语 WAV + 弱音 0.08× AGC 实测通过并同步 `COM14`。

## 验证命令

```powershell
cd D:\Run_Tao\DialectHome_PC
$env:PYTHONIOENCODING="utf-8"; $env:KMP_DUPLICATE_LIB_OK="TRUE"
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp "D:\Run_Tao\.pytest_tmp\dh_pc"
.\.venv\Scripts\python.exe src\dialect_home\server.py
```
