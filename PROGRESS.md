# DialectHome_PC · 项目进度

**一句话状态**：已从 `DialectVoice_SZPI` 的 `origin/pc-dialect-engine` 检出至独立目录 `D:\Run_Tao\DialectHome_PC`，新增 `M5StickS3SerialExecutor` 串口同步执行器并切换为全屋 5 房间 × 6 设备模式，独立 `.venv` 依赖与 SenseVoice-Small + FSMN-VAD 模型均已就绪（**117 passed**）；**SenseVoice-Small 粤语音频 → NLU → M5StickS3 (`COM14`) 全链路实机通过（4/4，串口同步 2.5–5.4 ms）**，本地 Web 控制台（`http://127.0.0.1:8000`）已实测联动通过并处于运行中。

**最后更新**：2026-12-19 14:03（整理并归档定稿《硬件采购预算表》（全量研发 ¥404 / 双屏复刻 ¥236 / 手持精简 ¥175，含立创·实战派 ESP32-S3 与 ESP32-WROOM-32）及完整《项目阶段报告》，汇总 12-15~12-18 双屏点亮与电阻触控实现并同步推送至 GitHub `pc-dialect-engine`。）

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

### 2026-12-10 20:51 追加：第 7 轮局域网无线直连升级（脱离数据线）

- **PC 局域网服务端**（`config/settings.yaml`、`server.py`、`m5_serial.py`）：
  - 服务监听升级为 `0.0.0.0:8000`；新增 `/api/network`（自动发现局域网 IPv4，过滤 127/169.254/198.18 虚拟网卡）；
  - 新增 `GET /api/m5/poll`（支持 `since=<rev>` 返回 `204` 零负载心跳与 `fmt=txt` 全屋状态无损同步）、`POST /api/m5/audio`（接收 M5 无线二进制 16 kHz PCM 识别并即时回传最新状态）、`POST /api/m5/wifi_config`（通过 USB 一次写入 `WIFI_SET_B64` 持久化至 M5 Flash NVS）。
- **M5StickS3 固件 v0.6.0**：内置 `WiFi` + `HTTPClient` + `Preferences` NVS，支持拔掉 USB 数据线后纯无线双向同步 + 无线按住 `BtnA` 说粤语 + 底部电量与 Wi-Fi 状态显示，未连 Wi-Fi 时自动无缝回退 USB 串口。
- **Web 控制台**（`web/`）：顶部新增「无线配网」弹窗（自动填入本机局域网 IP）及 `M5 Wi-Fi · IP · 电量%` 状态显示。
- **实测验收**：`pytest tests -q` → **129 passed**（3.52 s）；`run_eval_robust.py` → **75/75 (100.0%)**；M5 v0.6.0 `COM14` 烧录、`esp32_serial_smoke.py --full`、`MIC_PROBE` (`peak=1312, rms=349`)、`WIFI_STATUS` 及局域网 IP `http://10.180.63.249:8000` 访问全部 PASS。

### 2026-12-10 21:25 追加：全套现场汇报材料生成与归档（`docs/汇报材料/`）

- **演示文稿**：10 页可编辑 16:9 深色展台风 PPT（`docs/汇报材料/方言智居_现场汇报.pptx`，每页内置讲者备注）+ 10 页中文 LaTeX Beamer PDF（`docs/汇报材料/方言智居_现场汇报_Beamer.pdf`，XeLaTeX 编译两遍通过，固定日期 `2026-12-10`，已视觉核验渲染页无溢出）。
- **讲稿与速查卡**：双时长逐字演讲稿（3 分钟展台快闪版 + 8 分钟完整答辩版，MD + Word `.docx`）与一页纸现场演示清单 + 8 大评委 Q&A 速查卡（MD + Word `.docx`）。
- **高清配图**（`docs/汇报材料/assets/`，300 DPI）：系统架构图（深/浅）、实测耗时与拒识对照图（深/浅）、M5StickS3 240×135 界面与按键示意图。

### 2026-12-10 22:55 追加：全套汇报材料暖白瑞士编辑风审美重构

- **设计体系重构**：彻底摒弃旧版深色多色荧光描边大框与 `Madrid+seahorse` 阴影主题，统一升级为 **Warm Swiss Editorial（暖雪花石膏纸 `#F6F4EF` 内页 + 深曜石 `#121417` 首尾 + 深翡翠 `#0E6251` 单主色 + 陶土红 `#B84A39` 克制对比 + `HarmonyOS Sans SC` / `Bahnschrift`）**，剥离全部 PowerPoint 默认投影（`effectRef idx="0"`）。
- **新版视觉资产**（`docs/汇报材料/assets/editorial_*.png`）：生成无文字实景家居封面主图与暗渐隐层、暖纸四段蓝图架构图、Tufte 极简声学波形图、Braun/Apple 风格 M5StickS3 工业正交图、经济学人风双面板实测图（全部 300 DPI 目检无遮挡）。
- **全套重构交付物**：
  - `docs/汇报材料/方言智居_现场汇报_极简重构版.pptx`（10 页可编辑 PPTX，因旧版 `方言智居_现场汇报.pptx` 处于用户 PowerPoint 打开锁定状态而另存新版，已通过本机 PowerPoint COM 10 页渲染逐页目检与修缮）；
  - `docs/汇报材料/方言智居_现场汇报_Beamer.tex` / `.pdf`（10 页无阴影瑞士极简平面 Beamer，XeLaTeX 两遍编译 `pass1=0 pass2=0`，固定日期 `2026-12-10`，全 10 页视觉目检无溢出）；
  - `汇报逐字演讲稿_3分钟展台版与8分钟答辩版.docx` 与 `现场演示清单与评委QA速查卡.docx`（同步升级为 `HarmonyOS Sans SC` + 深翡翠/曜石墨三线表排版）。
- **全局技能沉淀**：同步升级 `C:\Users\Taoli\.gemini\config\skills\ppt-maker\references\design-system.md` 与 `SKILL.md`，将暖白瑞士编辑风与反荧光/去默认阴影规则设为默认准则。

### 2026-12-10 23:57 追加：按实物批注修正 M5StickS3 正面细长蓝色按键

- 替换 `docs/汇报材料/assets/editorial_m5_product.png` 中旧版宽灰色 `M5` 块按键为 **M5StickS3 实物细长竖向蓝色条形按键（带凹槽与高光倒角）**，标注更新为「正面蓝色键 BtnA」。
- 同步重新编译 `方言智居_现场汇报_Beamer.pdf`（XeLaTeX 两遍 `pass1=0 pass2=0`）、重生成 `方言智居_现场汇报.pptx` 与 `方言智居_现场汇报_极简重构版.pptx`、并同步两份 MD/Word 讲稿表述为「正面蓝色键」，均已渲染目检通过。

### 2026-12-11 14:43 追加：按生活常识重构全屋 5 房设备矩阵（前后端 + M5StickS3 v0.6.1 同步）

- **常识设备配置（全屋 5 房 · 20 台）**：在 `config/commands.yaml`、`understand.py`、`executor/simulator.py`、`executor/m5_serial.py`、`pipeline.py`、`server.py` 与 `web/app.js` 落地单一事实源房间设备表：
  - 客厅：灯、空调、电视、窗帘、风扇、插座（6 台）；
  - 卧室 / 书房：灯、空调、窗帘、风扇、插座（各 5 台，无电视）；
  - 厨房 / 浴室：灯、插座（各 2 台，无电视/空调/窗帘/风扇）。
- **防错拒执与有序展示**：说「打开浴室电视」或「厨房空调调到25度」时，`SimulatorExecutor` 与 `/api/device` 礼貌拒执并返回「浴室没有电视，无法执行」同步弹出 M5 Toast；Web 网格固定按「客厅 → 卧室 → 书房 → 厨房 → 浴室」顺序展示。
- **M5StickS3 固件 v0.6.1**：`m5sticks3_smart_box.ino` 新增 `kRoomHasDevice[5][6]`，厨房/浴室采用 2 张宽卡布局，全屋总览对不存在设备显示 `·`，已编译（Flash 46% / RAM 16%）并烧录至 `COM14` 验证通过。
- **实测验收**：`pytest tests -q` → **131 passed**（5.45 s）；`run_eval_robust.py` → **38/38 正样本 + 37/37 拒识（100.0%）**；实测浏览器 `http://127.0.0.1:8000/` 渲染新 5 房卡片且输入「打开浴室电视」返回「浴室没有电视，无法执行」。

### 2026-12-14 20:22 追加：煤气灶远程关闭提醒 + 交互式 2D 全屋户型平面图 + 多方言拓展（全链路浏览器验收通过）

- **厨房煤气灶与安全提醒（严守不加抽油烟机/浴霸）**：
  - `config/commands.yaml` 仅在厨房新增 `gas_stove`（全屋 5 房 21 台常识设备：客厅 6、卧室 5、书房 5、厨房 3 含灯/煤气灶/插座、浴室 2 含灯/插座）；`understand.py` 支持未提房间时自动路由厨房（如「熄咗煤气炉」「关火」），显式说「关闭卧室煤气灶」仍由执行器按常识拦截；
  - `executor/simulator.py` 硬拦截语音/文本远程开启明火（`"安全拦截：禁止语音远程开启明火煤气灶，请到厨房手动点火"`），仅允许面板本地点火模拟；明火超时 15 s 或离家/睡眠/全屋关闭时自动弹出远程关闭提醒并支持「一键远程关阀」；
  - `server.py` 新增 `POST /api/gas_alert/simulate`、`alerts` 字段推送，并在 `/api/m5/poll` 文本快照补充 `GAS=<on>,<alert>`（向后兼容 M5 v0.6.1 与 v0.7.0 双屏固件）。
- **交互式 2D 建筑 SVG 户型平面图**（`web/index.html`、`web/app.js`、`web/style.css`）：
  - 默认展示 5 房交互式 2D SVG 平面图（灯光亮度暖晕、空调送风波纹、窗帘开合、旋转风扇、厨房双灶明火与红框脉冲告警、M5 聚焦房间高亮），支持「户型平面图 / 卡片列表」一键切换、点击房间切 M5 视角、点击设备直接开关、以及顶部 `#gasAlertBanner` 脉冲告警红条 + 「模拟忘关煤气」演示按钮。
- **多方言拓展**（`normalize.py`、`understand.py`）：
  - 扩充四川话/西南官话高频口语（`关嘎/关脱/打低/打高/整低/整亮/拉拢/扯开/风整大/回屋头/睡瞌睡/堂屋/灶房/茅厕`）与 `莫把/莫开/莫回` 否定句严格拒识守卫。
- **实测验收**：
  - `pytest tests -q` → **133 passed**（7.80 s）；
  - `scripts/run_eval_robust.py` → 正样本 **38/38 (100.0%)**、拒识 **37/37 (100.0%)**；
  - 浏览器实时目视验收 `http://127.0.0.1:8000` 全通过：5 房 21 设备平面图与卡片视图、回家模式光效/送风/窗帘/风扇、`模拟忘关煤气` 脉冲红条与火焰、`打开煤气灶` 安全红线拦截、`一键远程关阀` 解除告警、四川话「把客厅空调打低两度」执行与「莫开客厅灯」拒识、「打开浴室电视」常识拦截；并修复了厨房煤气灶 SVG 副标题贴边与页脚设备数文案并刷新复核通过。

## 验证命令

### 2026-12-15 19:49 追加：M5StickS3 接入准备

- **一句话状态**：用户确认接入 M5StickS3；等待 USB 数据线接入后继续串口识别、屏幕同步与麦克风联调。
- **目录地图 / 关键文件**：PC 端仍在本项目；固件源文件为 `../DialectVoice_Engineering/firmware/m5sticks3_smart_box/m5sticks3_smart_box.ino`，源码头部标记 v0.7.0；旧 README 标记的 v0.6.0 不能用作当前板载版本证据。
- **已完成**：读取硬件说明、历史联调记录与现有配置；实际运行 `serial.tools.list_ports -v`，仅发现 COM3–COM6（蓝牙），未发现 M5 USB 串口。配置仍为 `executor.type: m5_serial`、`port: auto`。未改业务代码或烧录固件。
- **下一步**：接板后重新枚举端口，确认当前板载程序；确认 HTTP 服务可访问，再验证屏幕同步与真人按键录音。
- **已知陷阱**：历史 COM14 不是本次端口证据；串口仅允许单进程占用。尝试启动后台进程 PID 34120 后未再检测到该进程；随后用命令会话 14769 启动服务，出现 Flask 监听日志与模型预热输出，但独立 HTTP 请求连接失败或超时，尚未确认持续可用。不能把历史通过记录视为本次硬件验收。
- **验证命令**：`.\.venv\Scripts\python.exe -m serial.tools.list_ports -v`；`curl.exe --noproxy '*' --max-time 8 -sS http://127.0.0.1:8000/healthz`（本次未成功）。本次未运行单元测试，未完成实机验证。

```powershell
cd D:\Run_Tao\DialectHome_PC
$env:PYTHONIOENCODING="utf-8"; $env:KMP_DUPLICATE_LIB_OK="TRUE"
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp "D:\Run_Tao\.pytest_tmp\dh_pc"
.\.venv\Scripts\python.exe src\dialect_home\server.py
```

### 2026-12-15 19:51 追加：M5StickS3 USB 联调通过，等待真人按键收音

- **一句话状态**：COM14 已接入，Web 控制台与识别模型就绪，USB 同步成功；板载真人录音端到端仍待用户操作确认。
- **目录地图 / 关键文件**：继续使用本项目既有 `config/settings.yaml` 与 `src/dialect_home/executor/m5_serial.py`；服务日志在 `data/results/hardware_20261215_195028.stdout.log`、同前缀 `.stderr.log`，联调事件见 `data/results/interactions.jsonl`。
- **已完成**：实际枚举 `VID:PID=303A:1001` 的 COM14；主机环境串口 `CMD,...,STATUS_ALL`、`MIC_PROBE`、`INFO` 均收到 OK。麦克风自检 `peak=15992,rms=2966`，仅证明采样通路有信号。`POST /api/m5/resync` 成功；两条粤语文本开关客厅灯均 executed；项目内 TTS 合成音频 `yue01` 经 SenseVoice 识别为「唔该帮我熄咗客厅盏灯。」并执行关灯，ASR 517.2 ms、总耗时 628.9 ms。随后 `/healthz` 返回 `asr_ready=true`、`usb_connected=true`、`last_sync_ok=true`。已请求打开浏览器控制台。
- **下一步**：用户在 M5 正面 BtnA 按住说话，松开后核对 Web 识别结果与 M5 提示；完成真人按键音频验收后再按需要配置 Wi-Fi 或外接执行硬件。
- **已知陷阱**：本次默认沙箱无法访问主机 COM14 和本地 HTTP，串口权限错误不能直接判为其他进程占用；经授权的主机环境可正常访问。已终止此前沙箱服务会话 14769，改在主机隐藏启动服务（启动 PID 36108；虚拟环境可能派生子进程），避免重复启动抢串口。未烧录固件，未确认板载版本，也未接入真实家电；开关验证针对虚拟家居状态与 M5 显示同步。Wi-Fi 当前不在线。
- **验证命令**：主机环境 `.\.venv\Scripts\python.exe -m serial.tools.list_ports -v`、`curl.exe --noproxy '*' --max-time 8 -sS http://127.0.0.1:8000/healthz`；通过本机 HTTP 调用 `/api/m5/resync`、`/api/text` 与 `/api/demo_audio`。本次未改业务代码、未重跑单元测试。

### 2026-12-15 19:57 追加：确认 ST7796S 外屏并准备接线

- **一句话状态**：用户确认外接屏为图中 4 寸 ST7796S、480×320 红板；此前“ST7789”为型号混淆，后续以此次确认继续。
- **目录地图 / 关键文件**：新增 [接线与联调说明](docs/07-M5StickS3外接屏接线.md)；固件与构建记录见 `../DialectVoice_Engineering/PROGRESS.md` 文末。
- **已完成**：将用户图、固件 GPIO 配置和 M5 官方 Hat2-Bus 引脚表交叉核对；给出 VCC→EXT5V、GND→GND、CS→G6、RESET→G8、RS→G7、SDA→G5、SCL→G4、BL_EN→G3 的 8 线接法；既有 v0.7.0 双屏源码编译成功，未改业务/固件源码。
- **下一步**：用户断电接线、核对后再上电；释放控制台串口并按需要烧录已编译固件；彩条目视验收后重新启动 PC 服务联调。
- **已知陷阱**：M5 有电池，拔 USB 后还需关机。图示视角为 M5 背面贴纸朝自己、排母在上；外屏 9–14 脚不接。当前板载固件版本未确认；编译成功不代表已烧录。无 MISO 的驱动无法仅凭 ACK 证明外屏连接正确。
- **验证命令**：固件编译命令及实际结果见工程进度；本次 `git diff --check` 检查文档格式。外接屏实机测试尚未进行。

### 2026-12-15 20:09 追加：ST7796S 外接屏接入完成

- **一句话状态**：用户按图接好 8 线并复核红线 VCC→EXT5V、橙线 GND→GND；v0.7.0 烧录完成，用户明确确认「能看到中文全屋控制界面」。
- **目录地图 / 关键文件**：[接线说明](docs/07-M5StickS3外接屏接线.md)；固件及构建在 `../DialectVoice_Engineering/firmware/m5sticks3_smart_box/`；新服务日志 `data/results/hardware_20261215_200812.stdout.log` 与 `.stderr.log`。
- **已完成**：主机环境 COM14 烧录与写入校验成功；`STATUS_ALL`、`EXT_TEST` 均 OK，外屏实际显示由用户目视确认；升级后 `MIC_PROBE` 返回 `peak=1448,rms=344`。重启服务 PID 36588（可能派生子进程）；`/api/m5/resync` 返回 ok，文本开/关客厅灯均 executed；`/healthz` 的 asr_ready / usb_connected / last_sync_ok 均 true；合成粤语 `yue01` 识别并执行关灯，ASR 576.3 ms、总耗时 678.6 ms。
- **下一步**：可使用外屏演示；真人 BtnA 按键录音端到端尚待用户实际说话确认，Wi-Fi 尚未配网。
- **已知陷阱**：本次已停止旧服务 PID 36108/36708 释放串口；不要重复启动。图片中的线色与接线示意图色块不同，以端口文字/信号为准。串口 ACK 不能独自证明外屏显示，本次显示成功依据用户明确反馈；未接真实家电。
- **验证命令**：主机 Arduino `upload -p COM14 --fqbn esp32:esp32:esp32s3:FlashSize=8M,PartitionScheme=default_8MB,PSRAM=opi,CDCOnBoot=cdc --input-dir <固件dist>` 退出码 0；串口 `CMD,<seq>,STATUS_ALL`、`EXT_TEST,<seq>`、`MIC_PROBE,<seq>`；HTTP `/api/m5/resync`、`/api/text`、`/healthz`、`/api/demo_audio`。未改业务代码，未重跑单元测试。

### 2026-12-15 20:12 追加：用户要求外屏触控，待确认模块接口

- **一句话状态**：用户说明「现在点屏幕没反应，希望加上触控」；现有 8 线和 v0.7.0 固件只有显示，没有触控采样或点击处理。
- **目录地图 / 关键文件**：接线文档 `docs/07-M5StickS3外接屏接线.md` 已明确限定为仅显示；后续实现涉及工程固件及 `src/dialect_home/executor/m5_serial.py`、`src/dialect_home/server.py`。
- **已完成**：实际打开 LCDWIKI 的 ST7796S 电阻/电容两类模块规格与电阻版原理图，确认 ST7796S 显示芯片无法区分触摸种类或有无触摸。已询问用户第10–14脚标识，尚待回答。
- **下一步**：确认实物为 `T_CLK/T_CS/T_DIN/T_DO/T_IRQ`（XPT2046 电阻）还是 `CTP_SCL/CTP_RST/CTP_SDA/CTP_INT/SD_CS`（FT6336U 电容），并确认触摸组件实际存在；再确定补线、驱动、校准和双向控制方案。不得在接口未确定时随意补接 GPIO。
- **已知陷阱**：同类板有无触摸版本；现有侧面照片看不清剩余引脚文字，不能确定控制器。触控动作应回到 PC 执行器维护一致状态，不能只改变板端图像。当前显示链路保持可用。
- **验证命令**：本轮只读代码与联网核查资料，未改业务/固件源码，未进行触控测试。来源 https://www.lcdwiki.com/4.0inch_SPI_Module_ST7796 及 https://www.lcdwiki.com/4.0inch_Capacitive_SPI_Module_ST7796 。

### 2026-12-15 20:46 追加：电阻触控实现就绪，待补线确认

- **一句话状态**：用户新照片确认 `T_DCLK/T_CS/T_DIN/T_DOUT/PENIRQ`、U2 已装；用户明确希望触控，已完成实现和软件验证，尚未烧录 v0.8.0 或做实物触控验收。
- **目录地图 / 关键文件**：`src/dialect_home/executor/m5_serial.py` 新增触控事件回调与去重、校准/诊断；`src/dialect_home/server.py` 复用面板控制维护状态，新增 `/api/m5/touch`、`/api/m5/touch_status`、`/api/m5/touch_calibrate`；固件与采样头见 `../DialectVoice_Engineering/firmware/m5sticks3_smart_box/`；补线和操作见 `docs/07-M5StickS3外接屏接线.md`。
- **已完成**：USB 上行触控异步执行，避免 RX 线程等待自身 ACK；明确开关动作，64 事件去重；气灶仅关阀；Wi-Fi 复用同一执行路径。135 项原测试扩至 136 项并全部通过。firmware v0.8.0 编译通过，原生 C++ 采样/校准测试通过，旧 v0.7.0 app 已留存回退。
- **下一步**：用户已收到补线表，先回答「正在断电接线」，后续已再次询问完成状态但截至本条未获新确认。补线：10→G43（上5）、11→G44（上6）、12→G1（下4）、13→G2（上7），9/14不接，原8线不动。确认后请用户插 USB；核对当前服务进程后释放 COM14，烧录 v0.8.0，恢复 PC 服务，启动四点校准并观察真实点击事件。
- **已知陷阱**：当前运行进程仍是先前启动的旧服务（入口 PID 36588，需检查派生进程及命令行再停止）；修改磁盘代码不会自动更新进程。未确认用户补线完成前不要烧录/指导带电插线。首次按屏幕进入校准，需要随后按四个十字并逐次释放，未校准不控制设备；可用校准 API 主动启动。USB+Wi-Fi 同时存在时固件优先 USB，避免同步 HTTP 与串口 ACK 死锁。照片是电阻触控接口，芯片微小丝印未能读清，实际兼容采样仍待实物确认。
- **验证命令**：`.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp D:\Run_Tao\.pytest_tmp\dh_touch` → 136 passed in 3.77s；`git diff --check` 通过。原生 C++ 与 Arduino 构建见工程进度。无实物触控通过结论。

### 2026-12-18 13:10 追加：v0.8.0 已烧录，但实物触控未通过，待核对三根线

- **一句话状态**：用户确认补线后，本次已将既有 v0.8.0 烧录 COM14（MAC 1c:e4:cb:62:c2:dc），写入 hash 校验通过、upload 退出0；触屏仍不能换校准点，不能宣称已解决。
- **目录地图 / 关键文件**：PC 日志 `D:/Run_Tao/DialectHome_PC/data/results/touch_20261218_130231.stdout.log`、同前缀 `.stderr.log`；固件 `D:/Run_Tao/DialectVoice_Engineering/firmware/m5sticks3_smart_box/` 的 `.ino` 与 `xpt2046_touch.h`；诊断测试 `tests/native_touch/test_touch.cpp`；PC 解析及测试在 `src/dialect_home/executor/m5_serial.py`、`tests/test_m5_serial_executor.py`（相对 DialectHome_PC）。
- **已完成**：新服务入口 PID23592（主机环境，需重新检查实际子进程）；HTTP校准/状态端点正常。`TOUCH_STATUS` 可回ACK，cal=0；启动服务打开串口会复位板卡，第一次校准被清除，已通过 PC API 重新启动，确认 step=1。用户明确反馈按住多次仍不换点；随后60次采样 max压力2611、pressed累计0、最终仍step1，未获得有效按压。
- **照片发现 / 下一步**：新增照片屏端10–13看起来为黑/灰/白/棕；M5前侧照片看起来上排G43是灰、G44是白、下排G1是黑，疑似前三根错位，棕13→G2正确。已请用户先断电逐根顺线核对/调整为黑10→G43、灰11→G44、白12→G1、棕13→G2，再接USB。此为照片推断，待用户确认。优先用当前板载v0.8.0在改线后重试，避免无证据改采样门槛。
- **诊断版准备**：新增原始 z1/z2、xspan/yspan；`read(true)`即使压力判定失败也读取坐标，但 pressed仍保留原保护条件。固件常量已为v0.8.1，编译退出0，Sketch1,894,963B、RAM53,624B；app SHA256 `E7FFCB7C2BAFFF8CE07989BA57CA590CADA297F8585E84D41E914B57AFC4C081`。此诊断版尚未烧录；当前板载仍v0.8.0。
- **已知陷阱**：不要把固件写入成功等同触控成功；程序能读到变化值不等于接线正确。照片有两根灰线，必须从屏端信号脚顺线核对，不能仅凭颜色。板载有电池，改线要拔USB并关机。启动PC服务之后再发送校准API，避免串口复位清除校准界面。主机串口/HTTP访问需获授权的主机执行环境。
- **验证命令**：主机 Arduino upload（COM14，与前条FQBN及dist相同）→0；原生 g++ C++17 `test_touch.cpp` 构建运行→PASS，覆盖新增诊断读出但不触发控制；PC `.venv/Scripts/python.exe -m pytest tests/test_m5_serial_executor.py -q -p no:cacheprovider --basetemp D:/Run_Tao/.pytest_tmp/dh_touch_diag`→12 passed in4.72s；v0.8.1 Arduino compile→0；PC `git diff --check`→通过。此前136全量测试是12月15日结果，本次未重跑全量。

### 2026-12-18 13:22 追加：v0.8.2 采样修复已部署，实物校准待用户方便时继续

- **一句话状态**：用户按端点改线后重试仍失败；诊断捕获真实触控信号但旧采样过滤全拒识，已修正并烧录 v0.8.2。用户随后回复暂时无法操作，已停止要求其反复按屏，最终效果待测。
- **目录地图 / 关键文件**：原始100次诊断数据 `data/results/touch_diag_20261218.json`；修正驱动 `../DialectVoice_Engineering/firmware/m5sticks3_smart_box/xpt2046_touch.h`；当前服务日志 `data/results/touch_20261218_132113.stdout.log` 及 `.stderr.log`；服务入口PID248（可能派生子进程，停止前核对命令行）。
- **已完成**：诊断版v0.8.1实机采样曾见 z1=703–866、坐标约1800–2100、压力2489–3060，但3样本跨度常128–426，pressed全0；数据支持「信号能读到、旧100跨度门限拒识」，不能再直接归咎接线。v0.8.2 改一批采样保持ADC开启、末尾关断、切通道丢首读、每轴9样本排序去两端离群值取中心5平均，同时限制中心样本跨度/压力/坐标边界。主机编译和upload均0，写入hash校验通过；原生回归覆盖可接受抖动/孤立尖峰与拒绝大范围不稳定。
- **下一步**：用户方便后按大屏十字做四点校准（颜色不要作验收标准，用户先前见蓝色）；GET `/api/m5/touch_status` 应最终cal=1，然后点客厅灯核对 `/api/state` 事件 source=m5_touch 和状态变化。若校准仍失败，先读取原始数据与跨度，不要再次盲改线或只放宽门限。
- **已知陷阱**：用户「暂时无法操作」期间不能把烧录/单测通过写成实物通过。当前已经通过PC API启动校准并确认step=1、cal=0；服务开串口可能复位清掉未完成校准。未有四点校准成功或实体点击执行成功证据。新驱动在未触摸时仍可能返回诊断坐标，但压力低会拒识，不应只看x/y判为有效。
- **验证命令 / 结果**：原生g++编译和测试→PASS；v0.8.2 Arduino compile→0（Sketch1,895,039B/RAM53,624B），upload COM14→0。`GET /healthz`→200/usb_connected=true；`POST /api/m5/touch_calibrate`→ok；`GET /api/m5/touch_status`→ok/cal0/step1，未触摸z1=6/pressed0。本轮未新增PC变更，前轮12项串口测试已通过；此前全量136项为12月15日结果。

### 2026-12-18 13:28 追加：无线配网指导与当前网络状态

- **一句话状态**：已说明首次通过 USB 在网页「无线配网」写入2.4GHz网络；尚未实际提交网络凭据或配网。
- **目录地图 / 关键文件**：既有 `web/index.html` 无线配网弹窗、`web/app.js` 的 openWifiModal/提交逻辑、`src/dialect_home/server.py` 的 `/api/network` 与 `/api/m5/wifi_config`。
- **已完成**：实际调用 `/api/network`、`/healthz`，控制台正常、asr_ready=true；本次电脑IP为10.167.173.53，M5 USB和Wi-Fi均未连接。已打开M5官方资料确认2.4GHz规格，核对前端字段与保存按钮。
- **下一步**：用户先接USB，电脑连接目标网络；网页填SSID/密码，点击目标网络对应的最新电脑IP，再「写入 M5 并连接无线」，待状态显示 M5 Wi-Fi 后拔线验证；电脑服务继续运行。
- **已知陷阱**：换网络后IP会变，打开弹窗时已有host输入不会自动覆盖，需要点最新IP按钮；电脑IP不能填127.0.0.1，也不是板卡自身IP。校园网络若隔离客户端会妨碍PC与M5互访，宜先用可互访的2.4GHz热点。现有USB离线不能直接写配网。
- **验证命令**：主机 `curl.exe --noproxy '*' --max-time 4 http://127.0.0.1:8000/api/network`、同参数 `/healthz` →200。未改业务代码、未测试无线连接，不应宣称配网完成。

### 2026-12-19 14:03 追加：硬件采购预算表定稿 + 项目阶段报告 + GitHub 同步

- **一句话状态**：已完成项目阶段报告与定稿硬件采购预算表归档，并准备将 `2026-12-15~12-19` 的全部源码、测试、接线文档、预算表与项目报告同步至 GitHub `pc-dialect-engine`（排除运行日志 noise）。
- **新增/更新文件**：
  - `docs/汇报材料/方言智居_硬件采购预算表.csv` / `.md`（含立创·实战派 ESP32-S3 ¥148、ESP32-WROOM-32 ¥20、M5StickS3 ¥165、4.0 寸 ST7796S ¥55、杜邦线 ¥6、USB-C 线 ¥10；全量研发 ¥404 [¥323~¥490]，双屏复刻 ¥236，手持精简 ¥175）；
  - `docs/汇报材料/方言智居_项目报告.md`（完整汇总架构、已完成功能、合成域/真实域/实物口径区分、量化指标、预算与下一步计划）；
  - `docs/汇报材料/README.md`（更新材料总目录索引）。
- **验证说明**：预算合计与占比由 `D:\anaconda3\python.exe` 脚本重算；报告中所有测试、延迟与硬件状态均核对自项目实跑记录与本机 `PROGRESS.md`。本轮为文档与同步收尾，未改动业务代码，未重跑 pytest。
