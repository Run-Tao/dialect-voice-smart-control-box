# 方言智居 DialectHome

**智能家居方言语音指令转换器** —— 把粤语 / 带口音普通话的自然口语指令，
离线转换为智能家居结构化控制命令并语音反馈。本科工程导论课程项目 · 完整交付。

```
「唔该帮我熄咗客厅盏灯」 → {device: light, action: turn_off, room: 客厅} → 已关闭客厅的灯
「冷气较低两度」         → {device: ac, action: temp_down, delta: 2}    → 客厅空调温度已调低2度
```

## 核心设计

- **耳朵**：SenseVoice-Small（原生粤语 yue，非自回归，CPU 实时）+ FSMN-VAD；faster-whisper 备用后端
- **大脑**：繁简/粤语口语词归一化 + **拼音模糊域双通道理解**（n/l、zh/z、ang/an 等口音混淆归一），
  吸收 ASR 同音错字；命令库 YAML 外置，加设备/说法不改代码
- **手**：可插拔执行器 —— 虚拟家居模拟器（5 房间 × 6 设备 + 4 大场景模式）/ **M5StickS3 USB 双向串口同步** / MQTT / Home Assistant
- **嘴**：pyttsx3 离线语音反馈（Web 顶部可一键开/关；edge-tts 在线可选）
- **安全执行**：支持 `full`（5 房间 × 6 设备 + 场景 + 全屋/单房总控）与 `core`（6 条核心命令）双配置；置信度 <0.85 只提示、不动作
- **现场展示交互**：
  - **M5StickS3 手持终端（v0.5.1）**：长按正面大键 `BtnA` 用板载 ES8311 麦克风直说粤语（16 柱实时波形），USB-CDC 高速传 PC 识别并同步双屏；
  - **Web 展台控制台**：实时音量电平条、空格键按住说话、设备直控与 `−/+` 微调、「展台大屏」高对比模式、「粤语音频实跑」真实 ASR 兜底、一键 6 步「自动演示」剧本。

## 实测指标（TTS 合成语料口径）

| 指标 | 结果 |
|---|---|
| 完整命令库意图 / 房间 / 槽位 / 完全正确率 | **100% / 100% / 100% / 100%**（40/40） |
| 鲁棒与安全拒识评测（`run_eval_robust.py`） | 正样本 **38/38 (100%)** / 拒识 **37/37 (100%)** |
| 6 条粤语 WAV 在线端到端（含弱音 0.08× AGC） | **6/6 + 弱音通过**（SenseVoice ASR ~197–467 ms） |
| 单元测试 | **127 passed**（含 M5 串口、热插拔、场景、AGC 与 Web API 单测） |

> 口径声明：合成语料指标 ≠ 真实录音指标。真实录音验证规程见 [docs/05](docs/05-测试报告.md)。

## 快速开始

```bat
cd dialect-smart-home
py -m venv .venv
set PYTHONUTF8=1
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe scripts\download_models.py
run_web.bat
```

双击 `run_web.bat` 启动后将自动弹出浏览器打开 http://127.0.0.1:8000 （支持离线直载 `models/` 本地快照）。
页面支持按住按钮 / 长按空格键说话、长按 M5StickS3 正面大键手持说粤语、点击「展台大屏」或「自动演示」；
命令行：`.venv\Scripts\python.exe src\dialect_home\cli.py --mic 5` / `--wav 文件` / `--text 文本`。
详见 [docs/06 使用手册](docs/06-使用手册.md)。

## 交付文档

| 文档 | 内容 |
|---|---|
| [01 方案研究与头脑风暴](docs/01-方案研究与头脑风暴.md) | 5 条路线对比、选型论证、调研来源 |
| [02 总体技术方案](docs/02-总体技术方案.md) | 架构、模块契约、理解层算法、延迟预算 |
| [03 硬件使用方案](docs/03-硬件使用方案.md) | 桌面级 ¥110 / 树莓派级 ¥675~810 两套方案、BOM、接线、部署 |
| [04 软件设计说明](docs/04-软件设计说明.md) | 模块细节、扩展指南 |
| [05 测试报告](docs/05-测试报告.md) | 实测数字、修复迭代、线程基准、浏览器实测、真实验证规程 |
| [06 使用手册](docs/06-使用手册.md) | 安装/使用/接真实家居/FAQ |
| [成本表.csv](docs/成本表.csv) | 三套方案 BOM |

## 目录结构

```
config/commands.yaml      命令库（设备/房间/动作/粤语别名/反馈模板）
config/settings.yaml      运行配置（ASR/理解阈值/执行器/TTS/服务）
src/dialect_home/         源码：audio·normalize·textutils·understand·pipeline·cli·server
src/dialect_home/asr/     SenseVoice / faster-whisper / mock 三后端
src/dialect_home/executor/ 模拟器 / MQTT / Home Assistant 三执行器
web/                      浏览器录音前端
scripts/                  模型下载 · 语料合成 · 端到端评测 · 线程基准
tests/                    114 条单元测试（零模型依赖）
data/corpus/              40 条合成语料 + 6 条粤语核心闭环语料
data/results/             评测结果 · 转写 · 日志 · UI 截图
models/                   SenseVoiceSmall + fsmn-vad（已下载，可离线搬移）
```

## 复现评测

```bat
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe scripts\make_test_corpus.py --proxy http://127.0.0.1:7890
.venv\Scripts\python.exe scripts\run_eval.py --backend sensevoice --profile full
.venv\Scripts\python.exe scripts\run_eval.py --profile core --manifest data/corpus/manifest_core.json --out data/results/eval_core.json
.venv\Scripts\python.exe scripts\bench_threads.py
```

## 后续工作

真实粤语录音采集与分条件评测（规程见 docs/05 §8）；唤醒词层；
其他方言（闽南语/四川话）归一化词表扩展；树莓派真机部署联调。

模型许可：SenseVoiceSmall Apache-2.0（ModelScope iic/SenseVoiceSmall）。