# 云端服务（PC 版方言智能家居引擎适配层）

本服务是「端云协同方言语音指令收录、转写与语义理解系统」的云端。
**识别与理解不重建模型**：直接复用 `D:\Projects\dialect-smart-home` 的
`dialect_home.pipeline.Pipeline`（SenseVoice-small 粤语 ASR → 粤语归一化 → 封闭域规则 NLU → 模拟执行器），
本目录只做三件事：HTTP 协议适配、WAV 语料存档、人工标注状态回写。

```
ESP32-S3 终端 ──multipart WAV──▶ POST /api/v1/speech/understand
                                    │  CloudEngine.understand()
                                    │    └─ dialect_home.Pipeline.process_wav()
                                    ▼
                              契约 JSON（intent/slots/confidence/reply_text）
ESP32-S3 终端 ──{sample_id,is_correct}──▶ POST /api/v1/speech/feedback
                                    ▼
                          dataset/metadata.jsonl 标注回写
```

## 启动

```bat
:: 方式一（推荐）
run_cloud.bat
:: 方式二
set PYTHONUTF8=1
D:\Projects\dialect-smart-home\.venv\Scripts\python.exe -m pip install -r requirements.txt
D:\Projects\dialect-smart-home\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8001 --workers 1
```

引擎依赖（funasr/onnxruntime/rapidfuzz/soundfile 等）随 PC 版工程安装；
`asr_nlu_pipeline.py` 会自动把 `../dialect-smart-home/src` 加入 `sys.path`，
也可 `pip install -e ../../dialect-smart-home` 做可编辑安装。
服务启动后在后台预热 SenseVoice（`prewarm_engine: true`，约 10~30s），避免首个上传撞 30s 超时；
`/healthz` 的 `engine_ready` 仅在模型实际可用后为真。PC 端 Web 服务同样提供 `/healthz` 与 `/readyz`，
文本调试无需等待模型。当前数据集锁与样本序号仅在单进程内有效，必须保持 `--workers 1`；
引擎推理调用已串行化，避免并发访问模型。
云端不做本机 TTS 播报（注入 `Tts(enabled=False)`），避免每次设备上传时 PC 喇叭响。
生产默认复用 PC 引擎的 `core` 模式，仅放行灯、空调、风扇的开关六条命令；
完整命令库回归使用 `eval_cloud.py --profile full`。

## 端点与契约

### POST /api/v1/speech/understand（multipart/form-data）

| 字段 | 说明 |
|---|---|
| file | 最长10秒的16kHz/16bit/单声道 WAV；超限返回413，格式错误返回400 |
| device_id | 终端编号，如 esp32-s3-001 |
| timestamp | 终端录音时刻 ISO8601 |
| sample_id | 可选；1~64位字母/数字/`_`/`-`，缺省由服务端生成；同内容重传幂等返回原结果，内容不同返回409且不覆盖 |
| session_id / speaker_id | 可选；会话与说话人编号，用于会话成功率和按说话人隔离 |
| region / age_group | 可选；地区与年龄段 |
| speaking_rate / emotion | 可选；语速与情绪标签 |
| noise_type / distance_m | 可选；噪声类型与距离（0~20m），用于电视声/远场验收 |
| split | 可选；`train` 或 `test`，同一说话人不得跨集 |

响应（与终端 `network_client.h` 的 `understand_result_t` 一一对应）：

```json
{
  "sample_id": "20261120_132601_001",
  "dialect": "cantonese",
  "raw_text": "帮我开着厅嗰盏灯",
  "normalized_text": "帮我打开客厅的灯",
  "intent": "device_control",
  "slots": {"location": "living_room", "device": "light", "action": "on"},
  "confidence": 0.95,
  "status": "executed",
  "needs_confirmation": false,
  "reply_text": "好嘅，已经帮你开咗客厅灯"
}
```

- `intent=device_control`、`status=executed` 且 `confidence>=0.85` 时终端才执行 GPIO。
- `status=needs_confirmation` 表示置信不足，云端与终端均不执行；`unsupported` 表示超出核心六命令；
  `rejected` 表示未识别到可执行指令。旧服务未返回 status 时终端按不放行处理。
- 未识别到指令：`intent="unknown"`、`confidence=0.0`、`reply_text` 为粤语致歉句。
- `slots` 除 location/device/action 外保留数值槽（`delta`/`temperature`）。
- `action` 词表：on/off/brighter/dimmer/temp_up/temp_down/set_temp/open/close/
  speed_up/speed_down/channel_up/channel_down/volume_up/volume_down。

### POST /api/v1/speech/feedback（application/json）

```json
{"sample_id": "20261120_132601_001", "is_correct": true}
```

可选 `corrected_text`（识别有误时的人工纠正文本）。服务端把该样本
`annotation.state` 由 `pending` 改为 `annotated`，写入 `is_correct/feedback_at`，
原子替换 `metadata.jsonl`（tmp + replace）。未知 sample_id 返回 404。

### GET /healthz

`{"status":"ok","engine_ready":true,"engine_root":"...","samples":N}`

## curl 自测

```bash
curl --noproxy '*' -s http://127.0.0.1:8001/healthz

curl --noproxy '*' -s -X POST http://127.0.0.1:8001/api/v1/speech/understand \
  -F "file=@../../dialect-smart-home/data/corpus/yue01.wav" \
  -F "device_id=esp32-s3-001" \
  -F "timestamp=2026-11-20T13:26:01Z" \
  -F "sample_id=20261120_132601_001"

curl --noproxy '*' -s -X POST http://127.0.0.1:8001/api/v1/speech/feedback \
  -H "Content-Type: application/json" \
  -d '{"sample_id":"20261120_132601_001","is_correct":true}'
```

## 数据集目录

```
dataset/
  audio/{sample_id}.wav        # 终端上传的原始录音，永久存档
  metadata.jsonl               # 每行一条：契约字段 + device_id/timestamp/received_at
                               #   + acquisition{session/speaker/region/age/rate/emotion/noise/distance/split}
                               #   + execution{status,needs_confirmation,threshold}
                               #   + annotation{state: pending|annotated, is_correct,
                               #     corrected_text, feedback_at}
```

该数据集即 PC 版评测语料的真实增量来源：`annotated && is_correct=false` 的样本
可回流到 `dialect-smart-home` 的归一化词典/命令库别名修订。

## 回归评测

```bat
:: 上传安全、采集元数据与真实数据指标（19项）
D:\Projects\dialect-smart-home\.venv\Scripts\python.exe -m pytest test_main.py test_eval_real_dataset.py -q
```

```bash
:: 云端契约链路：40 条合成语料 WAV → CloudEngine.understand → 契约字段逐项比对
D:\Projects\dialect-smart-home\.venv\Scripts\python.exe eval_cloud.py --profile full
:: 结果写入 eval_results_cloud.json（summary + 逐条 rows）

:: 真人采集集验收：先按 speaker_id 划分 train/test，再运行
D:\Projects\dialect-smart-home\.venv\Scripts\python.exe eval_real_dataset.py dataset\metadata.jsonl --split test
:: 输出会话成功率、错误动作率、抗噪误报率；说话人跨集或低置信执行时退出码2
```

文本通道鲁棒性/拒识评测在 PC 版工程内：
`dialect-smart-home/scripts/run_eval_robust.py`（`data/corpus/robust_dev.json`：
同音错字/语序/填充词/中文数字正例 + 抱怨/疑问/观看/祈使否定负例）。
两层评测与 `pytest tests` 共同构成引擎改动的回归门槛。