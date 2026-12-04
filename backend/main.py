"""端云协同云端服务：/api/v1/speech/understand 与 /api/v1/speech/feedback。

识别/理解全部委托 PC 版引擎（asr_nlu_pipeline.CloudEngine）；本文件只做协议、
WAV 存档（dataset/audio/）与标注状态回写（dataset/metadata.jsonl）。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from asr_nlu_pipeline import CloudEngine

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT / "cloud_config.yaml").read_text(encoding="utf-8"))
ENGINE_ROOT = (ROOT / CFG.get("engine_root", "../../dialect-smart-home")).resolve()
DATASET = ROOT / CFG.get("dataset_dir", "dataset")
AUDIO_DIR = DATASET / "audio"
METADATA = DATASET / "metadata.jsonl"

engine = CloudEngine(ENGINE_ROOT)
_meta_lock = threading.Lock()
_seq_lock = threading.Lock()
_seq = 0
logger = logging.getLogger(__name__)
MAX_WAV_BYTES = 44 + 16000 * 2 * 10 + 4096
SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_events: list[dict] = []
_events_lock = threading.Lock()


def _record_event(result: dict, source: str, **extra) -> None:
    event = {
        "source": source,
        "device_id": extra.get("device_id", "web"),
        "sample_id": result.get("sample_id", ""),
        "raw_text": result.get("raw_text", ""),
        "normalized_text": result.get("normalized_text", ""),
        "command": result.get("command"),
        "status": result.get("status", "rejected"),
        "feedback": result.get("feedback") or result.get("reply_text", ""),
        "confidence": result.get("confidence", (result.get("command") or {}).get("confidence", 0.0)),
        "annotation": extra.get("annotation", "pending" if source == "m5sticks3" else "none"),
    }
    event["event_id"] = f"{time.time_ns()}-{id(event)}"
    with _events_lock:
        if event.get("sample_id"):
            for existing in _events:
                if existing.get("sample_id") == event["sample_id"]:
                    return existing
        _events.append(event)
        del _events[:-20]
    return event


def _state_payload() -> dict:
    with _events_lock:
        events = list(_events)
    return {"state": engine.state(), "executor": "simulator",
            "events": events, "cloud_connected": True}


def _validate_wav(data: bytes) -> None:
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            valid = (wav.getnchannels() == 1 and wav.getsampwidth() == 2
                     and wav.getframerate() == 16000 and wav.getcomptype() == "NONE"
                     and 0 < wav.getnframes() <= 16000 * 10)
    except (wave.Error, EOFError):
        valid = False
    if not valid:
        raise HTTPException(status_code=400, detail="file 必须是10秒内的16kHz/16bit/单声道WAV")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _find_record(sample_id: str) -> dict | None:
    with _meta_lock:
        if not METADATA.exists():
            return None
        with METADATA.open(encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("sample_id") == sample_id:
                        return rec
    return None


def _contract_from_record(rec: dict) -> dict:
    keys = ("dialect", "raw_text", "normalized_text", "intent", "slots",
            "confidence", "status", "needs_confirmation", "reply_text")
    result = {"sample_id": rec["sample_id"], **{k: rec.get(k) for k in keys}}
    if "command" in rec:
        result["command"] = rec["command"]
    return result


def _next_sample_id() -> str:
    global _seq
    with _seq_lock:
        _seq += 1
        return time.strftime("%Y%m%d_%H%M%S") + f"_{_seq:03d}"


def _prewarm_engine() -> None:
    warmup = getattr(engine, "warmup", None)
    if warmup is None:
        return
    try:
        warmup()
        logger.info("云端 ASR 引擎预热完成")
    except Exception:
        logger.exception("云端 ASR 引擎预热失败，首次音频请求将重试")


@asynccontextmanager
async def lifespan(app: FastAPI):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    METADATA.touch(exist_ok=True)
    if CFG.get("prewarm_engine", True):
        threading.Thread(target=_prewarm_engine, name="engine-prewarm", daemon=True).start()
    yield


app = FastAPI(title="Dialect Voice Cloud (PC engine adapter)", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    with _meta_lock:
        if METADATA.exists():
            with METADATA.open(encoding="utf-8") as fp:
                n = sum(1 for _ in fp)
        else:
            n = 0
    return {"status": "ok", "engine_ready": engine.ready,
            "engine_root": str(ENGINE_ROOT), "samples": n}


class TextIn(BaseModel):
    text: str


@app.get("/api/v1/state")
def state():
    return _state_payload()


@app.post("/api/v1/reset")
def reset():
    engine.reset()
    with _events_lock:
        _events.clear()
    return {"ok": True}


@app.post("/api/v1/web/text")
def web_text(payload: TextIn):
    text = payload.text.strip()
    if not text or len(text) > 512:
        raise HTTPException(status_code=400, detail="text 长度须为 1~512 字符")
    try:
        result = engine.understand_text(text)
    except (ValueError, OverflowError):
        raise HTTPException(status_code=400, detail="文本中的数字无法解析") from None
    result["event_id"] = _record_event(result, "web")["event_id"]
    return result


@app.post("/api/v1/web/recognize")
def web_recognize(file: UploadFile = File(...)):
    data = file.file.read(MAX_WAV_BYTES + 1)
    if len(data) > MAX_WAV_BYTES:
        raise HTTPException(status_code=413, detail="WAV 超过10秒录音上限")
    _validate_wav(data)
    try:
        result = engine.understand_audio(data)
    except (ValueError, OverflowError):
        raise HTTPException(status_code=400, detail="音频中的数字无法解析") from None
    result["event_id"] = _record_event(result, "web")["event_id"]
    return result


@app.post("/api/v1/speech/understand")
def understand(file: UploadFile = File(...), device_id: str = Form(...),
               timestamp: str = Form(...), sample_id: str = Form(""),
               session_id: str = Form("", max_length=64),
               speaker_id: str = Form("", max_length=64),
               region: str = Form("", max_length=64),
               age_group: str = Form("", max_length=16),
               speaking_rate: str = Form("", max_length=16),
               emotion: str = Form("", max_length=16),
               noise_type: str = Form("", max_length=32),
               distance_m: float | None = Form(None, ge=0, le=20),
               split: str = Form("", max_length=16)):
    data = file.file.read(MAX_WAV_BYTES + 1)
    if len(data) > MAX_WAV_BYTES:
        raise HTTPException(status_code=413, detail="WAV 超过10秒录音上限")
    _validate_wav(data)
    sid = sample_id.strip() or _next_sample_id()
    if not SAMPLE_ID_RE.fullmatch(sid):
        raise HTTPException(status_code=400, detail="sample_id 仅允许1~64位字母、数字、下划线或连字符")
    if split not in ("", "train", "test"):
        raise HTTPException(status_code=400, detail="split 仅可为 train 或 test")
    digest = hashlib.sha256(data).hexdigest()
    wav_path = AUDIO_DIR / f"{sid}.wav"
    try:
        with wav_path.open("xb") as fp:
            fp.write(data)
    except FileExistsError:
        previous = _find_record(sid)
        if previous and previous.get("wav_sha256") == digest:
            previous_result = _contract_from_record(previous)
            _record_event(previous_result, "m5sticks3", device_id=device_id,
                          annotation=previous.get("annotation", {}).get("state", "pending"))
            return JSONResponse(previous_result)
        raise HTTPException(status_code=409, detail=f"sample_id 已存在且内容不同: {sid}") from None

    try:
        result = engine.understand(wav_path)   # 同步端点 → FastAPI 线程池，不阻塞事件循环
        result["sample_id"] = sid
        record = {
            "sample_id": sid,
            "device_id": device_id,
            "timestamp": timestamp,
            "received_at": _now_iso(),
            "wav_path": f"audio/{sid}.wav",
            "wav_sha256": digest,
            "acquisition": {
                "session_id": session_id,
                "speaker_id": speaker_id,
                "region": region,
                "age_group": age_group,
                "speaking_rate": speaking_rate,
                "emotion": emotion,
                "noise_type": noise_type,
                "distance_m": distance_m,
                "split": split,
            },
            "execution": {
                "status": result["status"],
                "needs_confirmation": result["needs_confirmation"],
                "threshold": engine.execute_threshold,
            },
            **{k: result[k] for k in ("dialect", "raw_text", "normalized_text",
                                      "intent", "slots", "confidence", "status",
                                      "needs_confirmation", "reply_text")},
            **({"command": result["command"]} if "command" in result else {}),
            "annotation": {"state": "pending", "is_correct": None,
                           "corrected_text": None, "feedback_at": None},
        }
        with _meta_lock:
            with METADATA.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        _record_event(result, "m5sticks3", device_id=device_id)
    except Exception:
        logger.exception("样本处理失败: %s", sid)
        wav_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="云端样本处理失败") from None
    return JSONResponse(result)


class FeedbackIn(BaseModel):
    sample_id: str
    is_correct: bool
    corrected_text: str | None = None


@app.post("/api/v1/speech/feedback")
def feedback(fb: FeedbackIn):
    with _meta_lock:
        lines = METADATA.read_text(encoding="utf-8").splitlines() if METADATA.exists() else []
        found = False
        out = []
        for line in lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("sample_id") == fb.sample_id:
                rec["annotation"] = {
                    "state": "annotated",
                    "is_correct": fb.is_correct,
                    "corrected_text": fb.corrected_text,
                    "feedback_at": _now_iso(),
                }
                found = True
            out.append(json.dumps(rec, ensure_ascii=False))
        if not found:
            raise HTTPException(status_code=404, detail=f"未知 sample_id: {fb.sample_id}")
        tmp = METADATA.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
        tmp.replace(METADATA)
    with _events_lock:
        for event in reversed(_events):
            if event.get("sample_id") == fb.sample_id:
                event["annotation"] = "correct" if fb.is_correct else "incorrect"
                break
    return {"sample_id": fb.sample_id, "annotation_state": "annotated"}