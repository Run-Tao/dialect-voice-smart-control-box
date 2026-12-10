"""Flask Web 服务：浏览器录音识别 + 设备状态面板 + 文本调试。"""
from __future__ import annotations

from collections import deque
import inspect
import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
MAX_TEXT_LENGTH = 512
SILENCE_RMS_THRESHOLD = 1e-4
sys.path.insert(0, str(ROOT / "src"))

from dialect_home.audio import condition_mic_audio, load_wav, to_mono_16k  # noqa: E402
from dialect_home.pipeline import Pipeline, PipelineResult, load_settings  # noqa: E402
from dialect_home.understand import Command  # noqa: E402

DEMO_AUDIO_SAMPLES = [
    {"id": "yue02", "label": "帮我开客厅盏灯", "wav": "data/corpus/yue02.wav"},
    {"id": "yue07", "label": "冷气较低两度", "wav": "data/corpus/yue07.wav"},
    {"id": "yue10", "label": "卧室冷气较到廿八度", "wav": "data/corpus/yue10.wav"},
    {"id": "yue16", "label": "拉开客厅窗帘", "wav": "data/corpus/yue16.wav"},
    {"id": "yue20", "label": "风扇快啲", "wav": "data/corpus/yue20.wav"},
    {"id": "yue01", "label": "唔该帮我熄咗客厅盏灯", "wav": "data/corpus/yue01.wav"},
]


def create_app(settings: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    settings = settings or load_settings()
    pipe = Pipeline(settings)
    app.extensions["dialect_pipeline"] = pipe
    web_dir = ROOT / "web"

    cloud_url = (settings.get("server", {}).get("cloud_api_url") or "").rstrip("/")

    def cloud_proxy(path: str, *, body: bytes | None = None,
                    content_type: str | None = None, timeout=90):
        headers = {"Content-Type": content_type} if content_type else {}
        req = urllib.request.Request(cloud_url + path, data=body, headers=headers,
                                     method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return Response(resp.read(), status=resp.status, content_type=resp.headers.get_content_type())
        except urllib.error.HTTPError as exc:
            return Response(exc.read(), status=exc.code, content_type=exc.headers.get_content_type())
        except (urllib.error.URLError, TimeoutError) as exc:
            return jsonify({"error": f"M5 云端引擎不可用: {exc}"}), 503

    if not cloud_url and settings.get("server", {}).get("prewarm_asr", True):
        def _prewarm():
            for attempt in range(3):
                try:
                    pipe.warm_asr()
                    return
                except Exception as exc:
                    print(f"[server] ASR 预热失败({attempt + 1}/3): {exc}")
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            print("[server] ASR 预热未完成，将在首次音频请求时重试")

        threading.Thread(target=_prewarm, name="asr-prewarm", daemon=True).start()

    def _m5_status(*, probe: bool = False) -> dict | None:
        ex = getattr(pipe, "executor", None)
        fn = getattr(ex, "status_dict", None)
        if not callable(fn):
            return None
        try:
            sig = inspect.signature(fn)
            if "probe" in sig.parameters:
                return fn(probe=probe)
        except (TypeError, ValueError):
            pass
        return fn()

    events_lock = threading.Lock()
    recent_events: deque[dict] = deque(maxlen=20)
    event_seq = [0]

    def _record_event(payload: dict, source: str, **extra) -> str:
        with events_lock:
            event_seq[0] += 1
            eid = f"ev-{int(time.time() * 1000)}-{event_seq[0]}"
            item = {
                **payload,
                **extra,
                "event_id": eid,
                "source": source,
                "ts": time.strftime("%H:%M:%S"),
            }
            recent_events.append(item)
            return eid

    def _handle_m5_mic_audio(samples: np.ndarray, sr: int) -> None:
        clip = to_mono_16k(samples, sr)
        rms = float(np.sqrt(np.mean(np.square(clip.samples)))) if len(clip.samples) else 0.0
        dev_id = getattr(pipe.executor, "port", "") or "USB"
        if len(clip.samples) == 0 or rms < SILENCE_RMS_THRESHOLD:
            res = PipelineResult(
                raw_text="",
                backend="m5-silence-guard",
                status="rejected",
                error="M5 板载麦克风未检测到有效人声",
                feedback="未检测到有效人声，请靠近 M5StickS3 再说一次",
                timings_ms={"audio_s": round(clip.duration, 2), "total": 0.0},
            )
            if hasattr(pipe.executor, "notify_info"):
                pipe.executor.notify_info("warn", "未检测到人声，请靠近再说")
            _record_event(res.to_dict(), "m5sticks3", device_id=dev_id)
            return
        clip = condition_mic_audio(clip)
        result = pipe.process_audio(clip)
        result.timings_ms["audio_s"] = round(clip.duration, 2)
        _record_event(result.to_dict(), "m5sticks3", device_id=dev_id)

    set_mic_cb = getattr(getattr(pipe, "executor", None), "set_mic_callback", None)
    if callable(set_mic_cb):
        set_mic_cb(_handle_m5_mic_audio)

    @app.get("/healthz")
    def healthz():
        if cloud_url:
            proxied = cloud_proxy("/healthz", timeout=5)
            if isinstance(proxied, Response):
                if proxied.status_code != 200:
                    return proxied
                data = proxied.get_json(silent=True) or {}
                return jsonify({"status": data.get("status", "ok"),
                                "asr_ready": bool(data.get("engine_ready")),
                                "cloud_connected": True})
            return proxied
        payload = {"status": "ok", "asr_ready": pipe.asr_ready}
        tts = getattr(pipe, "tts", None)
        if tts is not None:
            payload["tts_enabled"] = bool(getattr(tts, "enabled", False))
        m5 = _m5_status(probe=True)
        if m5 is not None:
            payload["m5"] = m5
        return jsonify(payload)

    @app.get("/readyz")
    def readyz():
        ready = pipe.asr_ready
        if cloud_url:
            proxied = cloud_proxy("/healthz", timeout=5)
            if isinstance(proxied, Response):
                if proxied.status_code != 200:
                    return proxied
                ready = bool((proxied.get_json(silent=True) or {}).get("engine_ready"))
            else:
                return proxied
        return jsonify({"ready": ready}), 200 if ready else 503

    @app.get("/")
    def index():
        return send_from_directory(web_dir, "index.html")

    @app.get("/web/<path:name>")
    def web_assets(name: str):
        return send_from_directory(web_dir, name)

    @app.post("/api/recognize")
    def recognize():
        if cloud_url:
            if "audio" not in request.files:
                return jsonify({"error": "缺少 audio 文件字段"}), 400
            boundary = "----DialectHomeWebBoundary"
            audio = request.files["audio"].read()
            body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                    "filename=\"command.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
            body += audio + f"\r\n--{boundary}--\r\n".encode()
            return cloud_proxy("/api/v1/web/recognize", body=body,
                               content_type=f"multipart/form-data; boundary={boundary}")
        if "audio" not in request.files:
            return jsonify({"error": "缺少 audio 文件字段"}), 400
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            request.files["audio"].save(fp.name)
            tmp = fp.name
        try:
            t0 = time.perf_counter()
            clip = load_wav(tmp)
            load_ms = (time.perf_counter() - t0) * 1000
            rms = float(np.sqrt(np.mean(np.square(clip.samples)))) if len(clip.samples) else 0.0
            if len(clip.samples) == 0 or rms < SILENCE_RMS_THRESHOLD:
                res = PipelineResult(
                    raw_text="",
                    backend="silence-guard",
                    status="rejected",
                    error="录音近乎静音，未检测到有效人声",
                    feedback="未检测到有效人声，请检查麦克风权限或靠近麦克风再说",
                    timings_ms={"load": round(load_ms, 1), "audio_s": round(clip.duration, 2),
                                "total": round(load_ms, 1)},
                )
                if hasattr(pipe.executor, "notify_info"):
                    pipe.executor.notify_info("warn", "未检测到有效人声")
                data = res.to_dict()
                data["event_id"] = _record_event(data, "web_voice")
                return jsonify(data)
            clip = condition_mic_audio(clip)
            result = pipe.process_audio(clip, _load_ms=load_ms, _wav_path=tmp)
            result.timings_ms["audio_s"] = round(clip.duration, 2)
            data = result.to_dict()
            data["event_id"] = _record_event(data, "web_voice")
            return jsonify(data)
        finally:
            Path(tmp).unlink(missing_ok=True)

    demo_audio_map = {
        s["id"]: {**s, "path": ROOT / s["wav"]}
        for s in DEMO_AUDIO_SAMPLES
        if (ROOT / s["wav"]).exists()
    }

    @app.get("/api/demo_audio")
    def list_demo_audio():
        return jsonify({
            "samples": [
                {"id": s["id"], "label": s["label"], "url": f"/api/demo_audio/{s['id']}.wav"}
                for s in DEMO_AUDIO_SAMPLES
                if s["id"] in demo_audio_map
            ]
        })

    @app.get("/api/demo_audio/<sample_id>.wav")
    def get_demo_audio_wav(sample_id: str):
        item = demo_audio_map.get(sample_id)
        if not item:
            return jsonify({"error": f"未找到音频样本: {sample_id}"}), 404
        return send_from_directory(item["path"].parent, item["path"].name, mimetype="audio/wav")

    @app.post("/api/demo_audio")
    def run_demo_audio():
        payload = request.get_json(silent=True) or {}
        sample_id = str(payload.get("id", "")).strip()
        item = demo_audio_map.get(sample_id)
        if not item:
            return jsonify({"error": f"未找到音频样本: {sample_id}"}), 404
        t0 = time.perf_counter()
        clip = condition_mic_audio(load_wav(item["path"]))
        load_ms = (time.perf_counter() - t0) * 1000
        result = pipe.process_audio(clip, _load_ms=load_ms, _wav_path=item["path"])
        result.timings_ms["audio_s"] = round(clip.duration, 2)
        data = result.to_dict()
        data["sample_id"] = sample_id
        data["audio_url"] = f"/api/demo_audio/{sample_id}.wav"
        data["event_id"] = _record_event(data, "demo_audio")
        return jsonify(data)

    @app.post("/api/text")
    def text_debug():
        if cloud_url:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                return jsonify({"error": "text 必须是字符串"}), 400
            return cloud_proxy("/api/v1/web/text", body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                               content_type="application/json")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        text = payload.get("text")
        if not isinstance(text, str):
            return jsonify({"error": "text 必须是字符串"}), 400
        if not text.strip() or len(text) > MAX_TEXT_LENGTH:
            return jsonify({"error": f"text 长度须为 1~{MAX_TEXT_LENGTH} 字符"}), 400
        try:
            result = pipe.process_text(text)
        except (ValueError, OverflowError):
            return jsonify({"error": "文本中的数字无法解析"}), 400
        data = result.to_dict()
        data["event_id"] = _record_event(data, "web_text")
        return jsonify(data)

    @app.post("/api/device")
    def device_direct():
        payload = request.get_json(silent=True) or {}
        room = str(payload.get("room", "")).strip()
        device = str(payload.get("device", "")).strip()
        action = str(payload.get("action", "toggle")).strip()
        lib = getattr(pipe, "lib", None)
        if lib is None or room not in lib.rooms or device not in lib.devices or device in ("all", "scene"):
            return jsonify({"ok": False, "error": f"不支持的房间或设备: {room}/{device}"}), 400
        snap = pipe.executor.snapshot()
        dev_state = (snap.get(room) or {}).get(device) or {}
        if action == "toggle":
            if device == "curtain":
                action = "close" if dev_state.get("open") else "open"
            else:
                action = "turn_off" if dev_state.get("on") else "turn_on"
        actions = lib.devices[device]["actions"]
        if action not in actions:
            return jsonify({"ok": False, "error": f"设备 {device} 不支持动作: {action}"}), 400
        room_name = lib.rooms[room]["name"]
        cmd = Command(
            device=device,
            action=action,
            room=room,
            room_name=room_name,
            slots={},
            confidence=1.0,
            matched_text=f"{room_name}{lib.devices[device]['name']}:{action}",
        )
        t0 = time.perf_counter()
        res = pipe.executor.execute(cmd, actions[action])
        exec_ms = round((time.perf_counter() - t0) * 1000, 1)
        result_dict = {
            "raw_text": f"[面板点击] {room_name}{lib.devices[device]['name']}",
            "normalized_text": cmd.matched_text,
            "command": cmd.to_dict(),
            "ok": res.ok,
            "status": "executed" if res.ok else "failed",
            "feedback": res.message,
            "timings_ms": {"exec": exec_ms, "total": exec_ms},
        }
        eid = _record_event(result_dict, "web_panel")
        return jsonify({
            "ok": res.ok,
            "event_id": eid,
            "result": result_dict,
            "state": pipe.executor.snapshot(),
            "m5": _m5_status(),
        })

    @app.post("/api/tts")
    def toggle_tts():
        tts = getattr(pipe, "tts", None)
        if tts is None:
            return jsonify({"ok": False, "error": "TTS 模块未初始化"}), 400
        payload = request.get_json(silent=True) or {}
        if "enabled" in payload:
            tts.enabled = bool(payload["enabled"])
        else:
            tts.enabled = not bool(tts.enabled)
        return jsonify({"ok": True, "tts_enabled": bool(tts.enabled)})

    @app.post("/api/m5/notify")
    def m5_notify():
        payload = request.get_json(silent=True) or {}
        tag = str(payload.get("tag", "info")).strip()
        text = str(payload.get("text", "")).strip()
        if tag not in {"listen", "busy", "info", "warn", "ok"} or not text:
            return jsonify({"ok": False, "error": "参数无效"}), 400
        fn = getattr(pipe.executor, "notify_info", None)
        if not callable(fn):
            return jsonify({"ok": False, "error": "当前执行器未连接 M5StickS3"}), 200
        ok = fn(tag, text[:48])
        return jsonify({"ok": bool(ok), "m5": _m5_status()})

    @app.get("/api/state")
    def state():
        if cloud_url:
            return cloud_proxy("/api/v1/state", timeout=5)
        snap = pipe.executor.snapshot()
        with events_lock:
            ev_list = list(recent_events)
        payload = {
            "state": snap,
            "executor": pipe.settings["executor"]["type"],
            "events": ev_list,
        }
        m5 = _m5_status(probe=True)
        if m5 is not None:
            payload["m5"] = m5
        return jsonify(payload)

    @app.post("/api/m5/view")
    def m5_view():
        payload = request.get_json(silent=True) or {}
        view = str(payload.get("view", "")).strip()
        allowed = {"living_room", "bedroom", "kitchen", "bathroom", "study", "overview"}
        if view not in allowed:
            return jsonify({"error": f"不支持的视图: {view}"}), 400
        fn = getattr(pipe.executor, "switch_room", None)
        if not callable(fn):
            return jsonify({"ok": False, "error": "当前执行器未连接 M5StickS3"}), 400
        ok = fn(view)
        return jsonify({"ok": ok, "view": view, "m5": _m5_status()}), (200 if ok else 503)

    @app.post("/api/m5/resync")
    def m5_resync():
        fn = getattr(pipe.executor, "resync_all", None)
        if not callable(fn):
            return jsonify({"ok": False, "error": "当前执行器不支持 M5 重同步"}), 400
        ok = fn()
        return jsonify({"ok": ok, "m5": _m5_status()}), (200 if ok else 503)

    @app.post("/api/reset")
    def reset():
        if cloud_url:
            return cloud_proxy("/api/v1/reset", body=b"")
        if hasattr(pipe.executor, "reset"):
            pipe.executor.reset()
        return jsonify({"ok": True})

    return app


def main() -> None:
    settings = load_settings()
    app = create_app(settings)
    srv = settings.get("server", {})
    print(f"方言智居 Web 服务: http://{srv.get('host', '127.0.0.1')}:{srv.get('port', 8000)}")
    app.run(host=srv.get("host", "127.0.0.1"), port=srv.get("port", 8000), threaded=True)


if __name__ == "__main__":
    main()