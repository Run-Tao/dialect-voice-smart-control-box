"""Flask Web 服务：浏览器录音识别 + 设备状态面板 + 文本调试。"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
MAX_TEXT_LENGTH = 512
sys.path.insert(0, str(ROOT / "src"))

from dialect_home.audio import load_wav  # noqa: E402
from dialect_home.pipeline import Pipeline, load_settings  # noqa: E402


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
        return jsonify({"status": "ok", "asr_ready": pipe.asr_ready})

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
            result = pipe.process_audio(clip, _load_ms=load_ms, _wav_path=tmp)
            return jsonify(result.to_dict())
        finally:
            Path(tmp).unlink(missing_ok=True)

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
        return jsonify(result.to_dict())

    @app.get("/api/state")
    def state():
        if cloud_url:
            return cloud_proxy("/api/v1/state", timeout=5)
        snap = pipe.executor.snapshot()
        return jsonify({"state": snap, "executor": pipe.settings["executor"]["type"]})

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