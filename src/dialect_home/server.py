"""Flask Web 服务：浏览器录音识别 + 设备状态面板 + 文本调试。"""
from __future__ import annotations

from collections import deque
import inspect
import json
import socket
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
LAN_ROOM_ORDER = ("living_room", "bedroom", "kitchen", "bathroom", "study")
M5_WIFI_TTL_SECONDS = 8.0
sys.path.insert(0, str(ROOT / "src"))

from dialect_home.audio import AudioClip, condition_mic_audio, load_wav, to_mono_16k  # noqa: E402
from dialect_home.pipeline import Pipeline, PipelineResult, load_settings  # noqa: E402
from dialect_home.understand import Command  # noqa: E402


def _detect_lan_ips() -> list[str]:
    """收集本机可用局域网 IPv4（排除回环、链路本地与虚拟代理段 198.18.*）。"""
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if (ip.startswith(("127.", "169.254.", "198.18.", "0."))
                    or ip in ips):
                continue
            ips.append(ip)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            primary = s.getsockname()[0]
            if primary and not primary.startswith(("127.", "169.254.", "198.18.")):
                if primary in ips:
                    ips.remove(primary)
                ips.insert(0, primary)
    except OSError:
        pass
    return ips


def _sanitize_kv(text: str, max_chars: int = 64) -> str:
    return str(text or "").replace("\r", " ").replace("\n", " ").strip()[:max_chars]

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
    app.json.sort_keys = False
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

    lan_lock = threading.Lock()
    lan_state = {
        "rev": 1,
        "view": "living_room",
        "toast_id": 0,
        "toast_tag": "",
        "toast_title": "",
        "toast_body": "",
        "wifi_ip": "",
        "wifi_rssi": None,
        "battery": None,
        "version": "",
        "last_seen": 0.0,
        "wifi_mic_state": "idle",
    }

    def _bump_lan(*, view: str | None = None, toast_tag: str | None = None,
                  toast_title: str | None = None, toast_body: str | None = None) -> None:
        with lan_lock:
            lan_state["rev"] += 1
            if view is not None:
                lan_state["view"] = view
            if toast_body is not None:
                lan_state["toast_id"] += 1
                lan_state["toast_tag"] = toast_tag or "ok"
                lan_state["toast_title"] = _sanitize_kv(toast_title or "", 32)
                lan_state["toast_body"] = _sanitize_kv(toast_body, 64)

    def _bump_from_result(result_dict: dict) -> None:
        status = result_dict.get("status", "rejected")
        cmd = result_dict.get("command") or {}
        fb = result_dict.get("feedback") or result_dict.get("error") or ""
        if status == "executed":
            dev = cmd.get("device", "")
            act = cmd.get("action", "")
            room = cmd.get("room") or "living_room"
            room_name = cmd.get("room_name") or ""
            if dev == "scene":
                view = {"home": "living_room", "movie": "living_room",
                        "sleep": "bedroom", "away": "overview"}.get(act, "overview")
                _bump_lan(view=view, toast_tag="scene", toast_title="场景模式", toast_body=fb)
            elif dev == "all" and act == "turn_off":
                scope = (cmd.get("slots") or {}).get("scope", "house")
                view = room if scope == "room" else "overview"
                title = f"{room_name} · 全部关闭" if scope == "room" else "全屋总控"
                _bump_lan(view=view, toast_tag="warn", toast_title=title, toast_body=fb)
            else:
                dev_cn = {"light": "灯", "ac": "空调", "curtain": "窗帘",
                          "tv": "电视", "fan": "风扇", "socket": "插座",
                          "gas_stove": "煤气灶"}.get(dev, dev)
                _bump_lan(view=room, toast_tag="ok",
                          toast_title=f"{room_name} · {dev_cn}", toast_body=fb)
        else:
            raw = (result_dict.get("raw_text") or fb or "未识别").strip()
            prefix = {"rejected": "未识别: ", "needs_confirmation": "待确认: ",
                      "unsupported": "未开放: ", "failed": "失败: "}.get(status, "")
            tag = "err" if status == "failed" else "warn"
            _bump_lan(toast_tag=tag, toast_title="未执行 · 提示", toast_body=prefix + raw)

    def _build_lan_snapshot() -> tuple[dict, str]:
        ex = getattr(pipe, "executor", None)
        snap = ex.snapshot() if (ex is not None and hasattr(ex, "snapshot")) else {}
        rooms_json = []
        room_lines = []
        for idx, rkey in enumerate(LAN_ROOM_ORDER):
            devs = snap.get(rkey) or {}
            l = devs.get("light") or {}
            a = devs.get("ac") or {}
            c = devs.get("curtain") or {}
            t = devs.get("tv") or {}
            f = devs.get("fan") or {}
            s = devs.get("socket") or {}
            vals = (
                1 if l.get("on") else 0, int(l.get("brightness", 60)),
                1 if a.get("on") else 0, int(a.get("temp", 26)),
                1 if c.get("open") else 0,
                1 if t.get("on") else 0, int(t.get("channel", 1)), int(t.get("volume", 20)),
                1 if f.get("on") else 0, int(f.get("speed", 1)),
                1 if s.get("on") else 0,
            )
            rooms_json.append({
                "room": rkey,
                "l": [vals[0], vals[1]],
                "a": [vals[2], vals[3]],
                "c": vals[4],
                "t": [vals[5], vals[6], vals[7]],
                "f": [vals[8], vals[9]],
                "s": vals[10],
            })
            room_lines.append(f"R{idx}=" + ",".join(str(v) for v in vals))
        with lan_lock:
            meta = {
                "rev": lan_state["rev"],
                "view": lan_state["view"],
                "toast_id": lan_state["toast_id"],
                "toast_tag": lan_state["toast_tag"],
                "toast_title": lan_state["toast_title"],
                "toast_body": lan_state["toast_body"],
            }
        payload = {**meta, "rooms": rooms_json}
        gas = (snap.get("kitchen") or {}).get("gas_stove") or {}
        gas_on = 1 if gas.get("on") else 0
        gas_alert = 1 if (gas.get("on") and gas.get("alert")) else 0
        txt_lines = [
            f"REV={meta['rev']}",
            f"VIEW={meta['view']}",
            f"TID={meta['toast_id']}",
            f"TTAG={meta['toast_tag']}",
            f"TTITLE={meta['toast_title']}",
            f"TBODY={meta['toast_body']}",
            f"GAS={gas_on},{gas_alert}",
            *room_lines,
        ]
        return payload, "\n".join(txt_lines) + "\n"

    def _touch_wifi_client() -> str:
        ip = (request.args.get("ip") or request.remote_addr or "").strip()
        ver = (request.args.get("ver") or "").strip()
        bat_raw = request.args.get("bat")
        rssi_raw = request.args.get("rssi")
        with lan_lock:
            lan_state["last_seen"] = time.monotonic()
            if ip:
                lan_state["wifi_ip"] = ip
            if ver:
                lan_state["version"] = ver
            if bat_raw is not None:
                try:
                    b = int(bat_raw)
                    if 0 <= b <= 100:
                        lan_state["battery"] = b
                except ValueError:
                    pass
            if rssi_raw is not None:
                try:
                    lan_state["wifi_rssi"] = int(rssi_raw)
                except ValueError:
                    pass
            return lan_state["wifi_ip"] or ip

    def _m5_status(*, probe: bool = False) -> dict | None:
        ex = getattr(pipe, "executor", None)
        fn = getattr(ex, "status_dict", None)
        usb = None
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                usb = fn(probe=probe) if "probe" in sig.parameters else fn()
            except (TypeError, ValueError):
                usb = fn()
        with lan_lock:
            wifi_online = (time.monotonic() - lan_state["last_seen"]) < M5_WIFI_TTL_SECONDS
            wifi_info = {
                "wifi_online": wifi_online,
                "wifi_ip": lan_state["wifi_ip"] if wifi_online else "",
                "wifi_rssi": lan_state["wifi_rssi"] if wifi_online else None,
                "battery": lan_state["battery"] if wifi_online else None,
                "wifi_view": lan_state["view"],
                "wifi_mic_state": lan_state["wifi_mic_state"],
            }
        if usb is None and not wifi_online:
            return None
        base = dict(usb or {})
        usb_connected = bool(base.get("connected", False))
        if wifi_online and usb_connected:
            transport = "wifi+usb"
        elif wifi_online:
            transport = "wifi"
        elif usb_connected:
            transport = "usb"
        else:
            transport = "offline"
        base["connected"] = usb_connected or wifi_online
        base["usb_connected"] = usb_connected
        base["transport"] = transport
        base["wifi_online"] = wifi_online
        base["wifi_ip"] = wifi_info["wifi_ip"]
        base["wifi_rssi"] = wifi_info["wifi_rssi"]
        base["battery"] = wifi_info["battery"]
        if not base.get("current_view"):
            base["current_view"] = wifi_info["wifi_view"]
        if wifi_info["wifi_mic_state"] != "idle":
            base["mic_state"] = wifi_info["wifi_mic_state"]
        elif "mic_state" not in base:
            base["mic_state"] = "idle"
        if wifi_online and not usb_connected:
            base["last_sync_ok"] = True
            base["error"] = ""
        return base

    events_lock = threading.Lock()
    recent_events: deque[dict] = deque(maxlen=20)
    event_seq = [0]
    gas_alert_notified = [False]

    def _collect_alerts() -> list[dict]:
        ex = getattr(pipe, "executor", None)
        fn = getattr(ex, "active_alerts", None)
        alerts = fn() if callable(fn) else []
        has_gas = any(a.get("type") == "gas_stove" for a in alerts)
        if has_gas and not gas_alert_notified[0]:
            gas_alert_notified[0] = True
            msg = alerts[0].get("message", "厨房煤气灶仍未关闭，请及时远程关阀")
            _bump_lan(view="kitchen", toast_tag="err", toast_title="煤气灶关闭提醒", toast_body=msg[:48])
            notify_fn = getattr(ex, "notify_info", None)
            if callable(notify_fn):
                notify_fn("err", "提醒：厨房煤气灶未关闭，请远程关阀")
        elif not has_gas:
            gas_alert_notified[0] = False
        return alerts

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
        rdict = result.to_dict()
        _bump_from_result(rdict)
        _record_event(rdict, "m5sticks3", device_id=dev_id)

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
            _bump_from_result(data)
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
        _bump_from_result(data)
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
        _bump_from_result(data)
        data["event_id"] = _record_event(data, "web_text")
        return jsonify(data)

    @app.post("/api/device")
    def device_direct(payload=None, *, source="web_panel"):
        payload = (request.get_json(silent=True) or {}) if payload is None else payload
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "error": "请求体必须是 JSON 对象"}), 400
        room = str(payload.get("room", "")).strip()
        device = str(payload.get("device", "")).strip()
        action = str(payload.get("action", "toggle")).strip()
        lib = getattr(pipe, "lib", None)
        if lib is None or room not in lib.rooms or device not in lib.devices or device in ("all", "scene"):
            return jsonify({"ok": False, "error": f"不支持的房间或设备: {room}/{device}"}), 400
        if not lib.room_has_device(room, device):
            rname = lib.rooms[room]["name"]
            dname = lib.devices[device]["name"]
            return jsonify({"ok": False, "error": f"{rname}没有{dname}，无法控制"}), 400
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
        if source == "m5_touch" and device == "gas_stove" and action != "turn_off":
            return jsonify({"ok": False, "error": "外屏仅支持关闭煤气灶，请到厨房手动点火"}), 400
        room_name = lib.rooms[room]["name"]
        slots = {"source": "local_knob"} if (device == "gas_stove" and action == "turn_on") else {}
        cmd = Command(
            device=device,
            action=action,
            room=room,
            room_name=room_name,
            slots=slots,
            confidence=1.0,
            matched_text=f"{room_name}{lib.devices[device]['name']}:{action}",
        )
        t0 = time.perf_counter()
        res = pipe.executor.execute(cmd, actions[action])
        exec_ms = round((time.perf_counter() - t0) * 1000, 1)
        result_dict = {
            "raw_text": f"[{'外屏触控' if source == 'm5_touch' else '面板点击'}] {room_name}{lib.devices[device]['name']}",
            "normalized_text": cmd.matched_text,
            "command": cmd.to_dict(),
            "ok": res.ok,
            "status": "executed" if res.ok else "failed",
            "feedback": res.message,
            "timings_ms": {"exec": exec_ms, "total": exec_ms},
        }
        eid = _record_event(result_dict, source)
        _bump_from_result(result_dict)
        return jsonify({
            "ok": res.ok,
            "event_id": eid,
            "result": result_dict,
            "state": pipe.executor.snapshot(),
            "alerts": _collect_alerts(),
            "m5": _m5_status(),
        })

    def handle_touch_action(payload):
        with app.app_context():
            response = device_direct(payload, source="m5_touch")
            if isinstance(response, tuple):
                data = response[0].get_json()
                notify = getattr(pipe.executor, "notify_info", None)
                if callable(notify):
                    notify("warn", data.get("error", "触控操作未执行"))

    touch_setter = getattr(getattr(pipe, "executor", None), "set_touch_callback", None)
    if callable(touch_setter):
        touch_setter(handle_touch_action)

    @app.post("/api/m5/touch_calibrate")
    def touch_calibrate():
        calibrate = getattr(getattr(pipe, "executor", None), "calibrate_touch", None)
        if not callable(calibrate):
            return jsonify({"ok": False, "error": "当前执行器不支持外屏校准"}), 400
        ok = calibrate()
        return jsonify({"ok": ok}), (200 if ok else 503)

    @app.get("/api/m5/touch_status")
    def touch_status():
        status_fn = getattr(getattr(pipe, "executor", None), "touch_status", None)
        if not callable(status_fn):
            return jsonify({"ok": False, "error": "当前执行器不支持触控状态查询"}), 400
        state = status_fn()
        return jsonify(state), (200 if state.get("ok") else 503)

    @app.post("/api/m5/touch")
    def touch_device_wifi():
        # Wi-Fi uses the same validation and state owner as USB touch events.
        return device_direct(request.get_json(silent=True) or {}, source="m5_touch")

    @app.post("/api/gas_alert/simulate")
    def simulate_gas_alert():
        ex = getattr(pipe, "executor", None)
        fn = getattr(ex, "simulate_gas_forgot_alert", None)
        if not callable(fn):
            return jsonify({"ok": False, "error": "当前执行器不支持煤气灶告警模拟"}), 400
        snap = fn(18)
        gas_alert_notified[0] = False
        alerts = _collect_alerts()
        msg = alerts[0]["message"] if alerts else "厨房煤气灶仍未关闭，请及时远程关阀"
        tts = getattr(pipe, "tts", None)
        if tts is not None:
            try:
                tts.speak("安全提醒，厨房煤气灶尚未关闭，请及时远程关闭安全阀")
            except Exception:
                pass
        result_dict = {
            "raw_text": "[安全传感器] 厨房煤气灶超时未关火",
            "normalized_text": "厨房煤气灶超时告警",
            "command": {"device": "gas_stove", "action": "alert", "room": "kitchen", "room_name": "厨房", "slots": {}},
            "ok": False,
            "status": "needs_confirmation",
            "feedback": msg,
            "timings_ms": {"total": 0.5},
        }
        eid = _record_event(result_dict, "web_panel")
        return jsonify({
            "ok": True,
            "event_id": eid,
            "result": result_dict,
            "state": snap,
            "alerts": alerts,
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
        _bump_lan(toast_tag=tag, toast_title=("提示" if tag == "warn" else ""), toast_body=text[:48])
        fn = getattr(pipe.executor, "notify_info", None)
        ok = fn(tag, text[:48]) if callable(fn) else True
        return jsonify({"ok": bool(ok), "m5": _m5_status()})

    @app.get("/api/network")
    def network_info():
        srv = settings.get("server", {})
        return jsonify({
            "lan_ips": _detect_lan_ips(),
            "port": int(srv.get("port", 8000)),
            "m5": _m5_status(),
        })

    @app.get("/api/m5/poll")
    def m5_lan_poll():
        _touch_wifi_client()
        since_raw = request.args.get("since")
        fmt = request.args.get("fmt", "json")
        with lan_lock:
            cur_rev = lan_state["rev"]
        if since_raw is not None:
            try:
                if int(since_raw) == cur_rev:
                    return Response(status=204)
            except ValueError:
                pass
        payload, txt = _build_lan_snapshot()
        if fmt == "txt":
            return Response(txt, status=200, content_type="text/plain; charset=utf-8")
        return jsonify(payload)

    @app.post("/api/m5/audio")
    def m5_lan_audio():
        ip = _touch_wifi_client()
        fmt = request.args.get("fmt", "json")
        sr = int(request.args.get("sr", "16000") or 16000)
        raw_body = request.get_data()
        if not raw_body:
            return jsonify({"error": "空音频请求"}), 400
        with lan_lock:
            lan_state["wifi_mic_state"] = "processing"
        try:
            t0 = time.perf_counter()
            if raw_body[:4] == b"RIFF":
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                    fp.write(raw_body)
                    tmp = fp.name
                try:
                    clip = load_wav(tmp)
                finally:
                    Path(tmp).unlink(missing_ok=True)
            else:
                n_bytes = (len(raw_body) // 2) * 2
                pcm = np.frombuffer(raw_body[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0
                clip = to_mono_16k(pcm, sr)
            load_ms = (time.perf_counter() - t0) * 1000
            rms = float(np.sqrt(np.mean(np.square(clip.samples)))) if len(clip.samples) else 0.0
            dev_label = f"Wi-Fi · {ip}" if ip else "Wi-Fi"
            if len(clip.samples) == 0 or rms < SILENCE_RMS_THRESHOLD:
                res = PipelineResult(
                    raw_text="",
                    backend="m5-wifi-silence",
                    status="rejected",
                    error="未检测到有效人声",
                    feedback="未检测到有效人声，请靠近 M5StickS3 再说一次",
                    timings_ms={"load": round(load_ms, 1), "audio_s": round(clip.duration, 2), "total": round(load_ms, 1)},
                )
                rdict = res.to_dict()
            else:
                clip = condition_mic_audio(clip)
                result = pipe.process_audio(clip, _load_ms=load_ms)
                result.timings_ms["audio_s"] = round(clip.duration, 2)
                rdict = result.to_dict()
            _bump_from_result(rdict)
            _record_event(rdict, "m5sticks3", device_id=dev_label)
            payload, txt = _build_lan_snapshot()
            if fmt == "txt":
                return Response(txt, status=200, content_type="text/plain; charset=utf-8")
            return jsonify({"result": rdict, "sync": payload})
        finally:
            with lan_lock:
                lan_state["wifi_mic_state"] = "idle"

    @app.post("/api/m5/wifi_config")
    def m5_wifi_config():
        payload = request.get_json(silent=True) or {}
        ssid = str(payload.get("ssid", "")).strip()
        password = str(payload.get("password", ""))
        host = str(payload.get("host", "")).strip()
        port = int(payload.get("port", settings.get("server", {}).get("port", 8000)))
        if not host:
            ips = _detect_lan_ips()
            host = ips[0] if ips else ""
        fn = getattr(pipe.executor, "configure_wifi", None)
        if not callable(fn):
            return jsonify({"ok": False, "error": "当前执行器不支持通过 USB 写入 Wi-Fi 配置"}), 400
        ok, msg = fn(ssid, password, host, port)
        return jsonify({"ok": ok, "message": msg, "host": host, "port": port, "m5": _m5_status()}), (200 if ok else 503)

    @app.get("/api/state")
    def state():
        if cloud_url:
            return cloud_proxy("/api/v1/state", timeout=5)
        snap = pipe.executor.snapshot()
        with events_lock:
            ev_list = list(recent_events)
        payload = {
            "state": snap,
            "alerts": _collect_alerts(),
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
        _bump_lan(view=view)
        fn = getattr(pipe.executor, "switch_room", None)
        m5_st = _m5_status()
        usb_ok = fn(view) if (callable(fn) and (m5_st or {}).get("usb_connected", True)) else False
        wifi_ok = bool((m5_st or {}).get("wifi_online", False))
        ok = usb_ok or wifi_ok
        if not callable(fn) and not wifi_ok:
            return jsonify({"ok": False, "error": "当前执行器未连接 M5StickS3"}), 400
        return jsonify({"ok": ok, "view": view, "m5": _m5_status()}), (200 if ok else 503)

    @app.post("/api/m5/resync")
    def m5_resync():
        _bump_lan(view="overview")
        fn = getattr(pipe.executor, "resync_all", None)
        m5_st = _m5_status()
        usb_ok = fn() if (callable(fn) and (m5_st or {}).get("usb_connected", True)) else False
        wifi_ok = bool((m5_st or {}).get("wifi_online", False))
        ok = usb_ok or wifi_ok
        if not callable(fn) and not wifi_ok:
            return jsonify({"ok": False, "error": "当前执行器不支持 M5 重同步"}), 400
        return jsonify({"ok": ok, "m5": _m5_status()}), (200 if ok else 503)

    @app.post("/api/reset")
    def reset():
        if cloud_url:
            return cloud_proxy("/api/v1/reset", body=b"")
        if hasattr(pipe.executor, "reset"):
            pipe.executor.reset()
        _bump_lan(view="living_room", toast_tag="info", toast_title="", toast_body="虚拟家居状态已重置")
        return jsonify({"ok": True})

    return app


def main() -> None:
    settings = load_settings()
    app = create_app(settings)
    srv = settings.get("server", {})
    host = srv.get("host", "0.0.0.0")
    port = int(srv.get("port", 8000))
    print(f"方言智居 Web 服务: http://127.0.0.1:{port} (监听 {host}:{port})")
    for ip in _detect_lan_ips():
        print(f"局域网访问地址 (供 M5StickS3 无线连接): http://{ip}:{port}")
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
