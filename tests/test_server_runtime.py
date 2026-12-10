import json

import dialect_home.server as server_mod


class StubPipeline:
    def __init__(self, settings):
        self.asr_ready = False

    def warm_asr(self):
        self.asr_ready = True


def test_health_and_readiness_reflect_asr_state(monkeypatch):
    monkeypatch.setattr(server_mod, "Pipeline", StubPipeline)
    app = server_mod.create_app({"server": {"prewarm_asr": False}})
    client = app.test_client()

    assert client.get("/healthz").get_json() == {"status": "ok", "asr_ready": False}
    assert client.get("/readyz").status_code == 503

    app.extensions["dialect_pipeline"].warm_asr()
    assert client.get("/healthz").get_json() == {"status": "ok", "asr_ready": True}
    assert client.get("/readyz").status_code == 200


class FakeHeaders:
    def get_content_type(self):
        return "application/json"


class FakeCloudResponse:
    status = 200
    headers = FakeHeaders()

    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload, ensure_ascii=False).encode("utf-8")

    def get_json(self):
        return self.payload

    def get_content_type(self):
        return "application/json"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_web_proxies_text_to_shared_cloud(monkeypatch):
    monkeypatch.setattr(server_mod, "Pipeline", StubPipeline)
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith("/healthz"):
            return FakeCloudResponse({"status": "ok", "engine_ready": True})
        return FakeCloudResponse({"status": "executed", "raw_text": "开灯", "event_id": "e1"})

    monkeypatch.setattr(server_mod.urllib.request, "urlopen", fake_urlopen)
    app = server_mod.create_app({"server": {"prewarm_asr": False,
                                            "cloud_api_url": "http://cloud:8001"}})
    client = app.test_client()

    assert client.get("/healthz").get_json()["cloud_connected"] is True
    response = client.post("/api/text", json={"text": "开灯"})
    assert response.status_code == 200
    assert response.get_json()["event_id"] == "e1"
    assert calls[-1] == "http://cloud:8001/api/v1/web/text"


def test_m5_view_and_resync_endpoints(monkeypatch):
    class StubM5Exec:
        def __init__(self):
            self.views = []
            self.resynced = 0

        def snapshot(self):
            return {"living_room": {"light": {"on": False}}}

        def switch_room(self, view):
            self.views.append(view)
            return True

        def resync_all(self):
            self.resynced += 1
            return True

        def status_dict(self):
            return {"connected": True, "port": "COM14", "last_sync_ok": True, "error": ""}

    class StubPipeWithM5(StubPipeline):
        def __init__(self, settings):
            super().__init__(settings)
            self.settings = {"executor": {"type": "m5_serial"}}
            self.executor = StubM5Exec()

    monkeypatch.setattr(server_mod, "Pipeline", StubPipeWithM5)
    app = server_mod.create_app({"server": {"prewarm_asr": False}})
    client = app.test_client()

    assert client.get("/healthz").get_json()["m5"]["port"] == "COM14"
    assert client.post("/api/m5/view", json={"view": "bad"}).status_code == 400
    r_view = client.post("/api/m5/view", json={"view": "overview"})
    assert r_view.status_code == 200 and r_view.get_json()["ok"] is True
    r_sync = client.post("/api/m5/resync")
    assert r_sync.status_code == 200 and r_sync.get_json()["ok"] is True


def test_device_toggle_tts_notify_events_and_silence_guard(monkeypatch):
    import io
    import wave
    from pathlib import Path
    from dialect_home.executor.simulator import SimulatorExecutor
    from dialect_home.understand import CommandLibrary

    class StubTts:
        enabled = True

    class StubPipeFull(StubPipeline):
        def __init__(self, settings):
            super().__init__(settings)
            self.settings = {"executor": {"type": "simulator"}}
            self.executor = SimulatorExecutor()
            self.lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
            self.tts = StubTts()
            self.notified = []
            self.executor.notify_info = lambda tag, text: (self.notified.append((tag, text)), True)[1]

        def process_audio(self, *args, **kwargs):
            raise AssertionError("静音音频不应调用 ASR")

    monkeypatch.setattr(server_mod, "Pipeline", StubPipeFull)
    app = server_mod.create_app({"server": {"prewarm_asr": False}})
    client = app.test_client()

    # 1. /healthz 暴露 tts_enabled，/api/tts 可切换
    assert client.get("/healthz").get_json()["tts_enabled"] is True
    r_tts = client.post("/api/tts", json={})
    assert r_tts.status_code == 200 and r_tts.get_json()["tts_enabled"] is False
    assert client.get("/healthz").get_json()["tts_enabled"] is False

    # 2. /api/device 一键切换设备并记录到 /api/state events
    r_on = client.post("/api/device", json={"room": "living_room", "device": "light", "action": "toggle"})
    assert r_on.status_code == 200 and r_on.get_json()["ok"] is True
    assert r_on.get_json()["state"]["living_room"]["light"]["on"] is True
    r_off = client.post("/api/device", json={"room": "living_room", "device": "light", "action": "toggle"})
    assert r_off.status_code == 200 and r_off.get_json()["state"]["living_room"]["light"]["on"] is False
    st = client.get("/api/state").get_json()
    assert len(st["events"]) == 2 and st["events"][-1]["source"] == "web_panel"

    # 3. /api/m5/notify 合法/非法 tag 校验
    assert client.post("/api/m5/notify", json={"tag": "listen", "text": "正在聆听..."}).status_code == 200
    assert client.post("/api/m5/notify", json={"tag": "invalid", "text": "x"}).status_code == 400

    # 4. /api/recognize 静音保护（全零 16kHz WAV 直接拒识且不触发 ASR）
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    buf.seek(0)
    r_sil = client.post("/api/recognize", data={"audio": (buf, "silent.wav")}, content_type="multipart/form-data")
    assert r_sil.status_code == 200
    sil_json = r_sil.get_json()
    assert sil_json["status"] == "rejected" and sil_json["backend"] == "silence-guard"
    assert "人声" in sil_json["feedback"]


def test_condition_mic_audio_agc_and_demo_audio_endpoint(monkeypatch):
    import numpy as np
    from dialect_home.audio import AudioClip, condition_mic_audio
    from dialect_home.pipeline import PipelineResult

    # 1. 弱信号语音 + 直流偏置 → 去除直流并安全放大至目标峰值附近
    t = np.linspace(0, 0.5, 8000, dtype=np.float32)
    weak = (0.08 * np.sin(2 * np.pi * 440 * t) + 0.05).astype(np.float32)
    out = condition_mic_audio(AudioClip(weak, 16000))
    assert abs(float(np.mean(out.samples))) < 1e-2
    assert 0.55 <= float(np.max(np.abs(out.samples))) <= 0.80

    # 2. 极低底噪 (<0.015) 不得被 AGC 放大成假语音
    quiet_noise = (0.004 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    out_q = condition_mic_audio(AudioClip(quiet_noise, 16000))
    assert float(np.max(np.abs(out_q.samples))) < 0.01

    # 3. /api/demo_audio 列表 + 音频流 + 走完整 process_audio 链路
    class StubPipeDemo(StubPipeline):
        def __init__(self, settings):
            super().__init__(settings)
            self.seen_clips = []

        def process_audio(self, clip, **kwargs):
            self.seen_clips.append(clip)
            return PipelineResult(
                raw_text="帮我开客厅盏灯",
                normalized_text="开客厅灯",
                status="executed",
                ok=True,
                feedback="已为你打开客厅的灯",
                timings_ms={"asr": 120.0, "total": 125.0},
            )

    monkeypatch.setattr(server_mod, "Pipeline", StubPipeDemo)
    app = server_mod.create_app({"server": {"prewarm_asr": False}})
    client = app.test_client()

    lst = client.get("/api/demo_audio").get_json()["samples"]
    assert len(lst) >= 4 and lst[0]["id"] == "yue02"
    wav_resp = client.get(lst[0]["url"])
    assert wav_resp.status_code == 200 and wav_resp.data[:4] == b"RIFF"
    run_resp = client.post("/api/demo_audio", json={"id": "yue02"})
    assert run_resp.status_code == 200
    body = run_resp.get_json()
    assert body["status"] == "executed" and body["sample_id"] == "yue02"
    assert len(app.extensions["dialect_pipeline"].seen_clips) == 1
