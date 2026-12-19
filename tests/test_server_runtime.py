import json

import dialect_home.server as server_mod


class StubPipeline:
    def __init__(self, settings):
        self.asr_ready = False

    def warm_asr(self):
        self.asr_ready = True


def test_touch_uses_shared_state_and_events_and_never_ignites_gas(monkeypatch):
    from pathlib import Path
    from dialect_home.executor.simulator import SimulatorExecutor
    from dialect_home.understand import CommandLibrary

    class TouchExecutor(SimulatorExecutor):
        def set_touch_callback(self, callback):
            self.touch_callback = callback

    class TouchPipeline(StubPipeline):
        def __init__(self, settings):
            super().__init__(settings)
            self.lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
            self.executor = TouchExecutor()
            self.settings = {"executor": {"type": "simulator"}}

    monkeypatch.setattr(server_mod, "Pipeline", TouchPipeline)
    app = server_mod.create_app({"server": {"prewarm_asr": False}})
    client = app.test_client()
    ex = app.extensions["dialect_pipeline"].executor
    ex.touch_callback({"room": "living_room", "device": "light", "action": "turn_on"})
    state = client.get("/api/state").get_json()
    assert ex.snapshot()["living_room"]["light"]["on"] is True
    assert state["events"][-1]["source"] == "m5_touch"
    result = client.post("/api/m5/touch", json={"room": "living_room", "device": "light", "action": "turn_off"})
    assert result.status_code == 200
    assert ex.snapshot()["living_room"]["light"]["on"] is False
    for payload in [
        {"room": "kitchen", "device": "gas_stove", "action": "turn_on"},
        {"room": "bathroom", "device": "tv", "action": "turn_on"},
        ["invalid"],
    ]:
        assert client.post("/api/m5/touch", json=payload).status_code == 400
    assert ex.snapshot()["kitchen"]["gas_stove"]["on"] is False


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


def test_m5_wireless_lan_poll_audio_and_wifi_config(monkeypatch):
    import numpy as np
    from pathlib import Path
    from dialect_home.executor.simulator import SimulatorExecutor
    from dialect_home.pipeline import PipelineResult
    from dialect_home.understand import CommandLibrary

    class StubPipeLan(StubPipeline):
        def __init__(self, settings):
            super().__init__(settings)
            self.settings = {"executor": {"type": "m5_serial"}}
            self.executor = SimulatorExecutor()
            self.lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
            self.wifi_writes = []
            self.executor.configure_wifi = lambda ssid, pw, host, port=8000: (
                self.wifi_writes.append((ssid, pw, host, port)),
                (True, f"saved {ssid}->{host}:{port}"),
            )[1]

        def process_audio(self, clip, **kwargs):
            self.executor.state["living_room"]["light"]["on"] = True
            return PipelineResult(
                raw_text="帮我开客厅盏灯",
                normalized_text="开客厅灯",
                command={"device": "light", "action": "turn_on", "room": "living_room", "room_name": "客厅", "slots": {}},
                status="executed",
                ok=True,
                feedback="已为你打开客厅的灯",
                timings_ms={"asr": 180.0, "total": 185.0},
            )

    monkeypatch.setattr(server_mod, "Pipeline", StubPipeLan)
    app = server_mod.create_app({"server": {"prewarm_asr": False, "port": 8000}})
    client = app.test_client()

    # 1. M5 Wi-Fi 轮询：首次返回 200 fmt=txt，并把 /healthz 标为 wifi 在线
    r1 = client.get("/api/m5/poll?fmt=txt&ver=0.6.0&ip=192.168.137.42&bat=88&rssi=-48&since=-1")
    assert r1.status_code == 200
    txt = r1.data.decode("utf-8")
    assert "REV=1\n" in txt and "R0=0,60," in txt
    hz = client.get("/healthz").get_json()
    assert hz["m5"]["connected"] is True and hz["m5"]["transport"] == "wifi"
    assert hz["m5"]["wifi_ip"] == "192.168.137.42" and hz["m5"]["battery"] == 88

    # 2. 相同 rev 返回 204 无负载
    assert client.get("/api/m5/poll?fmt=txt&since=1").status_code == 204

    # 3. 无线 POST 原始 int16 PCM 音频直接返回同步文本并触发事件记录
    t = np.linspace(0, 0.3, 4800, dtype=np.float32)
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
    r_aud = client.post("/api/m5/audio?sr=16000&fmt=txt&ip=192.168.137.42&bat=88", data=pcm)
    assert r_aud.status_code == 200
    aud_txt = r_aud.data.decode("utf-8")
    assert "R0=1,60," in aud_txt and "TBODY=已为你打开客厅的灯" in aud_txt
    st = client.get("/api/state").get_json()
    assert st["events"][-1]["source"] == "m5sticks3" and "Wi-Fi" in st["events"][-1]["device_id"]

    # 4. /api/network 与 /api/m5/wifi_config 配网接口
    assert client.get("/api/network").status_code == 200
    r_cfg = client.post("/api/m5/wifi_config", json={"ssid": "Demo24G", "password": "pw", "host": "192.168.137.1"})
    assert r_cfg.status_code == 200 and r_cfg.get_json()["ok"] is True
    assert app.extensions["dialect_pipeline"].wifi_writes == [("Demo24G", "pw", "192.168.137.1", 8000)]


def test_device_direct_rejects_unequipped_room_device(monkeypatch):
    from pathlib import Path
    from dialect_home.executor.simulator import SimulatorExecutor
    from dialect_home.understand import CommandLibrary

    class StubPipeRoomCheck:
        def __init__(self, settings):
            self.settings = settings
            self.lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
            self.executor = SimulatorExecutor(room_devices=self.lib.room_devices)
            self.asr_ready = True

    monkeypatch.setattr(server_mod, "Pipeline", StubPipeRoomCheck)
    app = server_mod.create_app({"server": {"prewarm_asr": False, "port": 8000}})
    client = app.test_client()

    r_bad = client.post("/api/device", json={"room": "bathroom", "device": "tv", "action": "toggle"})
    assert r_bad.status_code == 400
    assert "浴室没有电视" in r_bad.get_json()["error"]

    r_bad2 = client.post("/api/device", json={"room": "kitchen", "device": "ac", "action": "toggle"})
    assert r_bad2.status_code == 400
    assert "厨房没有空调" in r_bad2.get_json()["error"]

    r_ok = client.post("/api/device", json={"room": "kitchen", "device": "socket", "action": "toggle"})
    assert r_ok.status_code == 200
    assert r_ok.get_json()["state"]["kitchen"]["socket"]["on"] is True

    # 模拟煤气灶忘关火告警 & 一键远程关阀
    r_sim = client.post("/api/gas_alert/simulate")
    assert r_sim.status_code == 200
    sim_body = r_sim.get_json()
    assert sim_body["state"]["kitchen"]["gas_stove"]["alert"] is True
    assert len(sim_body["alerts"]) == 1

    r_shut = client.post("/api/device", json={"room": "kitchen", "device": "gas_stove", "action": "turn_off"})
    assert r_shut.status_code == 200
    shut_body = r_shut.get_json()
    assert shut_body["state"]["kitchen"]["gas_stove"]["on"] is False
    assert shut_body["alerts"] == []
