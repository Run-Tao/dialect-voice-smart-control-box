import io
import json
import wave
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main


class DummyEngine:
    ready = True
    execute_threshold = 0.85

    def __init__(self):
        self.fail = False
        self.state_value = {"living_room": {"light": {"on": True}}}

    def understand_text(self, text):
        return {"raw_text": text, "normalized_text": text, "status": "executed",
                "feedback": "已执行", "command": {"device": "light"}, "confidence": 0.95}

    def state(self):
        return self.state_value

    def reset(self):
        self.state_value = {}

    def understand(self, wav_path):
        if self.fail:
            raise RuntimeError("engine failure")
        return {
            "sample_id": "", "dialect": "cantonese", "raw_text": "开灯",
            "normalized_text": "开灯", "intent": "device_control",
            "slots": {"location": "living_room", "device": "light", "action": "on"},
            "confidence": 0.95, "status": "executed",
            "needs_confirmation": False, "reply_text": "好嘅",
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "AUDIO_DIR", tmp_path / "audio")
    monkeypatch.setattr(main, "METADATA", tmp_path / "metadata.jsonl")
    engine = DummyEngine()
    monkeypatch.setattr(main, "engine", engine)
    main._events.clear()
    with TestClient(main.app) as test_client:
        yield test_client, engine


def wav_bytes(frames=1600, rate=16000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(b"\0" * (frames * channels * width))
    return buf.getvalue()


def upload(client, data, sample_id="sample-1", **fields):
    form = {"device_id": "test-device", "timestamp": "2026-11-21T00:00:00Z",
            "sample_id": sample_id, **fields}
    return client.post("/api/v1/speech/understand", files={"file": ("a.wav", data, "audio/wav")},
                       data=form)


def test_valid_wav_is_archived(client):
    http, _ = client
    response = upload(http, wav_bytes())
    assert response.status_code == 200
    assert response.json()["sample_id"] == "sample-1"
    assert (main.AUDIO_DIR / "sample-1.wav").exists()


@pytest.mark.parametrize("sample_id", ["../escape", "a/b", "a\\b", "", "x" * 65])
def test_invalid_or_empty_client_sample_id_is_rejected_or_replaced(client, sample_id):
    http, _ = client
    response = upload(http, wav_bytes(), sample_id)
    if sample_id:
        assert response.status_code == 400
    else:
        assert response.status_code == 200


@pytest.mark.parametrize("data", [
    b"not a wav", wav_bytes(rate=8000), wav_bytes(channels=2), wav_bytes(width=1),
    wav_bytes(frames=0), wav_bytes(frames=160001),
])
def test_invalid_wav_format_is_rejected(client, data):
    http, _ = client
    assert upload(http, data).status_code == 400


def test_oversize_upload_is_rejected(client):
    http, _ = client
    response = upload(http, b"R" * (main.MAX_WAV_BYTES + 1))
    assert response.status_code == 413


def test_duplicate_sample_id_is_idempotent_and_does_not_overwrite(client):
    http, _ = client
    first = upload(http, wav_bytes())
    assert first.status_code == 200
    original = (main.AUDIO_DIR / "sample-1.wav").read_bytes()

    repeated = upload(http, wav_bytes())
    assert repeated.status_code == 200
    assert repeated.json() == first.json()
    assert (main.AUDIO_DIR / "sample-1.wav").read_bytes() == original

    assert upload(http, wav_bytes(frames=3200)).status_code == 409
    assert (main.AUDIO_DIR / "sample-1.wav").read_bytes() == original


def test_acquisition_metadata_is_archived(client):
    http, _ = client
    response = upload(http, wav_bytes(), speaker_id="spk-01", session_id="session-01",
                      region="广州", age_group="18-25", speaking_rate="normal",
                      emotion="neutral", noise_type="tv", distance_m=3.0, split="test")
    assert response.status_code == 200
    record = json.loads(main.METADATA.read_text(encoding="utf-8").splitlines()[0])
    assert record["acquisition"] == {
        "session_id": "session-01", "speaker_id": "spk-01", "region": "广州",
        "age_group": "18-25", "speaking_rate": "normal", "emotion": "neutral",
        "noise_type": "tv", "distance_m": 3.0, "split": "test",
    }
    assert record["execution"] == {
        "status": "executed", "needs_confirmation": False, "threshold": 0.85,
    }


def test_engine_failure_removes_orphan_wav(client):
    http, engine = client
    engine.fail = True
    assert upload(http, wav_bytes()).status_code == 500
    assert not (main.AUDIO_DIR / "sample-1.wav").exists()


def test_metadata_failure_removes_orphan_wav(client, monkeypatch, tmp_path):
    http, _ = client
    monkeypatch.setattr(main, "METADATA", tmp_path)
    assert upload(http, wav_bytes()).status_code == 500
    assert not (main.AUDIO_DIR / "sample-1.wav").exists()
    assert main._events == []


def test_m5_upload_is_visible_in_shared_state(client):
    http, _ = client
    assert upload(http, wav_bytes(), device_id="m5-001").status_code == 200
    state = http.get("/api/v1/state").json()
    assert state["events"][0]["source"] == "m5sticks3"
    assert state["events"][0]["device_id"] == "m5-001"
    assert state["state"]["living_room"]["light"]["on"] is True


def test_web_text_and_reset_share_cloud_state(client):
    http, _ = client
    response = http.post("/api/v1/web/text", json={"text": "开灯"})
    assert response.status_code == 200
    event_id = response.json()["event_id"]
    assert http.get("/api/v1/state").json()["events"][0]["event_id"] == event_id
    assert http.post("/api/v1/reset").status_code == 200
    assert http.get("/api/v1/state").json()["events"] == []


def test_cloud_contract_includes_reply_and_command():
    from asr_nlu_pipeline import CloudEngine

    adapter = CloudEngine(".")
    command = {"device": "light", "action": "turn_off", "room": "living_room",
               "room_name": "客厅", "slots": {}, "confidence": 1.0}
    adapter._pipeline = SimpleNamespace(
        lib=SimpleNamespace(devices={"light": {"name": "灯"}}),
        process_wav=lambda path: SimpleNamespace(
            command=command, language="yue", raw_text="熄灯", normalized_text="熄灯",
            status="executed", needs_confirmation=False, feedback="已关闭客厅的灯",
            error="", timings_ms={"total": 1.0}))
    result = adapter.understand("unused.wav")
    assert result["reply_text"] == "好嘅，已经帮你熄咗客厅灯"
    assert result["command"] == command


def test_unexecuted_command_does_not_claim_success():
    from asr_nlu_pipeline import CloudEngine

    adapter = CloudEngine(".")
    command = {"device": "curtain", "action": "open", "room": "living_room",
               "room_name": "客厅", "slots": {}, "confidence": 1.0}
    adapter._pipeline = SimpleNamespace(
        lib=SimpleNamespace(devices={"curtain": {"name": "窗帘"}}),
        process_wav=lambda path: SimpleNamespace(
            command=command, language="yue", raw_text="开窗帘", normalized_text="开窗帘",
            status="unsupported", needs_confirmation=False, feedback="非核心命令，未执行",
            error="", timings_ms={}))
    assert adapter.understand("unused.wav")["reply_text"] == "非核心命令，未执行"


def test_duplicate_m5_retry_does_not_duplicate_history(client):
    http, _ = client
    upload(http, wav_bytes())
    upload(http, wav_bytes())
    events = http.get("/api/v1/state").json()["events"]
    assert len(events) == 1
