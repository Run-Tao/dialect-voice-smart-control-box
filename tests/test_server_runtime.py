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
