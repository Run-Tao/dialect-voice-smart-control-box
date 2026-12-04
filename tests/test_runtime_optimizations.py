import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import dialect_home.pipeline as pipeline_mod
from dialect_home.asr.mock import MockBackend
from dialect_home.audio import AudioClip, save_wav
from dialect_home.executor.simulator import SimulatorExecutor
from dialect_home.pipeline import Pipeline, load_settings
from dialect_home.tts import Tts


def _settings(tmp_path):
    s = load_settings()
    s["asr"]["backend"] = "mock"
    s["understand"]["command_profile"] = "full"
    s["tts"]["enabled"] = False
    s["logging"]["interactions_file"] = str(tmp_path / "interactions.jsonl")
    return s


def test_text_path_does_not_build_asr_and_warms_once(tmp_path, monkeypatch):
    calls = []

    def fake_build(cfg, models_dir):
        calls.append(models_dir)
        return MockBackend()

    monkeypatch.setattr(pipeline_mod, "build_asr", fake_build)
    pipe = Pipeline(_settings(tmp_path), executor=SimulatorExecutor(),
                    tts=Tts(enabled=False))

    assert not pipe.asr_ready
    assert calls == []
    pipe.process_text("冷气较低两度")
    assert calls == []

    pipe.warm_asr()
    pipe.warm_asr()
    assert calls and len(calls) == 1
    assert pipe.asr_ready


def test_pipeline_normalizes_once_per_text_request(tmp_path, monkeypatch):
    pipe = Pipeline(_settings(tmp_path), asr=MockBackend(),
                    executor=SimulatorExecutor(), tts=Tts(enabled=False))
    original = pipeline_mod.normalize
    calls = []

    def counted(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(pipeline_mod, "normalize", counted)
    result = pipe.process_text("冷气较低两度")

    assert result.ok
    assert len(calls) == 1


def test_concurrent_wav_requests_keep_source_isolated(tmp_path):
    pipe = Pipeline(_settings(tmp_path), asr=MockBackend(),
                    executor=SimulatorExecutor(), tts=Tts(enabled=False))
    cases = {
        tmp_path / "one.wav": "打开客厅的灯",
        tmp_path / "two.wav": "关上卧室窗帘",
    }
    for path, text in cases.items():
        save_wav(path, AudioClip(samples=np.zeros(1600, dtype=np.float32)))
        path.with_suffix(".txt").write_text(text, encoding="utf-8")

    def run(path):
        return path, pipe.process_wav(path).raw_text

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(20):
            for path, text in pool.map(run, cases):
                assert text == cases[path]


def test_tts_uses_one_bounded_worker():
    tts = Tts(enabled=True, queue_size=2)
    calls = []
    started = threading.Event()
    gate = threading.Event()
    done = threading.Event()

    def fake_speak(text):
        calls.append(text)
        started.set()
        gate.wait(2)
        if len(calls) == 3:
            done.set()

    tts._speak_local = fake_speak
    tts.speak("一")
    assert started.wait(2)
    tts.speak("二")
    tts.speak("三")
    gate.set()

    assert done.wait(2)
    workers = [t for t in threading.enumerate()
               if t.name == "tts-worker" and t.is_alive()]
    assert len(workers) == 1
    assert calls == ["一", "二", "三"]