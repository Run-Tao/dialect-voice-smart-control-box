import pytest

from dialect_home.asr.mock import MockBackend
from dialect_home.executor.simulator import SimulatorExecutor
from dialect_home.pipeline import Pipeline, load_settings
from dialect_home.tts import Tts
from dialect_home.understand import Command


def _pipe(tmp_path, profile="core"):
    settings = load_settings()
    settings["asr"]["backend"] = "mock"
    settings["tts"]["enabled"] = False
    settings["understand"]["command_profile"] = profile
    settings["logging"]["interactions_file"] = str(tmp_path / "interactions.jsonl")
    return Pipeline(settings, asr=MockBackend(), executor=SimulatorExecutor(),
                    tts=Tts(enabled=False))


@pytest.mark.parametrize("text,device,action", [
    ("打开客厅的灯", "light", "turn_on"),
    ("关掉客厅的灯", "light", "turn_off"),
    ("打开客厅空调", "ac", "turn_on"),
    ("关掉客厅空调", "ac", "turn_off"),
    ("打开客厅风扇", "fan", "turn_on"),
    ("关掉客厅风扇", "fan", "turn_off"),
])
def test_core_profile_allows_only_six_demo_commands(tmp_path, text, device, action):
    pipe = _pipe(tmp_path)
    result = pipe.process_text(text)
    assert result.command["device"] == device
    assert result.command["action"] == action
    assert result.status == "executed"
    assert result.ok


def test_core_profile_blocks_extension_command_without_state_change(tmp_path):
    pipe = _pipe(tmp_path)
    result = pipe.process_text("打开客厅窗帘")
    assert result.command["device"] == "curtain"
    assert result.status == "unsupported"
    assert not result.ok
    assert pipe.executor.state["living_room"]["curtain"]["open"] is False


def test_full_profile_keeps_extension_commands_available(tmp_path):
    pipe = _pipe(tmp_path, profile="full")
    result = pipe.process_text("打开客厅窗帘")
    assert result.status == "executed"
    assert pipe.executor.state["living_room"]["curtain"]["open"] is True


def test_low_confidence_command_is_not_executed(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path)
    command = Command(device="light", action="turn_on", room="living_room",
                      room_name="客厅", confidence=0.80, matched_text="打开客厅的灯")
    monkeypatch.setattr(pipe.understander, "parse_normalized", lambda text: command)
    result = pipe.process_text("打开客厅的灯")
    assert result.status == "needs_confirmation"
    assert result.needs_confirmation
    assert not result.ok
    assert pipe.executor.state["living_room"]["light"]["on"] is False
