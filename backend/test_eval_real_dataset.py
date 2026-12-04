import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("eval_real_dataset.py")


def _record(sample_id, correct, *, intent="device_control", status="executed",
            speaker="spk-1", session="s1", split="test", noise="tv", confidence=0.95):
    return {
        "sample_id": sample_id,
        "intent": intent,
        "confidence": confidence,
        "needs_confirmation": False,
        "acquisition": {"speaker_id": speaker, "session_id": session,
                        "split": split, "noise_type": noise},
        "execution": {"status": status, "threshold": 0.85},
        "annotation": {"state": "annotated", "is_correct": correct},
    }


def _run(tmp_path, records, *args):
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                        encoding="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), str(metadata), *args],
                          capture_output=True, text=True, encoding="utf-8")


def test_real_dataset_metrics(tmp_path):
    records = [
        _record("a", True),
        _record("b", False, intent="unknown", status="rejected"),
        _record("c", False, speaker="spk-2", session="s2", noise="clean"),
    ]
    result = _run(tmp_path, records, "--split", "test")
    assert result.returncode == 0
    summary = json.loads(result.stdout)
    assert summary["command_success_rate"] == 33.3
    assert summary["session_success_rate"] == 0.0
    assert summary["false_action_rate"] == 50.0
    assert summary["noise_false_activation_rate"] == 50.0
    assert summary["low_confidence_executions"] == 0


def test_speaker_overlap_and_low_confidence_execution_fail(tmp_path):
    records = [
        _record("a", True, split="train"),
        _record("b", True, split="test", confidence=0.80),
    ]
    result = _run(tmp_path, records, "--split", "test")
    assert result.returncode == 2
    summary = json.loads(result.stdout)
    assert summary["speaker_split_overlap"] == ["spk-1"]
    assert summary["low_confidence_executions"] == 1
