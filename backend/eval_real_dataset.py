"""真实采集集验收：会话成功率、误动作率、抗噪误报率与说话人隔离检查。"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CLEAN_NOISE = {"", "none", "clean", "无", "安静"}


def rate(numerator: int, denominator: int) -> float | None:
    return round(100.0 * numerator / denominator, 1) if denominator else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--split", choices=["train", "test"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    all_records = [json.loads(line) for line in args.metadata.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    records = all_records
    if args.split:
        records = [r for r in records if (r.get("acquisition") or {}).get("split") == args.split]
    annotated = [r for r in records if (r.get("annotation") or {}).get("state") == "annotated"]
    correct = [r for r in annotated if r["annotation"].get("is_correct") is True]
    executed = [r for r in annotated if (r.get("execution") or {}).get("status") == "executed"]
    false_actions = [r for r in executed if r["annotation"].get("is_correct") is False]
    noise = [r for r in annotated
             if str((r.get("acquisition") or {}).get("noise_type", "")).lower() not in CLEAN_NOISE]
    noise_false = [r for r in noise if r.get("intent") != "unknown"]

    sessions = defaultdict(list)
    for rec in annotated:
        acquisition = rec.get("acquisition") or {}
        sessions[acquisition.get("session_id") or rec["sample_id"]].append(rec)
    successful_sessions = sum(all(r["annotation"].get("is_correct") is True for r in rows)
                              for rows in sessions.values())

    speakers = defaultdict(list)
    for rec in annotated:
        speaker = (rec.get("acquisition") or {}).get("speaker_id")
        if speaker:
            speakers[speaker].append(rec)

    by_noise = {}
    for noise_type in sorted({str((r.get("acquisition") or {}).get("noise_type", "")) for r in noise}):
        subset = [r for r in noise
                  if str((r.get("acquisition") or {}).get("noise_type", "")) == noise_type]
        by_noise[noise_type] = {
            "n": len(subset),
            "false_activation_rate": rate(sum(r.get("intent") != "unknown" for r in subset), len(subset)),
        }

    low_confidence_executions = sum(
        float(r.get("confidence", 0)) < float((r.get("execution") or {}).get("threshold", 0.85))
        for r in executed)
    split_overlap = []
    splits = defaultdict(set)
    for rec in all_records:
        acquisition = rec.get("acquisition") or {}
        speaker = acquisition.get("speaker_id")
        split = acquisition.get("split")
        if speaker and split in ("train", "test"):
            splits[split].add(speaker)
    split_overlap = sorted(splits["train"] & splits["test"])

    summary = {
        "metadata": str(args.metadata),
        "split": args.split or "all",
        "samples": len(records),
        "annotated_samples": len(annotated),
        "annotation_coverage": rate(len(annotated), len(records)),
        "command_success_rate": rate(len(correct), len(annotated)),
        "session_success_rate": rate(successful_sessions, len(sessions)),
        "false_action_rate": rate(len(false_actions), len(executed)),
        "noise_false_activation_rate": rate(len(noise_false), len(noise)),
        "noise_samples": len(noise),
        "needs_confirmation_samples": sum(bool(r.get("needs_confirmation")) for r in annotated),
        "low_confidence_executions": low_confidence_executions,
        "speaker_count": len(speakers),
        "speaker_split_overlap": split_overlap,
        "by_noise_type": by_noise,
        "by_speaker": {
            speaker: {
                "n": len(rows),
                "success_rate": rate(sum(r["annotation"].get("is_correct") is True for r in rows), len(rows)),
            }
            for speaker, rows in sorted(speakers.items())
        },
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 2 if split_overlap or low_confidence_executions else 0


if __name__ == "__main__":
    raise SystemExit(main())
