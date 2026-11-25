#!/usr/bin/env python3
"""Repeatedly collect one SFT task until its successful-trajectory target."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "outputs/sft_collections/libero_v0/_summaries/sft_collection_summary.json"


def parse_task(stem: str) -> tuple[str, int]:
    if stem.startswith("libero_90_"):
        return "libero_90", int(stem.removeprefix("libero_90_"))
    for prefix, suite in (("object_", "libero_object"), ("spatial_", "libero_spatial"), ("goal_", "libero_goal")):
        if stem.startswith(prefix):
            return suite, int(stem.removeprefix(prefix))
    raise ValueError(f"Unsupported SFT task stem: {stem}")


def successful_trajectories(stem: str) -> int:
    subprocess.run([sys.executable, "scripts/summarize_sft_collection.py"], cwd=ROOT, check=True)
    suite, task_id = parse_task(stem)
    for task in json.loads(SUMMARY.read_text())["tasks"]:
        if task["suite"] == suite and int(task["task_id"]) == task_id:
            return int(task["metrics"]["final_successful_trajectories"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--target-successes", type=int, default=10)
    # One batch is the safe default for a newly screened task.  Repeating a
    # low-yield task is expensive, so callers must opt in explicitly when a
    # task has passed a small validation batch.
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument("--seeds", default="0,1,10,20,30")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--reasoning-effort", default="medium")
    args = parser.parse_args()

    for batch in range(1, args.max_batches + 1):
        current = successful_trajectories(args.task)
        if current >= args.target_successes:
            print(f"TARGET_REACHED: {args.task} has {current}/{args.target_successes} successes.")
            return 0
        print(f"\\n===== {args.task}: batch {batch}, current {current}/{args.target_successes} =====", flush=True)
        command = [
            "bash", "scripts/collect_libero_sft.sh",
            "--model", args.model,
            "--server-url", args.server_url,
            "--tasks", args.task,
            "--seeds", args.seeds,
            "--max-model-generations", "3",
            "--cuda-visible-devices", "3",
            "--run-label", args.run_label,
            "--max-tokens", "8192",
        ]
        if args.model == "gpt-6.1-sol":
            command += ["--reasoning-effort", args.reasoning_effort]
        else:
            command += ["--temperature", str(args.temperature)]
        status = subprocess.run(command, cwd=ROOT).returncode
        if status:
            print(f"COLLECTION_STOP: collection command failed with exit code {status}.")
            return status
    final = successful_trajectories(args.task)
    print(f"BATCH_LIMIT_REACHED: {args.task} has {final}/{args.target_successes} successes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
