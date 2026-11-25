#!/usr/bin/env python3
"""Conservatively continue SFT collection for tasks with demonstrated success.

Exactly one trajectory is run per round.  After every round the merged
summary is refreshed and the next task is selected again.  Tasks with no
success, weak empirical success rates, or a failure in the current autonomous
session are skipped, so the collector expands useful data rather than spending
many retries on a single difficult task.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "outputs/sft_collections/libero_v0/_summaries/sft_collection_summary.json"
SEEDS = ("0", "1", "10", "20", "30")
MIN_RUNS_FOR_SELECTION = 3
MIN_SUCCESS_RATE = 0.25
STEM_PREFIX = {
    "libero_object": "object",
    "libero_spatial": "spatial",
    "libero_goal": "goal",
    "libero_90": "libero_90",
}


def run(args: list[str]) -> int:
    return subprocess.run(args, cwd=ROOT).returncode


def choose_next(excluded: set[tuple[str, int]]) -> tuple[str, str, int, int] | None:
    if run([sys.executable, "scripts/summarize_sft_collection.py"]) != 0:
        raise RuntimeError("could not refresh the SFT collection summary")
    data = json.loads(SUMMARY.read_text())
    candidates = []
    for task in data["tasks"]:
        metrics = task["metrics"]
        successes = int(metrics["final_successful_trajectories"])
        runs = int(metrics["trajectory_runs"])
        key = (str(task["suite"]), int(task["task_id"]))
        if key in excluded or not 0 < successes < 10 or runs < MIN_RUNS_FOR_SELECTION:
            continue
        # Prefer tasks that have proved reasonably reliable, then the ones
        # nearest the 10-trajectory target.  This keeps collection efficient.
        rate = successes / max(runs, 1)
        if rate < MIN_SUCCESS_RATE:
            continue
        # Include immutable scalar identifiers before the task dictionary so
        # equal rates never make Python attempt to compare dictionaries.
        candidates.append(
            (-rate, -successes, runs, str(task["suite"]), int(task["task_id"]), task)
        )
    if not candidates:
        return None
    _, _, runs, _, _, task = min(candidates)
    # The loop variable is not necessarily the selected candidate.
    successes = int(task["metrics"]["final_successful_trajectories"])
    stem = f"{STEM_PREFIX[task['suite']]}_{task['task_id']}"
    # One seed at a time keeps failures cheap and lets the next selection use
    # the latest measured result.  Cycling stays within the fixed SFT pool.
    count = min(len(SEEDS), 10 - successes)
    start = runs % len(SEEDS)
    del count
    chosen_seed = SEEDS[start]
    return stem, chosen_seed, successes, runs


def collect(task: str, seed: str) -> int:
    command = [
        "bash", "scripts/run_qwen4_sft_collection.sh",
        "--tasks", task,
        "--seeds", seed,
        "--max-model-generations", "3",
    ]
    return run(command)


def main() -> None:
    max_rounds = int(os.environ.get("CAPX_AUTOCOLLECT_MAX_ROUNDS", "30"))
    excluded: set[tuple[str, int]] = set()
    for round_index in range(1, max_rounds + 1):
        selected = choose_next(excluded)
        if selected is None:
            print("AUTOCOLLECT_DONE: no eligible high-success unfinished task remains.")
            return
        task, seed, successes, runs = selected
        suite, task_id = task.rsplit("_", 1)
        before = successes
        print(f"\n===== AUTOCOLLECT {round_index}/{max_rounds}: {task}, seed={seed}, "
              f"current={successes}/10 after {runs} runs =====", flush=True)
        if collect(task, seed) != 0:
            print("AUTOCOLLECT_STOP: collector or upstream model service failed.", flush=True)
            return
        if run([sys.executable, "scripts/summarize_sft_collection.py"]) != 0:
            print("AUTOCOLLECT_STOP: could not refresh summary after collection.", flush=True)
            return
        data = json.loads(SUMMARY.read_text())
        for item in data["tasks"]:
            if item["suite"] == suite and int(item["task_id"]) == int(task_id):
                if int(item["metrics"]["final_successful_trajectories"]) == before:
                    excluded.add((suite, int(task_id)))
                    print(f"AUTOCOLLECT_SKIP: {task} did not succeed this round.", flush=True)
                break
    print(f"AUTOCOLLECT_PAUSE: reached the safety limit of {max_rounds} rounds.", flush=True)


if __name__ == "__main__":
    main()
