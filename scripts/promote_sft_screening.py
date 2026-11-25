#!/usr/bin/env python3
"""Copy successful screening runs into the formal SFT collection root."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_task(stem: str) -> tuple[str, int]:
    if stem.startswith("libero_90_"):
        return "libero_90", int(stem.removeprefix("libero_90_"))
    for prefix, suite in (("object_", "libero_object"), ("spatial_", "libero_spatial"), ("goal_", "libero_goal")):
        if stem.startswith(prefix):
            return suite, int(stem.removeprefix(prefix))
    raise ValueError(f"Unsupported task stem: {stem}")


def is_accepted(run_dir: Path) -> bool:
    for record_path in run_dir.rglob("sft_record.json"):
        try:
            if json.loads(record_path.read_text()).get("accepted_for_sft", False):
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--source-root", default="outputs/sft_screening/libero_v1")
    parser.add_argument("--destination-root", default="outputs/sft_collections/libero_v0")
    args = parser.parse_args()

    suite, task_id = parse_task(args.task)
    source_task = Path(args.source_root) / suite / f"task_{task_id:02d}"
    destination_task = Path(args.destination_root) / suite / f"task_{task_id:02d}"
    if not source_task.is_dir():
        raise FileNotFoundError(source_task)

    promoted = 0
    for run_dir in sorted(source_task.glob("seed_*/run_*")):
        if not is_accepted(run_dir):
            continue
        target = destination_task / run_dir.parent.name / run_dir.name
        if target.exists():
            print(f"Already present, skipping: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(run_dir, target)
        (target / "screening_promotion.json").write_text(
            json.dumps(
                {"source_run": str(run_dir), "task": args.task, "promoted": True},
                indent=2,
            )
            + "\n"
        )
        promoted += 1
        print(f"Promoted: {target}")
    print(f"Promoted successful runs: {promoted}")


if __name__ == "__main__":
    main()
