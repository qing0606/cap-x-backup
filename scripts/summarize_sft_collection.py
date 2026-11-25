"""Summarize usable CaP-X LIBERO SFT samples without modifying raw trajectories.

The collector writes one ``sft_record.json`` for each executed program turn.
This tool groups those records by ``run_*`` trajectory directory, so a failed
turn followed by a successful regeneration is counted as one trajectory and
one usable SFT sample rather than two independent trials.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tyro
import yaml


@dataclass
class Args:
    """Summarize successful SFT trajectories saved by collect_libero_sft.sh."""

    collection_root: str = "./outputs/sft_collections/libero_v0"
    """Root that contains <suite>/task_<id>/seed_<seed>/run_* directories."""

    config_root: str = "./env_configs/libero/pilot_qwen/sft_v0"
    """SFT task YAML directory, used only to recover each task's batch number."""

    output_dir: str | None = None
    """Directory for summary JSON/Markdown; defaults to <collection_root>/_summaries."""

    teacher_model: str | None = None
    """Optional exact teacher-model filter, e.g. Qwen4-Max."""

    run_label: str | None = None
    """Optional run-label filter. Matches run_<label>__... directory names."""

    min_task_successes: int = 10
    """Success threshold n for task-coverage statistics (tasks with >= n successful trajectories)."""


@dataclass(frozen=True, order=True)
class TaskKey:
    suite: str
    task_id: int


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


def _as_int(value: Any, field: str, source: Path) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid {field}: {value!r}") from exc


def _load_batch_map(config_root: Path) -> tuple[dict[TaskKey, int], list[str]]:
    """Load ``sft_collection.batch`` for every configured SFT task."""
    mapping: dict[TaskKey, int] = {}
    warnings: list[str] = []
    if not config_root.is_dir():
        return mapping, [f"SFT config directory does not exist: {config_root}"]

    for path in sorted(config_root.glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        try:
            # Every SFT-v0 task YAML declares its own low-level task identity
            # and batch, so resolving the shared base YAML is unnecessary.
            config = yaml.safe_load(path.read_text())
            low_level = config["env"]["cfg"]["low_level"]
            key = TaskKey(
                suite=str(low_level["suite_name"]),
                task_id=int(low_level["task_id"]),
            )
            batch = int(config["sft_collection"]["batch"])
        except (KeyError, TypeError, ValueError, OSError) as exc:
            warnings.append(f"Could not read task/batch from {path}: {exc}")
            continue

        if key in mapping and mapping[key] != batch:
            warnings.append(
                f"Conflicting batch values for {key.suite}:{key.task_id}: "
                f"{mapping[key]} and {batch}"
            )
            continue
        mapping[key] = batch
    return mapping, warnings


def _run_directories(root: Path) -> set[Path]:
    """Return all run directories, including incomplete ones without turn records."""
    directories: set[Path] = set()
    for metadata_path in root.rglob("metadata.json"):
        if metadata_path.parent.name.startswith("run_"):
            directories.add(metadata_path.parent)
    for record_path in root.rglob("sft_record.json"):
        run_dir = record_path.parent.parent
        if run_dir.name.startswith("run_"):
            directories.add(run_dir)
    return directories


def _run_matches_filters(
    run_dir: Path, metadata: dict[str, Any] | None, args: Args
) -> bool:
    if args.run_label is not None and not run_dir.name.startswith(f"run_{args.run_label}__"):
        return False
    if args.teacher_model is None:
        return True
    teacher = (metadata or {}).get("teacher")
    model = teacher.get("model") if isinstance(teacher, dict) else None
    # Old/incomplete runs may have no readable metadata.  Keep them for now
    # and apply the filter from their turn records below.
    return model is None or model == args.teacher_model


def _empty_metrics() -> dict[str, int]:
    return {
        "trajectory_runs": 0,
        "final_successful_trajectories": 0,
        "initial_successful_trajectories": 0,
        "feedback_successful_trajectories": 0,
        "usable_sft_samples": 0,
        "failed_trajectories": 0,
        "incomplete_runs": 0,
    }


def _add_metrics(total: dict[str, int], addition: dict[str, int]) -> None:
    for key, value in addition.items():
        total[key] = total.get(key, 0) + int(value)


def _task_label(key: TaskKey) -> str:
    return f"{key.suite} : {key.task_id}"


def _safe_markdown(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator}/{denominator} ({100.0 * numerator / denominator:.1f}%)"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _markdown(summary: dict[str, Any]) -> str:
    totals = summary["totals"]
    coverage = summary["success_threshold_coverage"]
    lines = [
        "# CaP-X SFT Collection Summary",
        "",
        f"Generated: `{summary['generated_at']}`",
        f"Collection root: `{summary['collection_root']}`",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Usable SFT samples | {totals['usable_sft_samples']} |",
        f"| Successful trajectories | {_rate(totals['final_successful_trajectories'], totals['trajectory_runs'])} |",
        f"| Initial-generation successes | {_rate(totals['initial_successful_trajectories'], totals['trajectory_runs'])} |",
        f"| Feedback-regeneration successes | {_rate(totals['feedback_successful_trajectories'], totals['trajectory_runs'])} |",
        f"| Failed completed trajectories | {totals['failed_trajectories']} |",
        f"| Incomplete / unreadable runs (excluded) | {totals['incomplete_runs']} |",
        "",
        "A successful trajectory is counted once even when it contains failed earlier turns. "
        "Usable SFT samples count individual turns with `accepted_for_sft: true`.",
        "",
        f"## Task Coverage at ≥ {coverage['min_task_successes']} Successful Trajectories",
        "",
        f"- Tasks meeting the threshold: {coverage['qualified_task_count']}",
        "- Successful trajectories from qualifying tasks: "
        f"{coverage['qualified_successful_trajectories']}",
        "- Usable SFT samples from qualifying tasks: "
        f"{coverage['qualified_usable_sft_samples']}",
        "",
        "## By Batch",
        "",
        "| Batch | Tasks with data | Runs | Successful trajectories | Initial success | Feedback success | Usable SFT samples |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["batches"]:
        lines.append(
            "| {batch} | {task_count} | {runs} | {success} | {initial} | {feedback} | {usable} |".format(
                batch=_safe_markdown(row["batch"]),
                task_count=row["task_count"],
                runs=row["metrics"]["trajectory_runs"],
                success=row["metrics"]["final_successful_trajectories"],
                initial=row["metrics"]["initial_successful_trajectories"],
                feedback=row["metrics"]["feedback_successful_trajectories"],
                usable=row["metrics"]["usable_sft_samples"],
            )
        )

    lines.extend(
        [
            "",
            "## By Task",
            "",
            "| Batch | Task | Runs | Successful trajectories | Initial success | Feedback success | Usable SFT samples |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["tasks"]:
        metrics = row["metrics"]
        lines.append(
            "| {batch} | {task} | {runs} | {success} | {initial} | {feedback} | {usable} |".format(
                batch=_safe_markdown(row["batch"]),
                task=_safe_markdown(f"{row['suite']} : {row['task_id']}"),
                runs=metrics["trajectory_runs"],
                success=metrics["final_successful_trajectories"],
                initial=metrics["initial_successful_trajectories"],
                feedback=metrics["feedback_successful_trajectories"],
                usable=metrics["usable_sft_samples"],
            )
        )

    lines.extend(
        [
            "",
            "## By Teacher Model",
            "",
            "| Teacher model | Runs | Successful trajectories | Initial success | Feedback success | Usable SFT samples |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["teachers"]:
        metrics = row["metrics"]
        lines.append(
            "| {model} | {runs} | {success} | {initial} | {feedback} | {usable} |".format(
                model=_safe_markdown(row["teacher_model"]),
                runs=metrics["trajectory_runs"],
                success=metrics["final_successful_trajectories"],
                initial=metrics["initial_successful_trajectories"],
                feedback=metrics["feedback_successful_trajectories"],
                usable=metrics["usable_sft_samples"],
            )
        )

    if summary["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {_safe_markdown(warning)}" for warning in summary["warnings"])
    return "\n".join(lines) + "\n"


def main(args: Args) -> None:
    if args.min_task_successes < 1:
        raise ValueError("--min-task-successes must be at least 1")

    root = Path(args.collection_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Collection root does not exist: {root}")
    config_root = Path(args.config_root).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else root / "_summaries"
    )

    batch_map, warnings = _load_batch_map(config_root)
    task_metrics: dict[TaskKey, dict[str, int]] = {
        key: _empty_metrics() for key in batch_map
    }
    task_languages: dict[TaskKey, str] = {}
    batch_metrics: dict[int | str, dict[str, int]] = defaultdict(_empty_metrics)
    batch_tasks_with_data: dict[int | str, set[TaskKey]] = defaultdict(set)
    teacher_metrics: dict[str, dict[str, int]] = defaultdict(_empty_metrics)
    total = _empty_metrics()

    run_dirs = sorted(_run_directories(root))
    discovered_runs = len(run_dirs)
    included_runs = 0
    skipped_by_filter = 0

    for run_dir in run_dirs:
        metadata_path = run_dir / "metadata.json"
        metadata: dict[str, Any] | None = None
        if metadata_path.is_file():
            try:
                metadata = _read_json(metadata_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"Unreadable metadata {metadata_path}: {exc}")

        if not _run_matches_filters(run_dir, metadata, args):
            skipped_by_filter += 1
            continue
        included_runs += 1

        records: list[dict[str, Any]] = []
        for record_path in sorted(run_dir.glob("turn_*/sft_record.json")):
            try:
                records.append(_read_json(record_path))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"Unreadable SFT record {record_path}: {exc}")

        if not records:
            total["incomplete_runs"] += 1
            continue

        try:
            first = records[0]
            key = TaskKey(
                suite=str(first["suite"]),
                task_id=_as_int(first["task_id"], "task_id", run_dir),
            )
            for record in records[1:]:
                candidate = TaskKey(
                    suite=str(record["suite"]),
                    task_id=_as_int(record["task_id"], "task_id", run_dir),
                )
                if candidate != key:
                    raise ValueError("turn records refer to different tasks")
        except (KeyError, ValueError) as exc:
            warnings.append(f"Invalid run records in {run_dir}: {exc}")
            total["incomplete_runs"] += 1
            continue

        metadata_model = None
        teacher = (metadata or {}).get("teacher")
        if isinstance(teacher, dict) and teacher.get("model") is not None:
            metadata_model = str(teacher["model"])
        record_model = first.get("teacher_model")
        teacher_model = metadata_model or (str(record_model) if record_model is not None else "unknown")
        if args.teacher_model is not None and teacher_model != args.teacher_model:
            # Covers old/incomplete collections whose metadata lacked a teacher entry.
            skipped_by_filter += 1
            included_runs -= 1
            continue

        task = first.get("task")
        if isinstance(task, dict) and task.get("official_task_language"):
            task_languages[key] = str(task["official_task_language"])

        successful_turns = [record for record in records if bool(record.get("task_success", False))]
        initial_success = any(
            _as_int(record.get("turn_index"), "turn_index", run_dir) == 0
            and bool(record.get("task_success", False))
            for record in records
        )
        feedback_success = bool(successful_turns) and not initial_success
        metrics = _empty_metrics()
        metrics["trajectory_runs"] = 1
        metrics["final_successful_trajectories"] = int(bool(successful_turns))
        metrics["initial_successful_trajectories"] = int(initial_success)
        metrics["feedback_successful_trajectories"] = int(feedback_success)
        metrics["usable_sft_samples"] = sum(
            bool(record.get("accepted_for_sft", False)) for record in records
        )
        metrics["failed_trajectories"] = int(not successful_turns)

        if key not in task_metrics:
            task_metrics[key] = _empty_metrics()
        _add_metrics(task_metrics[key], metrics)
        batch: int | str = batch_map.get(key, "unmapped")
        _add_metrics(batch_metrics[batch], metrics)
        batch_tasks_with_data[batch].add(key)
        _add_metrics(teacher_metrics[teacher_model], metrics)
        _add_metrics(total, metrics)

    # Include configured batches even before any run has been collected.
    for batch in set(batch_map.values()):
        batch_metrics[batch]
        batch_tasks_with_data[batch]

    def batch_sort_key(value: int | str) -> tuple[int, str]:
        return (0, f"{value:08d}") if isinstance(value, int) else (1, str(value))

    task_rows = []
    for key in sorted(task_metrics):
        task_rows.append(
            {
                "batch": batch_map.get(key, "unmapped"),
                "suite": key.suite,
                "task_id": key.task_id,
                "official_task_language": task_languages.get(key),
                "metrics": task_metrics[key],
            }
        )
    task_rows.sort(key=lambda row: (batch_sort_key(row["batch"]), row["suite"], row["task_id"]))

    batch_rows = [
        {
            "batch": batch,
            "task_count": len(batch_tasks_with_data[batch]),
            "metrics": batch_metrics[batch],
        }
        for batch in sorted(batch_metrics, key=batch_sort_key)
    ]
    teacher_rows = [
        {"teacher_model": model, "metrics": metrics}
        for model, metrics in sorted(teacher_metrics.items())
    ]
    qualifying_tasks = [
        row
        for row in task_rows
        if row["metrics"]["final_successful_trajectories"] >= args.min_task_successes
    ]
    coverage = {
        "min_task_successes": args.min_task_successes,
        "qualified_task_count": len(qualifying_tasks),
        "qualified_successful_trajectories": sum(
            row["metrics"]["final_successful_trajectories"] for row in qualifying_tasks
        ),
        "qualified_usable_sft_samples": sum(
            row["metrics"]["usable_sft_samples"] for row in qualifying_tasks
        ),
        "qualified_tasks": [
            {
                "suite": row["suite"],
                "task_id": row["task_id"],
                "successful_trajectories": row["metrics"]["final_successful_trajectories"],
            }
            for row in qualifying_tasks
        ],
    }
    summary = {
        "schema_version": "capx_sft_collection_summary_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection_root": str(root),
        "filters": {
            "teacher_model": args.teacher_model,
            "run_label": args.run_label,
        },
        "discovered_run_directories": discovered_runs,
        "included_run_directories": included_runs,
        "skipped_by_filter": skipped_by_filter,
        "totals": total,
        "success_threshold_coverage": coverage,
        "batches": batch_rows,
        "tasks": task_rows,
        "teachers": teacher_rows,
        "warnings": warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sft_collection_summary.json"
    markdown_path = output_dir / "sft_collection_summary.md"
    _write_json(json_path, summary)
    markdown_path.write_text(_markdown(summary))

    print(f"Usable SFT samples: {total['usable_sft_samples']}")
    print(
        "Successful trajectories: "
        + _rate(total["final_successful_trajectories"], total["trajectory_runs"])
    )
    print(
        "Initial-generation successes: "
        + _rate(total["initial_successful_trajectories"], total["trajectory_runs"])
    )
    print(
        "Feedback-regeneration successes: "
        + _rate(total["feedback_successful_trajectories"], total["trajectory_runs"])
    )
    print(
        f"Tasks with >= {coverage['min_task_successes']} successful trajectories: "
        f"{coverage['qualified_task_count']}"
    )
    print(
        "Successful trajectories from those tasks: "
        f"{coverage['qualified_successful_trajectories']}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
