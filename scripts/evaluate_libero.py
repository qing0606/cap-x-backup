"""Evaluate frozen CaP-X LIBERO splits with compact metrics and optional artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import tyro

from capx.envs.configs.instantiate import instantiate
from capx.envs.configs.loader import DictLoader
from capx.envs.launch import LaunchArgs
from capx.envs.prompts import resolve_multi_turn_prompt
from capx.envs.runner import (
    TRIAL_TIMEOUT_SECONDS,
    _run_single_trial_with_timeout,
    _start_api_servers,
    _stop_api_servers,
)
from capx.utils.launch_utils import TrialSummary, _load_config

# ``seen_smoke`` is a small development-only split for quick local-model
# checks. It is separate from the frozen validation and test splits.
SPLITS = ("seen_smoke", "seen_val", "unseen_val", "seen_test", "unseen_test")
ArtifactMode = Literal["none", "failure", "full"]


@dataclass
class EvalArgs:
    """Evaluate frozen LIBERO validation or test splits."""

    model: str
    server_url: str
    splits: str = "seen_val,unseen_val"
    artifact_mode: ArtifactMode = "none"
    run_label: str = "eval"
    output_root: str = "./outputs/evaluations/libero_v0"
    config_root: str = "./env_configs/libero/pilot_qwen/eval_v0"
    max_tokens: int = 8192
    reasoning_effort: str = "medium"
    temperature: float = 1.0
    max_model_generations: int = 3
    api_key: str | None = None
    debug: bool = False
    fail_fast: bool = True
    max_seeds_per_task: int | None = None
    """For a quick smoke test, use only the first N fixed YAML seeds per task."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_component(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


def _git_state() -> dict[str, Any]:
    try:
        return {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip(),
            "dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
                ).strip()
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def _config_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitized_command(argv: list[str]) -> list[str]:
    """Return the invocation without persisting a CLI API key."""
    result: list[str] = []
    hide_next = False
    for value in argv:
        if hide_next:
            result.append("***")
            hide_next = False
        elif value == "--api-key":
            result.append(value)
            hide_next = True
        elif value.startswith("--api-key="):
            result.append("--api-key=***")
        else:
            result.append(value)
    return result


def _parse_splits(raw: str) -> list[str]:
    splits = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = sorted(set(splits).difference(SPLITS))
    if not splits or unknown or len(splits) != len(set(splits)):
        raise ValueError(
            "splits must be a non-empty, duplicate-free subset of: " + ", ".join(SPLITS)
        )
    return splits


def _task_plans(
    config_root: Path, splits: list[str], max_seeds_per_task: int | None = None
) -> list[tuple[str, Path, list[int]]]:
    if max_seeds_per_task is not None and max_seeds_per_task <= 0:
        raise ValueError("max_seeds_per_task must be positive when provided")
    plans = []
    for split in splits:
        split_dir = config_root / split
        paths = sorted(split_dir.glob("*.yaml"))
        if not paths:
            raise FileNotFoundError(f"No task YAML files found in {split_dir}")
        for path in paths:
            config = DictLoader.load(str(path))
            evaluation = config.get("evaluation")
            if not isinstance(evaluation, dict) or evaluation.get("split") != split:
                raise ValueError(f"{path} must declare evaluation.split: {split}")
            raw_seeds = evaluation.get("fixed_seeds")
            if not isinstance(raw_seeds, (list, tuple)) or not raw_seeds:
                raise ValueError(f"{path} must declare non-empty evaluation.fixed_seeds")
            seeds = [int(seed) for seed in raw_seeds]
            if any(seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
                raise ValueError(f"{path} has invalid or duplicate fixed seeds")
            if max_seeds_per_task is not None:
                seeds = seeds[:max_seeds_per_task]
            plans.append((split, path, seeds))
    return plans


def _launch_args(args: EvalArgs, config_path: Path) -> LaunchArgs:
    return LaunchArgs(
        config_path=str(config_path),
        server_url=args.server_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        api_key=args.api_key,
        total_trials=1,
        max_model_generations=args.max_model_generations,
        output_dir=None,
        debug=args.debug,
    )


def _task_language(env: Any) -> str | None:
    handle = getattr(getattr(env, "low_level_env", None), "handle", None)
    value = getattr(handle, "task_language", None)
    return str(value) if value is not None else None


def _episode_relative(split: str, suite: str, task_id: int, seed: int) -> Path:
    episode = f"{_safe_component(suite)}_task{task_id}_seed{seed}"
    return Path("artifacts") / split / episode


def _configure_artifacts(
    config: dict[str, Any], run_dir: Path, final_dir: Path, artifact_mode: ArtifactMode
) -> Path | None:
    capture = artifact_mode != "none"
    config["record_video"] = capture
    config["save_multiturn_prompts"] = capture
    config["save_aggregate_code_and_video"] = capture
    if not capture:
        config["output_dir"] = None
        config.pop("episode_artifact_dir", None)
        return None
    capture_dir = (
        final_dir
        if artifact_mode == "full"
        else run_dir / ".staging" / final_dir.relative_to(run_dir)
    )
    capture_dir.mkdir(parents=True, exist_ok=True)
    config["output_dir"] = str(run_dir)
    config["episode_artifact_dir"] = str(capture_dir)
    return capture_dir


def _finalize_artifacts(
    capture_dir: Path | None,
    final_dir: Path,
    artifact_mode: ArtifactMode,
    retain: bool,
    run_dir: Path,
) -> str | None:
    if capture_dir is None or not capture_dir.exists():
        return None
    if artifact_mode == "full":
        return str(final_dir.relative_to(run_dir))
    if retain:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            raise FileExistsError(f"Artifact path already exists: {final_dir}")
        shutil.move(str(capture_dir), str(final_dir))
        return str(final_dir.relative_to(run_dir))
    shutil.rmtree(capture_dir)
    return None


def _failure_type(summary: TrialSummary) -> str | None:
    if summary.truncated:
        return "timeout"
    if summary.sandbox_rc != 0:
        return "execution_error"
    if not bool(summary.task_completed):
        return "task_not_completed"
    return None


def _error_excerpt(summary: TrialSummary) -> str | None:
    if summary.sandbox_rc == 0 and not summary.truncated:
        return None
    text = " ".join(summary.log.split())
    return text[-800:] if text else None


def _record_from_summary(
    split: str,
    suite: str,
    task_id: int,
    description: str | None,
    config_path: Path,
    seed: int,
    summary: TrialSummary,
    duration_s: float,
    artifact_path: str | None,
) -> dict[str, Any]:
    attempts = list(summary.executed_programs)
    first = attempts[0] if attempts else None
    final = attempts[-1] if attempts else None
    return {
        "split": split,
        "episode_status": "completed",
        "suite": suite,
        "task_id": task_id,
        "task_description": description,
        "config_path": str(config_path),
        "seed": seed,
        "task_success": any(bool(item.get("task_completed", False)) for item in attempts),
        "first_attempt_success": bool(first and first.get("task_completed", False)),
        "first_attempt_execution_success": bool(first and first.get("sandbox_rc") == 0),
        "code_generation_success": bool(final and final.get("sandbox_rc") == 0),
        "any_execution_success": any(item.get("sandbox_rc") == 0 for item in attempts),
        "reward": float(summary.reward),
        "sandbox_rc": int(summary.sandbox_rc),
        "terminated": bool(summary.terminated),
        "truncated": bool(summary.truncated),
        "num_regenerations": int(summary.num_regenerations),
        "num_model_generations": int(summary.num_model_generations),
        "num_executed_programs": len(attempts),
        "num_code_blocks": int(summary.num_code_blocks),
        "duration_s": round(duration_s, 6),
        "failure_type": _failure_type(summary),
        "error_excerpt": _error_excerpt(summary),
        "artifact_path": artifact_path,
    }


def _record_from_exception(
    split: str,
    suite: str,
    task_id: int,
    description: str | None,
    config_path: Path,
    seed: int,
    duration_s: float,
    artifact_path: str | None,
    exc: BaseException,
) -> dict[str, Any]:
    return {
        "split": split,
        "episode_status": "model_service_error",
        "suite": suite,
        "task_id": task_id,
        "task_description": description,
        "config_path": str(config_path),
        "seed": seed,
        "task_success": None,
        "first_attempt_success": None,
        "first_attempt_execution_success": None,
        "code_generation_success": None,
        "any_execution_success": None,
        "reward": None,
        "sandbox_rc": None,
        "terminated": None,
        "truncated": None,
        "num_regenerations": None,
        "num_model_generations": None,
        "num_executed_programs": None,
        "num_code_blocks": None,
        "duration_s": round(duration_s, 6),
        "failure_type": type(exc).__name__,
        "error_excerpt": str(exc)[-800:],
        "artifact_path": artifact_path,
    }


def _wilson(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    radius = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / d
    return [round(max(0.0, centre - radius), 6), round(min(1.0, centre + radius), 6)]


def _boolean_rate(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    valid = [record for record in records if record.get(field) is not None]
    successes = sum(bool(record[field]) for record in valid)
    total = len(valid)
    return {
        "successes": successes,
        "total": total,
        "rate": round(successes / total, 6) if total else None,
        "wilson_95_ci": _wilson(successes, total),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [record for record in records if record["episode_status"] == "completed"]
    first_failures = [record for record in completed if not record["first_attempt_success"]]
    regenerated = [record for record in first_failures if record["num_regenerations"] > 0]
    recovered = [
        record for record in first_failures
        if record["task_success"] and record["num_regenerations"] > 0
    ]
    averages = {}
    for field in (
        "reward",
        "num_regenerations",
        "num_model_generations",
        "num_executed_programs",
        "num_code_blocks",
        "duration_s",
    ):
        values = [float(record[field]) for record in completed if record.get(field) is not None]
        averages[f"average_{field}"] = round(sum(values) / len(values), 6) if values else None
    return {
        "counts": {
            "scheduled_episodes": len(records),
            "completed_episodes": len(completed),
            "incomplete_episodes": len(records) - len(completed),
            "timeout_count": sum(record["failure_type"] == "timeout" for record in completed),
            "sandbox_error_count": sum(
                record["failure_type"] == "execution_error" for record in completed
            ),
            "task_not_completed_count": sum(
                record["failure_type"] == "task_not_completed" for record in completed
            ),
            "model_service_error_count": sum(
                record["episode_status"] == "model_service_error" for record in records
            ),
        },
        "metrics": {
            "task_success_rate": _boolean_rate(completed, "task_success"),
            "first_attempt_success_rate": _boolean_rate(completed, "first_attempt_success"),
            "code_generation_success_rate": _boolean_rate(
                completed, "code_generation_success"
            ),
            "any_execution_success_rate": _boolean_rate(
                completed, "any_execution_success"
            ),
            "feedback_recovery_success_rate": {
                "successes": len(recovered),
                "total": len(first_failures),
                "rate": (
                    round(len(recovered) / len(first_failures), 6)
                    if first_failures
                    else None
                ),
                "wilson_95_ci": _wilson(len(recovered), len(first_failures)),
            },
            "regeneration_attempt_rate_after_first_failure": {
                "successes": len(regenerated),
                "total": len(first_failures),
                "rate": (
                    round(len(regenerated) / len(first_failures), 6)
                    if first_failures
                    else None
                ),
                "wilson_95_ci": _wilson(len(regenerated), len(first_failures)),
            },
        },
        **averages,
    }


def _summarize(records: list[dict[str, Any]], splits: list[str]) -> dict[str, Any]:
    by_split = {
        split: _aggregate([record for record in records if record["split"] == split])
        for split in splits
    }
    grouped_tasks: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    grouped_suites: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped_tasks[(record["suite"], record["task_id"])].append(record)
        grouped_suites[record["suite"]].append(record)
    by_task = {}
    macro_rates = []
    for (suite, task_id), values in sorted(grouped_tasks.items()):
        data = _aggregate(values)
        task_rate = data["metrics"]["task_success_rate"]["rate"]
        if task_rate is not None:
            macro_rates.append(task_rate)
        data["suite"] = suite
        data["task_id"] = task_id
        data["splits"] = sorted({record["split"] for record in values})
        data["task_description"] = next(
            (record["task_description"] for record in values if record["task_description"]),
            None,
        )
        by_task[f"{suite}:{task_id}"] = data
    return {
        "schema_version": "capx_libero_eval_summary_v1",
        "overall": {
            **_aggregate(records),
            "macro_task_success_rate": (
                round(sum(macro_rates) / len(macro_rates), 6) if macro_rates else None
            ),
        },
        "by_split": by_split,
        "by_suite": {suite: _aggregate(values) for suite, values in sorted(grouped_suites.items())},
        "by_task": by_task,
    }


def _show_metric(metric: dict[str, Any]) -> str:
    rate = metric["rate"]
    if rate is None:
        return "n/a"
    low, high = metric["wilson_95_ci"]
    return f"{metric['successes']}/{metric['total']} ({rate:.1%}; {low:.1%}--{high:.1%})"


def _summary_markdown(summary: dict[str, Any]) -> str:
    lines = ["# LIBERO Evaluation Summary", "", "## Split results", ""]
    lines += [
        "| Split | Task success | First attempt | Code generation | Completed / planned |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, data in summary["by_split"].items():
        metrics = data["metrics"]
        counts = data["counts"]
        lines.append(
            f"| {split} | {_show_metric(metrics['task_success_rate'])} | "
            f"{_show_metric(metrics['first_attempt_success_rate'])} | "
            f"{_show_metric(metrics['code_generation_success_rate'])} | "
            f"{counts['completed_episodes']} / {counts['scheduled_episodes']} |"
        )
    lines += ["", "## Per-task results", ""]
    lines += [
        "| Task | Split(s) | Task success | First attempt | Code generation |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, data in summary["by_task"].items():
        metrics = data["metrics"]
        lines.append(
            f"| {name} | {', '.join(data['splits'])} | "
            f"{_show_metric(metrics['task_success_rate'])} | "
            f"{_show_metric(metrics['first_attempt_success_rate'])} | "
            f"{_show_metric(metrics['code_generation_success_rate'])} |"
        )
    return "\n".join(lines) + "\n"


def _close_env(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def main(args: EvalArgs) -> None:
    splits = _parse_splits(args.splits)
    if args.max_model_generations < 1:
        raise ValueError("max_model_generations must be positive")
    repo_root = Path(__file__).resolve().parents[1]
    config_root = Path(args.config_root)
    if not config_root.is_absolute():
        config_root = repo_root / config_root
    plans = _task_plans(config_root, splits, args.max_seeds_per_task)

    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    run_id = "__".join(
        (_safe_component(args.run_label), datetime.now().strftime("%Y%m%d_%H%M%S_%f"), f"pid{os.getpid()}")
    )
    run_dir = output_root / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    results_path = run_dir / "results.jsonl"
    errors_path = run_dir / "errors.jsonl"
    errors_path.touch()

    manifest = {
        "schema_version": "capx_libero_eval_v1",
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        "run_id": run_dir.name,
        "run_label": args.run_label,
        "artifact_mode": args.artifact_mode,
        "seed_source": "yaml_fixed",
        "policy": {
            "model": args.model,
            "server_url": args.server_url,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "max_model_generations": args.max_model_generations,
        },
        "splits": splits,
        "seed_plan": {
            str(path.relative_to(repo_root)): seeds for _, path, seeds in plans
        },
        "task_config_hashes": {
            str(path.relative_to(repo_root)): _config_hash(path) for _, path, _ in plans
        },
        "git": _git_state(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": [sys.executable, *_sanitized_command(sys.argv)],
    }
    _write_json(run_dir / "manifest.json", manifest)

    records: list[dict[str, Any]] = []
    failed = False
    first_args = _launch_args(args, plans[0][1])
    _, _, api_servers = _load_config(first_args)
    server_procs = _start_api_servers(api_servers)
    try:
        for split, config_path, seeds in plans:
            launch_args = _launch_args(args, config_path)
            env_factory, config, _ = _load_config(launch_args)
            config["sft_collection"] = None
            multi_turn_prompt = resolve_multi_turn_prompt(env_factory, config)
            env = instantiate(env_factory)
            try:
                suite = str(env_factory["cfg"]["low_level"]["suite_name"])
                task_id = int(env_factory["cfg"]["low_level"]["task_id"])
                for seed in seeds:
                    relative = _episode_relative(split, suite, task_id, seed)
                    final_dir = run_dir / relative
                    capture_dir = _configure_artifacts(
                        config, run_dir, final_dir, args.artifact_mode
                    )
                    started = time.monotonic()
                    try:
                        summary = _run_single_trial_with_timeout(
                            env=env,
                            trial=seed,
                            args=launch_args,
                            config=config,
                            multi_turn_prompt=multi_turn_prompt,
                            timeout_s=TRIAL_TIMEOUT_SECONDS,
                        )
                        duration_s = time.monotonic() - started
                        artifact_path = _finalize_artifacts(
                            capture_dir,
                            final_dir,
                            args.artifact_mode,
                            not bool(summary.task_completed),
                            run_dir,
                        )
                        record = _record_from_summary(
                            split,
                            suite,
                            task_id,
                            _task_language(env),
                            config_path.relative_to(repo_root),
                            seed,
                            summary,
                            duration_s,
                            artifact_path,
                        )
                        records.append(record)
                        _append_jsonl(results_path, record)
                    except BaseException as exc:
                        duration_s = time.monotonic() - started
                        artifact_path = _finalize_artifacts(
                            capture_dir, final_dir, args.artifact_mode, True, run_dir
                        )
                        record = _record_from_exception(
                            split,
                            suite,
                            task_id,
                            _task_language(env),
                            config_path.relative_to(repo_root),
                            seed,
                            duration_s,
                            artifact_path,
                            exc,
                        )
                        records.append(record)
                        _append_jsonl(results_path, record)
                        _append_jsonl(
                            errors_path,
                            {
                                "timestamp": _now(),
                                "split": split,
                                "suite": suite,
                                "task_id": task_id,
                                "seed": seed,
                                "exception_type": type(exc).__name__,
                                "error": str(exc),
                                "artifact_path": artifact_path,
                                "traceback": traceback.format_exc(),
                            },
                        )
                        failed = True
                        if args.fail_fast:
                            raise
            finally:
                _close_env(env)
    except BaseException:
        failed = True
        raise
    finally:
        _stop_api_servers(server_procs)
        staging = run_dir / ".staging"
        if staging.exists():
            shutil.rmtree(staging)
        summary = _summarize(records, splits)
        _write_json(run_dir / "summary.json", summary)
        (run_dir / "summary.md").write_text(_summary_markdown(summary))
        manifest["status"] = "failed" if failed else "completed"
        manifest["finished_at"] = _now()
        manifest["summary_path"] = "summary.json"
        _write_json(run_dir / "manifest.json", manifest)
        if not failed:
            done_dir = run_dir / "aaa_done_flag"
            done_dir.mkdir()
            (done_dir / "aaa_done_flag.txt").write_text("1\n")

    print(_summary_markdown(summary))
    print(f"Evaluation run directory: {run_dir}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main(tyro.cli(EvalArgs))
