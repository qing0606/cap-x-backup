#!/usr/bin/env python3
"""Collect multiple LIBERO SFT seeds while reusing services and each task env."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.envs.prompts import resolve_multi_turn_prompt
from capx.envs.runner import (
    _run_trial_with_retries,
    _start_api_servers,
    _stop_api_servers,
    _setup_output_dir,
)
from capx.utils.launch_utils import _load_config, _print_and_save_summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect SFT trajectories with one API-server lifetime for the whole "
            "batch and one LIBERO environment per task."
        )
    )
    parser.add_argument("--config-path", action="append", required=True)
    parser.add_argument("--seeds", required=True, help="Comma-separated LIBERO seeds.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-model-generations", type=int)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be a comma-separated list of integers") from exc
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 or seed > 49 for seed in seeds):
        raise ValueError("--seeds must contain unique LIBERO seeds in 0--49")
    return seeds


def _launch_args(args: argparse.Namespace, config_path: Path) -> LaunchArgs:
    return LaunchArgs(
        config_path=str(config_path),
        model=args.model,
        server_url=args.server_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        total_trials=1,
        max_model_generations=args.max_model_generations,
        output_dir=args.output_root,
        sft_run_label=args.run_label,
        debug=args.debug,
    )


def _instantiate_env(env_factory: dict[str, Any]) -> Any:
    # Match the normal runner: some optional simulators inspect sys.argv while
    # constructing the environment and reject the collector's CLI flags.
    original_argv = sys.argv[:]
    try:
        sys.argv = sys.argv[:1]
        return instantiate(env_factory)
    finally:
        sys.argv = original_argv


def _close_env(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def _mark_task_complete(config: dict[str, Any]) -> None:
    summary_dir = config.get("sft_summary_dir")
    if not summary_dir:
        return
    flag_dir = Path(summary_dir) / "aaa_done_flag"
    flag_dir.mkdir(parents=True, exist_ok=True)
    (flag_dir / "aaa_done_flag.txt").write_text("1")


def main() -> int:
    args = _parse_args()
    seeds = _parse_seeds(args.seeds)
    config_paths = [Path(path).resolve() for path in args.config_path]
    if len(config_paths) != len(set(config_paths)):
        raise ValueError("--config-path values must be unique")
    if any(not path.is_file() for path in config_paths):
        missing = next(path for path in config_paths if not path.is_file())
        raise FileNotFoundError(missing)

    first_args = _launch_args(args, config_paths[0])
    _, _, api_servers = _load_config(first_args)
    server_procs = _start_api_servers(api_servers)
    failures: list[str] = []
    try:
        for config_path in config_paths:
            launch_args = _launch_args(args, config_path)
            env_factory, config, task_api_servers = _load_config(launch_args)
            if task_api_servers != api_servers:
                raise ValueError(
                    f"{config_path} has different API-server settings from the first task"
                )
            if not config.get("reset_before_regeneration", False):
                raise ValueError(
                    f"{config_path} must set reset_before_regeneration: true "
                    "for isolated SFT collection"
                )
            _setup_output_dir(launch_args, config, env_factory)
            env = _instantiate_env(env_factory)
            task_start = time.time()
            summaries = []
            try:
                print(f"===== SFT task: {config_path.stem} =====")
                for seed in seeds:
                    print(f"----- seed: {seed} -----")
                    try:
                        summaries.append(
                            _run_trial_with_retries(
                                env,
                                seed,
                                launch_args,
                                config,
                                resolve_multi_turn_prompt(env_factory, config),
                            )
                        )
                    except Exception as exc:
                        failures.append(f"{config_path.stem}:seed_{seed}: {exc}")
                        print(f"SFT collection failure: {failures[-1]}", file=sys.stderr)
                        # An exception escaping the normal trial wrapper is an
                        # infrastructure/model-service failure.  Do not keep
                        # issuing requests to possibly broken shared services.
                        break
                if summaries:
                    _print_and_save_summary(summaries, launch_args, config, task_start)
                if not any(item.startswith(f"{config_path.stem}:") for item in failures):
                    _mark_task_complete(config)
            finally:
                _close_env(env)
            if failures:
                break
    finally:
        _stop_api_servers(server_procs)

    if failures:
        print("SFT batch finished with failures:", *failures, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
