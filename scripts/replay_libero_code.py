"""Replay saved CaP-X LIBERO code from a fixed initial state, without a policy LLM.

This is intended for regression checks: execute an existing ``executed_code.py``
against the task YAML and LIBERO seed that produced it, then report code and
task success separately.  Perception and grasp-planning API calls inside the
saved code remain live, so this does not replay their historical outputs.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tyro

from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.envs.runner import _start_api_servers, _stop_api_servers
from capx.utils.launch_utils import _load_config


@dataclass
class ReplayArgs:
    """Arguments for one fixed-state program replay."""

    config_path: str
    """LIBERO task YAML used for the original trajectory."""

    code_path: str
    """Saved executed_code.py to replay verbatim."""

    seed: int
    """LIBERO initial-state seed / trial id used for the original trajectory."""

    output_dir: str | None = None
    """Optional directory to save replay_summary.json. No model artifacts are written."""


def _jsonable(value: Any) -> Any:
    """Convert a small result structure to JSON without depending on NumPy."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main(args: ReplayArgs) -> None:
    config_path = Path(args.config_path).expanduser().resolve()
    code_path = Path(args.code_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Task config does not exist: {config_path}")
    if not code_path.is_file():
        raise FileNotFoundError(f"Saved code does not exist: {code_path}")

    # Reuse the normal YAML loader and API-server lifecycle. The model values
    # are irrelevant because this script never calls the LLM.
    launch_args = LaunchArgs(
        config_path=str(config_path),
        total_trials=1,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    env_factory, _config, api_servers = _load_config(launch_args)
    server_procs = _start_api_servers(api_servers)
    env = None
    try:
        # Match the runner's protection for simulators that inspect sys.argv.
        original_argv = sys.argv[:]
        try:
            sys.argv = sys.argv[:1]
            env = instantiate(env_factory)
        finally:
            sys.argv = original_argv

        env.reset(seed=args.seed)
        _, reward, terminated, truncated, info = env.step(code_path.read_text())
        summary = {
            "code_path": str(code_path),
            "config_path": str(config_path),
            "seed": args.seed,
            "llm_queried": False,
            "sandbox_rc": int(info.get("sandbox_rc", 1)),
            "execution_success": int(info.get("sandbox_rc", 1)) == 0,
            "task_success": bool(info.get("task_completed", False)),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "api_trace": info.get("api_trace", []),
        }
        print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))

        if args.output_dir:
            output_dir = Path(args.output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "replay_summary.json").write_text(
                json.dumps(_jsonable(summary), ensure_ascii=False, indent=2) + "\n"
            )
    finally:
        if env is not None:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        _stop_api_servers(server_procs)


if __name__ == "__main__":
    main(tyro.cli(ReplayArgs))
