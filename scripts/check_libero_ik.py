"""Check one fixed Franka IK target in a fixed LIBERO initial state.

Unlike replay_libero_code.py, this script does not run generated code or any
perception/grasp-planning API.  It isolates the current IK and robot-scene
configuration for a specified task YAML and seed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.envs.runner import _start_api_servers, _stop_api_servers
from capx.utils.launch_utils import _load_config


@dataclass
class CheckIkArgs:
    """Arguments for one fixed-state IK check."""

    config_path: str
    """LIBERO task YAML to initialize."""

    seed: int
    """LIBERO initial-state seed / trial id."""

    position: tuple[float, float, float]
    """Target position in the robot/world frame, passed directly to solve_ik."""

    quaternion_wxyz: tuple[float, float, float, float]
    """Target unit quaternion [w, x, y, z], passed directly to solve_ik."""


def main(args: CheckIkArgs) -> None:
    config_path = Path(args.config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Task config does not exist: {config_path}")

    # Execution traces intentionally round values for readability.  Restore
    # the quaternion contract before passing a trace-derived value to PyRoki.
    quaternion_wxyz = np.asarray(args.quaternion_wxyz, dtype=np.float64)
    quaternion_norm = float(np.linalg.norm(quaternion_wxyz))
    if not np.isfinite(quaternion_norm) or quaternion_norm == 0.0:
        raise ValueError("quaternion_wxyz must have a finite, non-zero norm")
    quaternion_wxyz = quaternion_wxyz / quaternion_norm
    position = np.asarray(args.position, dtype=np.float64)

    launch_args = LaunchArgs(config_path=str(config_path), total_trials=1, seed=args.seed)
    env_factory, _config, api_servers = _load_config(launch_args)
    server_procs = _start_api_servers(api_servers)
    env = None
    try:
        original_argv = sys.argv[:]
        try:
            sys.argv = sys.argv[:1]
            env = instantiate(env_factory)
        finally:
            sys.argv = original_argv

        env.reset(seed=args.seed)
        solve_ik = env._exec_globals["solve_ik"]
        try:
            joints = np.asarray(
                solve_ik(
                    position,
                    quaternion_wxyz,
                ),
                dtype=np.float64,
            )
            result = {
                "ik_success": True,
                "config_path": str(config_path),
                "seed": args.seed,
                "position": position.tolist(),
                "quaternion_wxyz": quaternion_wxyz.tolist(),
                "input_quaternion_norm": quaternion_norm,
                "joints": np.round(joints, 6).tolist(),
            }
        except Exception as exc:
            result = {
                "ik_success": False,
                "config_path": str(config_path),
                "seed": args.seed,
                "position": position.tolist(),
                "quaternion_wxyz": quaternion_wxyz.tolist(),
                "input_quaternion_norm": quaternion_norm,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        if env is not None:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        _stop_api_servers(server_procs)


if __name__ == "__main__":
    main(tyro.cli(CheckIkArgs))
