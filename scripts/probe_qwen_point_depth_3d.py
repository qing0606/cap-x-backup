#!/usr/bin/env python3
"""Probe VLM contact-point grounding and depth back-projection in LIBERO.

This is an independent perception diagnostic.  It recreates a task's initial
state for one fixed seed, then performs:

    RGB + explicit component query -> VLM point (0--1000) -> native pixel
    -> valid metric depth at/near that pixel -> 3D point in robot-base frame

No planner code, SAM3 call, grasp planner, or robot action is run.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw

from capx.envs.configs.instantiate import instantiate
from capx.envs.configs.loader import DictLoader
from probe_qwen_box_grounding import _parse_json_reply


DEFAULT_CONFIG = Path("env_configs/libero/pilot_qwen/drawer_goal_0.yaml")
DEFAULT_QUERY = "the handle of the middle drawer of the cabinet"


def _prompt(query: str, width: int, height: int) -> str:
    return f"""You are a visual grounding module for robot perception, not a task planner.

Locate exactly this visible physical object or interactive component:
{query}

The supplied RGB image has native size {width} x {height}.
Return ONE point well inside the visible, contactable surface of that exact
target. Avoid boundaries, highlights, holes, occlusions, thin ambiguous edges,
and nearby objects. Do not select the table, a containing object, or the whole
appliance when the query asks for a component such as a handle or knob. Do not
reason about grasping, action order, motion planning, or task completion.

Use the 0--1000 coordinate grid: [0, 0] is the top-left image corner and
[1000, 1000] is the bottom-right image corner; x increases rightward and y
increases downward. Do NOT return native image pixels.

Return ONLY one valid JSON object, without Markdown or explanation:
{{
  "target": "short description of the localized object/component",
  "point_0_1000": [x, y],
  "confidence": 0.0
}}
"""


def _native_point(result: dict[str, Any], *, width: int, height: int) -> tuple[float, float]:
    point = result.get("point_0_1000")
    if (
        not isinstance(point, list)
        or len(point) != 2
        or not all(isinstance(value, (int, float)) for value in point)
    ):
        raise ValueError(f"Model returned invalid point_0_1000: {point!r}")
    x, y = (float(value) for value in point)
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError(f"0--1000 point {point!r} is outside the requested grid")
    return x * (width - 1) / 1000.0, y * (height - 1) / 1000.0


def _query_point(
    *,
    image_data: str,
    prompt: str,
    model: str,
    server_url: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    response = requests.post(
        server_url,
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
                    ],
                }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    response_json = response.json()
    raw_text = response_json["choices"][0]["message"]["content"] or ""
    return _parse_json_reply(raw_text), response_json, raw_text


def _depth_sample(
    depth: np.ndarray,
    point_xy: tuple[float, float],
    *,
    radius: int,
    min_depth: float,
    max_depth: float,
) -> tuple[int, int, float, str, int]:
    """Use the requested pixel if valid, else the nearest valid pixel in a disk."""
    height, width = depth.shape[:2]
    u = int(np.clip(round(point_xy[0]), 0, width - 1))
    v = int(np.clip(round(point_xy[1]), 0, height - 1))

    def valid(value: float) -> bool:
        return bool(np.isfinite(value) and min_depth <= value <= max_depth)

    direct = float(depth[v, u])
    if valid(direct):
        return u, v, direct, "requested_pixel", 0

    candidates: list[tuple[int, int, int, float]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance_sq = dx * dx + dy * dy
            if distance_sq > radius * radius:
                continue
            cx, cy = u + dx, v + dy
            if not (0 <= cx < width and 0 <= cy < height):
                continue
            value = float(depth[cy, cx])
            if valid(value):
                candidates.append((distance_sq, cy, cx, value))
    if not candidates:
        raise RuntimeError(
            f"No valid depth in radius {radius} around requested pixel {(u, v)}; "
            f"direct depth was {direct!r}"
        )
    distance_sq, cy, cx, value = min(candidates)
    return cx, cy, value, "nearest_valid_pixel", distance_sq


def _backproject(
    u: int, v: int, depth_m: float, intrinsics: np.ndarray, camera_pose_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    point_camera = np.array(
        [(u - cx) * depth_m / fx, (v - cy) * depth_m / fy, depth_m], dtype=np.float64
    )
    point_h = np.concatenate([point_camera, [1.0]])
    point_robot_base = (camera_pose_mat @ point_h)[:3]
    return point_camera, point_robot_base


def _overlay(
    image: Image.Image,
    *,
    requested_xy: tuple[float, float],
    sampled_xy: tuple[int, int],
    depth_m: float,
) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    rx, ry = (int(round(value)) for value in requested_xy)
    sx, sy = sampled_xy
    draw.ellipse((rx - 7, ry - 7, rx + 7, ry + 7), outline="yellow", width=2)
    draw.line((rx - 10, ry, rx + 10, ry), fill="yellow", width=1)
    draw.line((rx, ry - 10, rx, ry + 10), fill="yellow", width=1)
    draw.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), outline="cyan", width=2)
    draw.text(
        (8, 8),
        f"yellow=requested point, cyan=depth sample, z={depth_m:.4f} m",
        fill="white",
        stroke_width=1,
        stroke_fill="black",
    )
    return result


def _instantiate_initial_observation(config_path: Path, seed: int) -> tuple[Any, dict[str, Any]]:
    config = DictLoader.load(str(config_path))
    try:
        low_level_cfg = config["env"]["cfg"]["low_level"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Config must contain env.cfg.low_level: {config_path}") from exc
    # Instantiate the simulator directly instead of FrankaLiberoCodeEnv.  The
    # latter also initializes SAM3, GraspNet, and IK clients, none of which is
    # part of this perception-only diagnostic.
    env = instantiate(low_level_cfg)
    # Match the evaluation runner's reset call so ``seed=0`` recreates the
    # same initial LIBERO state as ``trial_00`` outputs.
    obs, _ = env.reset(seed=seed, options={"trial": seed})
    return env, obs


def _close_env(env: Any) -> None:
    for owner in (env, getattr(env, "low_level_env", None)):
        close = getattr(owner, "close", None)
        if callable(close):
            close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--model", default="qwen3-vl-8b-local")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--depth-search-radius", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_point_depth_3d_probe"))
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError(f"--repeats must be positive, got {args.repeats}")
    if args.depth_search_radius < 0:
        raise ValueError("--depth-search-radius must be non-negative")

    config_path = args.config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config does not exist: {config_path}")
    run_dir = args.output_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    env = None
    try:
        env, obs = _instantiate_initial_observation(config_path, args.seed)
        camera = obs[args.camera]
        rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
        depth = np.asarray(camera["images"]["depth"], dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
        camera_pose_mat = np.asarray(camera["pose_mat"], dtype=np.float64)
        image = Image.fromarray(rgb, mode="RGB")
        image_path = run_dir / "input_initial_agentview.png"
        image.save(image_path)
        np.save(run_dir / "depth_m.npy", depth)
        np.save(run_dir / "intrinsics.npy", intrinsics)
        np.save(run_dir / "camera_pose_mat.npy", camera_pose_mat)
        image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = _prompt(args.query, image.width, image.height)
        (run_dir / "grounding_prompt.txt").write_text(prompt)

        records = []
        for index in range(1, args.repeats + 1):
            attempt_dir = run_dir / f"attempt_{index:02d}"
            attempt_dir.mkdir()
            print(f"Running {attempt_dir.name} ...", flush=True)
            model_result, response_json, raw_text = _query_point(
                image_data=image_data,
                prompt=prompt,
                model=args.model,
                server_url=args.server_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            requested_xy = _native_point(model_result, width=image.width, height=image.height)
            u, v, depth_m, source, distance_sq = _depth_sample(
                depth,
                requested_xy,
                radius=args.depth_search_radius,
                min_depth=0.05,
                max_depth=5.0,
            )
            point_camera, point_robot_base = _backproject(u, v, depth_m, intrinsics, camera_pose_mat)
            projection = {
                "query": args.query,
                "model_result": model_result,
                "requested_point_native_xy": [round(value, 3) for value in requested_xy],
                "depth_sample_pixel_xy": [u, v],
                "depth_m": round(depth_m, 6),
                "depth_source": source,
                "squared_pixel_offset_from_request": distance_sq,
                "point_camera_m": [round(float(value), 6) for value in point_camera],
                "point_robot_base_m": [round(float(value), 6) for value in point_robot_base],
            }
            (attempt_dir / "grounding_response.json").write_text(
                json.dumps(response_json, indent=2, ensure_ascii=False)
            )
            (attempt_dir / "raw_response.txt").write_text(raw_text)
            (attempt_dir / "projection.json").write_text(json.dumps(projection, indent=2, ensure_ascii=False))
            _overlay(
                image,
                requested_xy=requested_xy,
                sampled_xy=(u, v),
                depth_m=depth_m,
            ).save(attempt_dir / "point_depth_overlay.png")
            records.append({"attempt": attempt_dir.name, **projection})
            print(
                f"  pixel=({u}, {v}), depth={depth_m:.4f} m, "
                f"robot_base={np.round(point_robot_base, 4).tolist()}",
                flush=True,
            )

        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "config_path": str(config_path),
                    "seed": args.seed,
                    "camera": args.camera,
                    "query": args.query,
                    "model": args.model,
                    "image_size": [image.width, image.height],
                    "records": records,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        print(f"Saved results to {run_dir}")
    finally:
        if env is not None:
            _close_env(env)


if __name__ == "__main__":
    main()
