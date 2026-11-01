#!/usr/bin/env python3
"""One-shot visual probe for Qwen's grasp-target pixel localization.

This utility does not launch LIBERO, SAM3, Contact-GraspNet, or any CaP-X
trial. It sends one task string plus one saved agentview image to the existing
OpenAI-compatible model proxy and stores the raw reply and a point overlay in
a separate output directory.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw


DEFAULT_IMAGE = Path(
    "outputs/qwen3.8-max/spatial_0/trial_00/turn_00/input_initial_agentview.png"
)
DEFAULT_TASK = "Place the black bowl that is between the plate and the ramekin on the plate."


def _parse_json_reply(text: str) -> dict[str, Any]:
    """Extract one JSON object from a plain or fenced model response."""
    candidates = [text.strip()]
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S))
    candidates.extend(re.findall(r"(\{.*\})", text, flags=re.S))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model reply did not contain a JSON object")


def _draw_point_overlay(image: Image.Image, point_xy: list[float]) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    x, y = (int(round(point_xy[0])), int(round(point_xy[1])))
    radius = 10
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline="red", width=3)
    draw.line((x - 16, y, x + 16, y), fill="red", width=2)
    draw.line((x, y - 16, x, y + 16), fill="red", width=2)
    draw.text((max(4, x + 14), max(4, y + 14)), f"({x}, {y})", fill="red", stroke_width=1, stroke_fill="white")
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--model", default="qwen3.8-max")
    parser.add_argument("--server-url", default="http://127.0.0.1:8110/chat/completions")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_point_probe"))
    args = parser.parse_args()

    image_path = args.image.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    run_dir = args.output_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = f"""You are evaluating visual pixel localization for a robot grasping task.

Task: {args.task}

The image below is the agentview RGB image with native size {width} x {height} pixels.
Identify the object that the robot must grasp first. Return one pixel safely inside
the visible surface of that grasp target, not on its boundary, the table, or a
neighboring object. Coordinates must use the native image convention: x increases
to the right in [0, {width - 1}], y increases downward in [0, {height - 1}].

Return ONLY this JSON object, with no Markdown and no Python code:
{{
  "grasp_target": "short object description",
  "point_xy": [x, y],
  "confidence": 0.0
}}
"""
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_data}"},
                    },
                ],
            }
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": False,
    }

    (run_dir / "prompt.txt").write_text(prompt)
    image.save(run_dir / "input_agentview.png")
    try:
        response = requests.post(args.server_url, json=payload, timeout=args.timeout)
        response.raise_for_status()
        response_json = response.json()
        text = response_json["choices"][0]["message"]["content"]
        (run_dir / "response.json").write_text(
            json.dumps(response_json, indent=2, ensure_ascii=False)
        )
        (run_dir / "raw_response.txt").write_text(text or "")
        result = _parse_json_reply(text or "")
    except Exception as exc:
        (run_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        raise

    point_xy = result.get("point_xy")
    if (
        not isinstance(point_xy, list)
        or len(point_xy) != 2
        or not all(isinstance(value, (int, float)) for value in point_xy)
    ):
        raise ValueError(f"Model returned invalid point_xy: {point_xy!r}")
    if not (0 <= point_xy[0] < width and 0 <= point_xy[1] < height):
        raise ValueError(f"Model point {point_xy} lies outside {width}x{height} image")

    (run_dir / "parsed_point.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    _draw_point_overlay(image, point_xy).save(run_dir / "point_overlay.png")

    print(f"Target: {result.get('grasp_target', '')}")
    print(f"Point: ({point_xy[0]}, {point_xy[1]}) on {width}x{height}")
    print(f"Saved probe result to: {run_dir}")


if __name__ == "__main__":
    main()
