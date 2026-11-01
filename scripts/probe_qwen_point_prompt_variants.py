#!/usr/bin/env python3
"""Compare Qwen visual-point prompts and coordinate conventions.

This is an isolated diagnostic utility.  It only sends an already-saved RGB
image to the configured OpenAI-compatible model endpoint; it does not start
LIBERO, SAM3, Contact-GraspNet, or alter CaP-X trials.

The default run is a 2 x 2 controlled comparison:
    * prompt: base vs. grounding-oriented
    * coordinates: native pixels vs. a 0--1000 grid

All variants use the same image, task, model parameters, and call order.  A
separate directory is written for each variant so the returned coordinate and
the rendered native-pixel overlay can be inspected side by side.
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
    """Extract a single JSON object from a plain or fenced response."""
    candidates = [text.strip()]
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S))
    candidates.extend(re.findall(r"(\{.*\})", text, flags=re.S))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model reply did not contain a JSON object")


def _draw_point_overlay(image: Image.Image, point_xy: tuple[float, float], label: str) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    x, y = (int(round(point_xy[0])), int(round(point_xy[1])))
    radius = 10
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline="red", width=3)
    draw.line((x - 16, y, x + 16, y), fill="red", width=2)
    draw.line((x, y - 16, x, y + 16), fill="red", width=2)
    draw.text((max(4, x + 14), max(4, y + 14)), label, fill="red", stroke_width=1, stroke_fill="white")
    return overlay


def _prompt(task: str, width: int, height: int, *, improved: bool, grid_1000: bool) -> str:
    if grid_1000:
        coordinate_instruction = """Use the 0--1000 coordinate grid: [0, 0] is the top-left image corner;
[1000, 1000] is the bottom-right image corner; x increases rightward and y increases downward.
Do NOT return native image pixels."""
        point_description = '"point_0_1000": [x, y]'
    else:
        coordinate_instruction = f"""Use native image pixels: x increases rightward in [0, {width - 1}],
y increases downward in [0, {height - 1}]."""
        point_description = '"point_xy": [x, y]'

    if not improved:
        reasoning_instruction = """Identify the object that the robot must grasp first. Return one point safely
inside the visible surface of that grasp target, not on its boundary, the table, or a neighboring object."""
    else:
        reasoning_instruction = """First determine the single physical object that must be contacted first to
perform the task. Visually locate that exact object in the supplied image. Then choose a point well inside its
visible, graspable surface: avoid its boundary, highlights, occlusions, the table, and all neighbouring objects.
Do not choose the destination object unless it is also the object contacted first. Before responding, verify
that your chosen point lies on the target object in the image."""

    return f"""You are evaluating visual pixel localization for a robot manipulation task.

Task: {task}

The image below is an agentview RGB image of native size {width} x {height}.
{reasoning_instruction}

{coordinate_instruction}

Return ONLY one valid JSON object, with no Markdown, explanation, or Python code:
{{
  "grasp_target": "short physical-object description",
  {point_description},
  "confidence": 0.0
}}
"""


def _native_point(result: dict[str, Any], *, width: int, height: int, grid_1000: bool) -> tuple[float, float]:
    key = "point_0_1000" if grid_1000 else "point_xy"
    point = result.get(key)
    if (
        not isinstance(point, list)
        or len(point) != 2
        or not all(isinstance(value, (int, float)) for value in point)
    ):
        raise ValueError(f"Model returned invalid {key}: {point!r}")

    x, y = float(point[0]), float(point[1])
    if grid_1000:
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise ValueError(f"0--1000 point {point!r} is outside the requested grid")
        return x * (width - 1) / 1000.0, y * (height - 1) / 1000.0
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"native point {point!r} is outside {width}x{height}")
    return x, y


def _run_variant(
    *,
    run_dir: Path,
    variant_name: str,
    image: Image.Image,
    image_data: str,
    task: str,
    model: str,
    server_url: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    improved: bool,
    grid_1000: bool,
) -> dict[str, Any]:
    variant_dir = run_dir / variant_name
    variant_dir.mkdir()
    width, height = image.size
    prompt = _prompt(task, width, height, improved=improved, grid_1000=grid_1000)
    (variant_dir / "prompt.txt").write_text(prompt)
    image.save(variant_dir / "input_agentview.png")

    payload = {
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
    }
    try:
        response = requests.post(server_url, json=payload, timeout=timeout)
        response.raise_for_status()
        response_json = response.json()
        text = response_json["choices"][0]["message"]["content"] or ""
        (variant_dir / "response.json").write_text(json.dumps(response_json, indent=2, ensure_ascii=False))
        (variant_dir / "raw_response.txt").write_text(text)
        result = _parse_json_reply(text)
        point_native = _native_point(result, width=width, height=height, grid_1000=grid_1000)
        record = {
            "variant": variant_name,
            "coordinate_convention": "0_to_1000" if grid_1000 else "native_pixels",
            "prompt_style": "grounding_oriented" if improved else "base",
            "model_result": result,
            "native_point_xy": [round(point_native[0], 3), round(point_native[1], 3)],
            "image_size": [width, height],
        }
        (variant_dir / "parsed_result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        label = f"{variant_name}: ({point_native[0]:.1f}, {point_native[1]:.1f})"
        _draw_point_overlay(image, point_native, label).save(variant_dir / "point_overlay.png")
        return record
    except Exception as exc:
        (variant_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--model", default="qwen3.8-max")
    parser.add_argument("--server-url", default="http://127.0.0.1:8110/chat/completions")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_point_prompt_ablation"))
    args = parser.parse_args()

    image_path = args.image.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    run_dir = args.output_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    variants = [
        ("01_base_native", False, False),
        ("02_grounded_native", True, False),
        ("03_base_0to1000", False, True),
        ("04_grounded_0to1000", True, True),
    ]
    records: list[dict[str, Any]] = []
    for name, improved, grid_1000 in variants:
        print(f"Running {name} ...", flush=True)
        record = _run_variant(
            run_dir=run_dir,
            variant_name=name,
            image=image,
            image_data=image_data,
            task=args.task,
            model=args.model,
            server_url=args.server_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            improved=improved,
            grid_1000=grid_1000,
        )
        records.append(record)
        print(f"  target={record['model_result'].get('grasp_target')!r}, native_point={record['native_point_xy']}")

    summary = {
        "image": str(image_path),
        "task": args.task,
        "model": args.model,
        "temperature": args.temperature,
        "records": records,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved 2x2 ablation to: {run_dir}")


if __name__ == "__main__":
    main()
