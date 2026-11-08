#!/usr/bin/env python3
"""Probe a VLM's *visual grounding only* by asking it for a target box.

This diagnostic does not run LIBERO or any CaP-X API.  It sends one saved RGB
image and one explicit target query to an OpenAI-compatible VLM endpoint, then
saves its returned bounding box and an overlay.  The prompt deliberately does
not mention grasping, task planning, action order, or robot control.

The model always returns the shared 0--1000 coordinate grid.  The script
converts that result to native pixels only for validation and visualization.
This isolates visual grounding before the model is used as a perception
module, without mixing in an alternative coordinate protocol.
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
DEFAULT_QUERY = "the black bowl between the plate and the ramekin"


def _parse_json_reply(text: str) -> dict[str, Any]:
    """Extract one JSON object from a plain or fenced model reply."""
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


def _prompt(query: str, width: int, height: int, *, grid_1000: bool) -> str:
    if grid_1000:
        coordinate_instruction = """Use the 0--1000 coordinate grid: [0, 0] is the top-left image corner;
[1000, 1000] is the bottom-right image corner; x increases rightward and y increases downward.
Do NOT return native image pixels."""
        box_field = '"box_0_1000": [x1, y1, x2, y2]'
    else:
        coordinate_instruction = f"""Use native image pixels: x is in [0, {width - 1}] and y is in
[0, {height - 1}]. The origin is the top-left corner; x increases rightward and y increases downward."""
        box_field = '"box_xyxy": [x1, y1, x2, y2]'

    return f"""You are a visual grounding module for robot perception, not a task planner.

Locate exactly this visible physical object or interactive component:
{query}

The supplied RGB image has native size {width} x {height}.
Return one tight bounding box around the visible extent of that exact target only.
Do not select nearby objects, the background, the table, a containing object, or the whole appliance
when the query asks for a component such as a handle or knob. Do not reason about grasping, action
order, motion planning, or how to complete a task.

{coordinate_instruction}

Return ONLY one valid JSON object, without Markdown or explanation:
{{
  "target": "short description of the localized object/component",
  {box_field},
  "confidence": 0.0
}}
"""


def _native_box(
    result: dict[str, Any], *, width: int, height: int, grid_1000: bool
) -> tuple[float, float, float, float]:
    key = "box_0_1000" if grid_1000 else "box_xyxy"
    box = result.get(key)
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(isinstance(value, (int, float)) for value in box)
    ):
        raise ValueError(f"Model returned invalid {key}: {box!r}")

    x1, y1, x2, y2 = (float(value) for value in box)
    if grid_1000:
        if not all(0 <= value <= 1000 for value in (x1, y1, x2, y2)):
            raise ValueError(f"0--1000 box {box!r} is outside the requested grid")
        x1, x2 = x1 * (width - 1) / 1000.0, x2 * (width - 1) / 1000.0
        y1, y2 = y1 * (height - 1) / 1000.0, y2 * (height - 1) / 1000.0
    elif not (
        0 <= x1 < width and 0 <= x2 < width and 0 <= y1 < height and 0 <= y2 < height
    ):
        raise ValueError(f"native box {box!r} is outside {width}x{height}")

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"box must satisfy x1 < x2 and y1 < y2, got {box!r}")
    return x1, y1, x2, y2


def _draw_box_overlay(
    image: Image.Image, box: tuple[float, float, float, float], label: str
) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
    draw.text((max(4, x1), max(4, y1 - 16)), label, fill="red", stroke_width=1, stroke_fill="white")
    return overlay


def _run_variant(
    *,
    run_dir: Path,
    variant_name: str,
    image: Image.Image,
    image_data: str,
    query: str,
    model: str,
    server_url: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    grid_1000: bool,
) -> dict[str, Any]:
    variant_dir = run_dir / variant_name
    variant_dir.mkdir()
    width, height = image.size
    prompt = _prompt(query, width, height, grid_1000=grid_1000)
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
    response = requests.post(server_url, json=payload, timeout=timeout)
    response.raise_for_status()
    response_json = response.json()
    text = response_json["choices"][0]["message"]["content"] or ""
    (variant_dir / "response.json").write_text(json.dumps(response_json, indent=2, ensure_ascii=False))
    (variant_dir / "raw_response.txt").write_text(text)

    result = _parse_json_reply(text)
    native_box = _native_box(result, width=width, height=height, grid_1000=grid_1000)
    record = {
        "variant": variant_name,
        "coordinate_convention": "0_to_1000" if grid_1000 else "native_pixels",
        "query": query,
        "model_result": result,
        "native_box_xyxy": [round(value, 3) for value in native_box],
        "image_size": [width, height],
    }
    (variant_dir / "parsed_result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    _draw_box_overlay(image, native_box, variant_name).save(variant_dir / "box_overlay.png")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Exact object/component to localize.")
    parser.add_argument("--model", default="qwen3-vl-4b-local")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Independent grounding requests using the same image and query.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_box_grounding_probe"))
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError(f"--repeats must be positive, got {args.repeats}")

    image_path = args.image.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    run_dir = args.output_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    records: list[dict[str, Any]] = []
    for attempt_index in range(1, args.repeats + 1):
        name = f"attempt_{attempt_index:02d}"
        grid_1000 = True
        print(f"Running {name} ...", flush=True)
        try:
            record = _run_variant(
                run_dir=run_dir,
                variant_name=name,
                image=image,
                image_data=image_data,
                query=args.query,
                model=args.model,
                server_url=args.server_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                grid_1000=grid_1000,
            )
        except Exception as exc:
            variant_dir = run_dir / name
            variant_dir.mkdir(exist_ok=True)
            (variant_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            raise
        records.append(record)
        print(f"  target={record['model_result'].get('target')!r}, native_box={record['native_box_xyxy']}")

    summary = {
        "image": str(image_path),
        "query": args.query,
        "model": args.model,
        "temperature": args.temperature,
        "repeats": args.repeats,
        "records": records,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved box-grounding probe to: {run_dir}")


if __name__ == "__main__":
    main()
