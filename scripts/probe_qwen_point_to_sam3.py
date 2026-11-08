#!/usr/bin/env python3
"""Probe perception-only VLM point grounding followed by SAM3 point segmentation.

For each independent attempt this script performs, without creating a LIBERO
environment or calling the CaP-X planner:

    RGB + explicit target query -> VLM point (0--1000) -> SAM3 point masks

The VLM is only asked to localize an explicitly named object/component.  It is
not asked to plan, grasp, or write code.  This lets us test whether a small VLM
can replace the planner as the source of SAM3 point prompts.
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

from probe_qwen_box_grounding import _parse_json_reply


DEFAULT_IMAGE = Path(
    "outputs/qwen3.8-max/spatial_0/trial_00/turn_00/input_initial_agentview.png"
)
DEFAULT_QUERY = "the black bowl between the plate and the ramekin"


def _prompt(query: str, width: int, height: int) -> str:
    return f"""You are a visual grounding module for robot perception, not a task planner.

Locate exactly this visible physical object or interactive component:
{query}

The supplied RGB image has native size {width} x {height}.
Return ONE point well inside the visible surface of that exact target. The point
must be far from boundaries, highlights, holes, occlusions, thin edges, and
nearby objects. Do not select the table, background, a containing object, or a
whole appliance when the query asks for a component such as a handle or knob.
Do not reason about grasping, action order, motion planning, or task completion.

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


def _call_grounder(
    *,
    image_data: str,
    query: str,
    width: int,
    height: int,
    model: str,
    server_url: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    prompt = _prompt(query, width, height)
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
    return _parse_json_reply(raw_text), response_json, prompt


def _decode_masks(payload: dict[str, Any]) -> np.ndarray:
    shape = payload.get("masks_shape", [0, 0, 0])
    if not payload.get("masks_base64") or not shape or int(shape[0]) == 0:
        return np.empty((0, 0, 0), dtype=bool)
    return np.frombuffer(
        base64.b64decode(payload["masks_base64"]),
        dtype=np.dtype(payload.get("masks_dtype", "bool")),
    ).reshape(tuple(shape)).astype(bool)


def _call_sam3(
    *, sam3_url: str, image_data: str, native_point: tuple[float, float], timeout: float
) -> list[dict[str, Any]]:
    response = requests.post(
        f"{sam3_url}/segment_point",
        json={"image_base64": image_data, "point_coords": list(native_point)},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    masks = _decode_masks(payload)
    return [
        {"mask": mask, "score": float(score)}
        for mask, score in zip(masks, payload.get("scores", []))
    ]


def _overlay(image: Image.Image, mask: np.ndarray | None, point: tuple[float, float], label: str) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if mask is not None and mask.shape == base.shape[:2]:
        color = np.array([40, 200, 80], dtype=np.uint8)
        base[mask] = (0.52 * base[mask] + 0.48 * color).astype(np.uint8)
    result = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(result)
    px, py = (int(round(value)) for value in point)
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), outline="yellow", width=2)
    draw.line((px - 9, py, px + 9, py), fill="yellow", width=1)
    draw.line((px, py - 9, px, py + 9), fill="yellow", width=1)
    draw.text((8, 8), label, fill="white", stroke_width=1, stroke_fill="black")
    return result


def _run_attempt(
    *,
    attempt_dir: Path,
    image: Image.Image,
    image_data: str,
    query: str,
    model: str,
    server_url: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    sam3_url: str,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=False)
    width, height = image.size
    grounding, response_json, prompt = _call_grounder(
        image_data=image_data,
        query=query,
        width=width,
        height=height,
        model=model,
        server_url=server_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    point = _native_point(grounding, width=width, height=height)
    image.save(attempt_dir / "input_agentview.png")
    (attempt_dir / "grounding_prompt.txt").write_text(prompt)
    (attempt_dir / "grounding_response.json").write_text(
        json.dumps(response_json, indent=2, ensure_ascii=False)
    )
    (attempt_dir / "grounding_result.json").write_text(
        json.dumps(
            {
                "query": query,
                "model_result": grounding,
                "native_point_xy": [round(value, 3) for value in point],
                "image_size": [width, height],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    _overlay(image, None, point, "VLM point grounding").save(attempt_dir / "grounding_overlay.png")

    results = _call_sam3(sam3_url=sam3_url, image_data=image_data, native_point=point, timeout=timeout)
    sam_dir = attempt_dir / "sam3_point_prompt"
    sam_dir.mkdir()
    candidates = []
    for index, item in enumerate(results):
        mask = np.asarray(item["mask"], dtype=bool)
        score = float(item["score"])
        area = int(mask.sum())
        candidates.append({"candidate_index": index, "score": score, "area_pixels": area})
        _overlay(image, mask, point, f"point candidate {index}: score={score:.3f}, area={area}").save(
            sam_dir / f"candidate_{index:02d}.png"
        )
    (sam_dir / "candidates.json").write_text(json.dumps(candidates, indent=2, ensure_ascii=False))
    return {
        "attempt": attempt_dir.name,
        "grounding": grounding,
        "native_point_xy": [round(value, 3) for value in point],
        "sam3_point_candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--model", default="qwen3-vl-8b-local")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_point_to_sam3_probe"))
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

    records = []
    for index in range(1, args.repeats + 1):
        attempt_name = f"attempt_{index:02d}"
        print(f"Running {attempt_name} ...", flush=True)
        record = _run_attempt(
            attempt_dir=run_dir / attempt_name,
            image=image,
            image_data=image_data,
            query=args.query,
            model=args.model,
            server_url=args.server_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            sam3_url=args.sam3_url.rstrip("/"),
        )
        records.append(record)
        print(f"  sam3_masks={len(record['sam3_point_candidates'])}", flush=True)

    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "image": str(image_path),
                "query": args.query,
                "model": args.model,
                "sam3_url": args.sam3_url,
                "temperature": args.temperature,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Saved results to {run_dir}")


if __name__ == "__main__":
    main()
