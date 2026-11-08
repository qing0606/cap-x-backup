#!/usr/bin/env python3
"""Independently compare SAM3 box and point prompts from one VLM grounding box.

For each attempt, this script performs the following fixed perception-only
chain, without creating a LIBERO environment or invoking any CaP-X agent:

    RGB + explicit target query -> VLM box (0--1000) -> SAM3 box-prompt masks
                                                   -> SAM3 point-prompt masks

The point-prompt comparison uses the centre of the exact same VLM box.  This
keeps the grounding signal fixed while comparing SAM3 prompt types.  Every SAM
candidate and an overlay is saved for manual inspection, especially useful for
thin articulated components such as drawer handles.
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

from probe_qwen_box_grounding import _native_box, _parse_json_reply, _prompt


DEFAULT_IMAGE = Path(
    "outputs/qwen3.8-max/spatial_0/trial_00/turn_00/input_initial_agentview.png"
)
DEFAULT_QUERY = "the black bowl between the plate and the ramekin"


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
    prompt = _prompt(query, width, height, grid_1000=True)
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
    raw_text = response_json["choices"][0]["message"]["content"] or ""
    return _parse_json_reply(raw_text), response_json, prompt


def _decode_mask(mask_base64: str, shape: list[int], dtype: str | np.dtype) -> np.ndarray:
    return np.frombuffer(base64.b64decode(mask_base64), dtype=np.dtype(dtype)).reshape(tuple(shape)).astype(bool)


def _call_sam3_box(
    *,
    sam3_url: str,
    image_data: str,
    native_box: tuple[float, float, float, float],
    timeout: float,
) -> list[dict[str, Any]]:
    response = requests.post(
        f"{sam3_url}/segment_box",
        json={"image_base64": image_data, "box_xyxy": list(native_box)},
        timeout=timeout,
    )
    response.raise_for_status()
    results = []
    for item in response.json().get("results", []):
        results.append(
            {
                "mask": _decode_mask(item["mask_base64"], item["shape"], np.uint8),
                "box": item["box"],
                "score": float(item["score"]),
                "label": item.get("label", "box_prompt"),
            }
        )
    return results


def _call_sam3_point(
    *,
    sam3_url: str,
    image_data: str,
    native_point: tuple[float, float],
    timeout: float,
) -> list[dict[str, Any]]:
    response = requests.post(
        f"{sam3_url}/segment_point",
        json={"image_base64": image_data, "point_coords": list(native_point)},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    masks = _decode_mask(
        payload.get("masks_base64", ""),
        payload.get("masks_shape", [0, 0, 0]),
        payload.get("masks_dtype", "bool"),
    )
    return [
        {"mask": mask, "score": float(score), "label": "point_prompt"}
        for mask, score in zip(masks, payload.get("scores", []))
    ]


def _draw_overlay(
    image: Image.Image,
    *,
    mask: np.ndarray | None,
    prompt_box: tuple[float, float, float, float],
    point: tuple[float, float],
    label: str,
) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if mask is not None and mask.shape == base.shape[:2]:
        color = np.array([40, 200, 80], dtype=np.uint8)
        base[mask] = (0.52 * base[mask] + 0.48 * color).astype(np.uint8)

    overlay = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(overlay)
    x1, y1, x2, y2 = (int(round(value)) for value in prompt_box)
    draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
    px, py = (int(round(value)) for value in point)
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), outline="yellow", width=2)
    draw.line((px - 9, py, px + 9, py), fill="yellow", width=1)
    draw.line((px, py - 9, px, py + 9), fill="yellow", width=1)
    draw.text((8, 8), label, fill="white", stroke_width=1, stroke_fill="black")
    return overlay


def _save_candidates(
    *,
    output_dir: Path,
    image: Image.Image,
    results: list[dict[str, Any]],
    prompt_box: tuple[float, float, float, float],
    point: tuple[float, float],
    prompt_kind: str,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index, item in enumerate(results):
        mask = np.asarray(item.get("mask"), dtype=bool)
        score = float(item.get("score", 0.0))
        area = int(mask.sum())
        record: dict[str, Any] = {
            "candidate_index": index,
            "score": score,
            "area_pixels": area,
        }
        if "box" in item:
            record["sam_box_xyxy"] = [round(float(value), 3) for value in item["box"]]
        records.append(record)
        label = f"{prompt_kind} candidate {index}: score={score:.3f}, area={area}"
        _draw_overlay(
            image,
            mask=mask,
            prompt_box=prompt_box,
            point=point,
            label=label,
        ).save(output_dir / f"candidate_{index:02d}.png")

    (output_dir / "candidates.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    return records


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
    native_box = _native_box(grounding, width=width, height=height, grid_1000=True)
    point = ((native_box[0] + native_box[2]) * 0.5, (native_box[1] + native_box[3]) * 0.5)

    attempt_dir.mkdir(parents=True, exist_ok=False)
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
                "native_box_xyxy": [round(value, 3) for value in native_box],
                "derived_native_center_point_xy": [round(value, 3) for value in point],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    _draw_overlay(
        image,
        mask=None,
        prompt_box=native_box,
        point=point,
        label="VLM grounding box (red), derived point (yellow)",
    ).save(attempt_dir / "grounding_overlay.png")

    box_results = _call_sam3_box(
        sam3_url=sam3_url,
        image_data=image_data,
        native_box=native_box,
        timeout=timeout,
    )
    point_results = _call_sam3_point(
        sam3_url=sam3_url,
        image_data=image_data,
        native_point=point,
        timeout=timeout,
    )
    box_records = _save_candidates(
        output_dir=attempt_dir / "sam3_box_prompt",
        image=image,
        results=box_results,
        prompt_box=native_box,
        point=point,
        prompt_kind="box",
    )
    point_records = _save_candidates(
        output_dir=attempt_dir / "sam3_point_prompt",
        image=image,
        results=point_results,
        prompt_box=native_box,
        point=point,
        prompt_kind="point",
    )
    return {
        "attempt": attempt_dir.name,
        "grounding": grounding,
        "native_box_xyxy": [round(value, 3) for value in native_box],
        "derived_native_center_point_xy": [round(value, 3) for value in point],
        "sam3_box_candidates": box_records,
        "sam3_point_candidates": point_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--model", default="qwen3-vl-8b-local")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_box_to_sam3_probe"))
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

    sam3_url = args.sam3_url.rstrip("/")

    records = []
    for attempt_index in range(1, args.repeats + 1):
        attempt_name = f"attempt_{attempt_index:02d}"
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
            sam3_url=sam3_url,
        )
        records.append(record)
        print(
            f"  box_masks={len(record['sam3_box_candidates'])}, "
            f"point_masks={len(record['sam3_point_candidates'])}",
            flush=True,
        )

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
    print(f"Saved box-vs-point SAM3 probe to: {run_dir}")


if __name__ == "__main__":
    main()
