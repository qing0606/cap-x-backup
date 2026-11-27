"""Provider-backed high-level perception for CaP-X LIBERO environments.

The code-generation policy only chooses a semantic query.  Pixel grounding,
SAM3 prompting, depth validation, and camera back-projection remain inside the
environment so that visual and oracle perception can later share the same
public API contract.
"""

from __future__ import annotations

import abc
import base64
import io
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import requests
from PIL import Image


DEFAULT_LEARNED_PERCEPTION_CONFIG: dict[str, Any] = {
    "mode": "visual",
    "model": "qwen3-vl-8b-local",
    "server_url": "http://127.0.0.1:8000/v1/chat/completions",
    "temperature": 0.2,
    "max_tokens": 256,
    "timeout_seconds": 600.0,
    "depth_search_radius": 6,
}


@dataclass(frozen=True)
class GroundingResult:
    """Internal result of semantic visual grounding on one current observation."""

    query: str
    intent: str
    camera: str
    point_0to1000: tuple[float, float]
    pixel_xy: tuple[float, float]
    grounding_confidence: float | None
    rgb: np.ndarray
    observation: dict[str, Any]
    raw_response: dict[str, Any]


class PerceptionProvider(abc.ABC):
    """Internal perception backend; never exposed directly to generated code."""

    @abc.abstractmethod
    def ground(self, query: str, intent: str, camera: str = "agentview") -> GroundingResult:
        """Ground ``query`` in the current observation for an object/contact intent."""

    @abc.abstractmethod
    def segment_object(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        """Return an object mask under the common public result contract."""

    @abc.abstractmethod
    def locate_contact_point(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        """Return a metric contact point under the common public result contract."""

    def get_last_trace(self) -> dict[str, Any]:
        """Return internal diagnostics for the most recent provider operation."""
        return {}

    def get_last_debug_payload(self) -> dict[str, Any]:
        """Return non-public image/mask diagnostics for the most recent operation."""
        return {}


def _encode_png(rgb: np.ndarray) -> str:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _parse_json_object(text: str) -> dict[str, Any]:
    candidates = [text.strip()]
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S))
    candidates.extend(re.findall(r"(\{.*\})", text, flags=re.S))
    for candidate in candidates:
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    raise ValueError("Grounding model reply did not contain one JSON object")


def _grounding_prompt(query: str, width: int, height: int, intent: str) -> str:
    if intent == "object":
        point_rule = (
            "Return one point well inside the visible surface of the exact object. "
            "It must be suitable as a point prompt for instance segmentation. "
            "Avoid boundaries, highlights, holes, occlusions, thin ambiguous edges, "
            "and nearby objects."
        )
    elif intent == "contact":
        point_rule = (
            "Return one point on the visible, contactable surface of the exact interactive "
            "component. Avoid boundaries, highlights, holes, occlusions, thin ambiguous edges, "
            "and nearby objects."
        )
    else:
        raise ValueError(f"Unsupported grounding intent: {intent!r}")

    return f"""You are a visual grounding module for robot perception, not a task planner.

Locate exactly this visible physical object or interactive component:
{query}

The supplied RGB image has native size {width} x {height}.
{point_rule}
Do not select the table, background, a containing object, or the whole appliance
when the query asks for a component such as a handle or knob. Do not reason about
grasping, action order, motion planning, or task completion.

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


def _point_to_native(
    result: dict[str, Any], width: int, height: int
) -> tuple[tuple[float, float], tuple[float, float], float | None]:
    point = result.get("point_0_1000")
    if (
        not isinstance(point, list)
        or len(point) != 2
        or not all(isinstance(value, (int, float)) for value in point)
    ):
        raise ValueError(f"Grounding model returned invalid point_0_1000: {point!r}")
    point_0to1000 = (float(point[0]), float(point[1]))
    if not all(0.0 <= value <= 1000.0 for value in point_0to1000):
        raise ValueError(f"Grounding point is outside the requested 0--1000 grid: {point!r}")
    confidence_value = result.get("confidence")
    confidence = (
        float(confidence_value)
        if isinstance(confidence_value, (int, float)) and np.isfinite(confidence_value)
        else None
    )
    native = (
        point_0to1000[0] * (width - 1) / 1000.0,
        point_0to1000[1] * (height - 1) / 1000.0,
    )
    return point_0to1000, native, confidence


class VisualPerceptionProvider(PerceptionProvider):
    """Qwen-VL semantic point grounding with legacy internal helpers."""

    def __init__(
        self,
        observation_fn: Callable[[], dict[str, Any]],
        sam3_point_prompt_fn: Callable[[Image.Image, tuple[float, float]], list[dict[str, Any]]],
        config: dict[str, Any] | None = None,
    ) -> None:
        merged = {**DEFAULT_LEARNED_PERCEPTION_CONFIG, **(config or {})}
        self._observation_fn = observation_fn
        self._sam3_point_prompt_fn = sam3_point_prompt_fn
        self._model = str(merged["model"])
        self._server_url = str(merged["server_url"])
        self._temperature = float(merged["temperature"])
        self._max_tokens = int(merged["max_tokens"])
        self._timeout = float(merged["timeout_seconds"])
        self._depth_search_radius = int(merged["depth_search_radius"])
        if self._depth_search_radius < 0:
            raise ValueError("perception.depth_search_radius must be non-negative")
        self._last_trace: dict[str, Any] = {}
        self._last_debug_payload: dict[str, Any] = {}

    def get_last_trace(self) -> dict[str, Any]:
        return dict(self._last_trace)

    def get_last_debug_payload(self) -> dict[str, Any]:
        return dict(self._last_debug_payload)

    def ground(self, query: str, intent: str, camera: str = "agentview") -> GroundingResult:
        self._last_trace = {
            "provider": "visual",
            "intent": intent,
            "query": query,
            "camera": camera,
            "model": self._model,
        }
        self._last_debug_payload = {}
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        observation = self._observation_fn()
        if camera not in observation:
            raise KeyError(f"Unknown camera {camera!r}; available cameras: {sorted(observation.keys())}")
        try:
            rgb = np.asarray(observation[camera]["images"]["rgb"], dtype=np.uint8)
        except KeyError as exc:
            raise KeyError(f"Camera {camera!r} does not provide RGB observations") from exc
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb.shape}")
        height, width = rgb.shape[:2]
        prompt = _grounding_prompt(query, width, height, intent)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_png(rgb)}"}},
                    ],
                }
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": False,
        }
        # Qwen3.5 otherwise emits a reasoning response before the required
        # JSON object. This provider must receive JSON only.
        if self._model.startswith("qwen3.5-"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        response = requests.post(
            self._server_url,
            json=payload,
            timeout=self._timeout,
        )
        response.raise_for_status()
        response_json = response.json()
        content = response_json["choices"][0]["message"]["content"] or ""
        raw_result = _parse_json_object(content)
        point_0to1000, pixel_xy, confidence = _point_to_native(raw_result, width, height)
        self._last_trace = {
            "provider": "visual",
            "intent": intent,
            "query": query,
            "camera": camera,
            "model": self._model,
            "point_0to1000": [round(value, 3) for value in point_0to1000],
            "pixel_xy": [round(value, 3) for value in pixel_xy],
            "grounding_confidence": confidence,
        }
        return GroundingResult(
            query=query,
            intent=intent,
            camera=camera,
            point_0to1000=point_0to1000,
            pixel_xy=pixel_xy,
            grounding_confidence=confidence,
            rgb=rgb,
            observation=observation,
            raw_response=raw_result,
        )

    def segment_object(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        grounded = self.ground(query, intent="object", camera=camera)
        results = self._sam3_point_prompt_fn(Image.fromarray(grounded.rgb), grounded.pixel_xy)
        if not results:
            self._last_trace.update(
                {
                    "perception_stage": "segmentation",
                    "perception_status": "error",
                    "perception_error": "SAM3 returned no masks",
                }
            )
            raise RuntimeError("SAM3 returned no mask candidates")
        ranked = sorted(results, key=lambda item: float(item.get("score", float("-inf"))), reverse=True)
        selected = ranked[0]
        mask = np.asarray(selected.get("mask"), dtype=bool)
        if mask.shape != grounded.rgb.shape[:2] or not mask.any():
            self._last_trace.update(
                {
                    "perception_stage": "segmentation",
                    "perception_status": "error",
                    "perception_error": "invalid SAM3 mask",
                }
            )
            raise RuntimeError(f"SAM3 returned an invalid mask with shape {mask.shape}")
        candidates = [
            {
                "score": round(float(item.get("score", 0.0)), 4),
                "area_pixels": int(np.asarray(item.get("mask", []), dtype=bool).sum()),
            }
            for item in ranked
        ]
        self._last_trace.update(
            {
                "perception_stage": "segmentation",
                "perception_status": "ok",
                "candidate_count": len(ranked),
                "candidates": candidates,
                "selected_candidate": 0,
            }
        )
        self._last_debug_payload = {
            "kind": "segmentation",
            "rgb": grounded.rgb,
            "point_xy": grounded.pixel_xy,
            "results": ranked,
        }
        return {
            "mask": mask,
            "pixel_xy": np.asarray(grounded.pixel_xy, dtype=np.float64),
            "grounding_confidence": grounded.grounding_confidence,
            "segmentation_score": float(selected.get("score", 0.0)),
        }

    def locate_contact_point(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        grounded = self.ground(query, intent="contact", camera=camera)
        camera_obs = grounded.observation[camera]
        try:
            depth = np.asarray(camera_obs["images"]["depth"], dtype=np.float64)
            intrinsics = np.asarray(camera_obs["intrinsics"], dtype=np.float64)
            pose_mat = np.asarray(camera_obs["pose_mat"], dtype=np.float64)
        except KeyError as exc:
            raise KeyError(f"Camera {camera!r} does not provide the required RGB-D calibration") from exc
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.shape != grounded.rgb.shape[:2]:
            raise ValueError(f"Depth shape {depth.shape} does not match RGB shape {grounded.rgb.shape[:2]}")
        u, v, depth_m, source, distance_sq = self._sample_depth(depth, grounded.pixel_xy)
        point_camera, point_robot_base = self._backproject(u, v, depth_m, intrinsics, pose_mat)
        self._last_trace.update(
            {
                "perception_stage": "depth_backprojection",
                "perception_status": "ok",
                "depth_sample_pixel_xy": [u, v],
                "depth_m": round(depth_m, 6),
                "depth_source": source,
                "squared_pixel_offset_from_request": distance_sq,
                "point_robot_base_m": [round(float(value), 6) for value in point_robot_base],
            }
        )
        self._last_debug_payload = {
            "kind": "contact_point",
            "rgb": grounded.rgb,
            "requested_pixel_xy": grounded.pixel_xy,
            "depth_pixel_xy": (u, v),
            "depth_m": depth_m,
        }
        return {
            "point_robot_base_m": point_robot_base,
            "pixel_xy": np.asarray(grounded.pixel_xy, dtype=np.float64),
            "depth_pixel_xy": np.asarray([u, v], dtype=np.int64),
            "depth_m": depth_m,
            "grounding_confidence": grounded.grounding_confidence,
        }

    def _sample_depth(
        self, depth: np.ndarray, point_xy: tuple[float, float]
    ) -> tuple[int, int, float, str, int]:
        height, width = depth.shape
        u = int(np.clip(round(point_xy[0]), 0, width - 1))
        v = int(np.clip(round(point_xy[1]), 0, height - 1))

        def valid(value: float) -> bool:
            return bool(np.isfinite(value) and 0.05 <= value <= 5.0)

        direct = float(depth[v, u])
        if valid(direct):
            return u, v, direct, "requested_pixel", 0
        candidates: list[tuple[int, int, int, float]] = []
        for dy in range(-self._depth_search_radius, self._depth_search_radius + 1):
            for dx in range(-self._depth_search_radius, self._depth_search_radius + 1):
                distance_sq = dx * dx + dy * dy
                if distance_sq > self._depth_search_radius * self._depth_search_radius:
                    continue
                cx, cy = u + dx, v + dy
                if not (0 <= cx < width and 0 <= cy < height):
                    continue
                value = float(depth[cy, cx])
                if valid(value):
                    candidates.append((distance_sq, cy, cx, value))
        if not candidates:
            self._last_trace.update(
                {
                    "perception_stage": "depth_backprojection",
                    "perception_status": "error",
                    "perception_error": "no valid local depth",
                }
            )
            raise RuntimeError(
                f"No valid depth within {self._depth_search_radius} pixels of requested point {(u, v)}"
            )
        distance_sq, cy, cx, value = min(candidates)
        return cx, cy, value, "nearest_valid_pixel", distance_sq

    @staticmethod
    def _backproject(
        u: int, v: int, depth_m: float, intrinsics: np.ndarray, pose_mat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if intrinsics.shape != (3, 3) or pose_mat.shape != (4, 4):
            raise ValueError(
                f"Expected intrinsics (3, 3) and pose_mat (4, 4), got {intrinsics.shape} and {pose_mat.shape}"
            )
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
        cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
        point_camera = np.array(
            [(u - cx) * depth_m / fx, (v - cy) * depth_m / fy, depth_m], dtype=np.float64
        )
        point_robot_base = (pose_mat @ np.concatenate([point_camera, [1.0]]))[:3]
        return point_camera, point_robot_base


class OraclePerceptionProvider(PerceptionProvider):
    """Reserved provider type for future simulation-only oracle perception.

    The public return schemas must match :class:`VisualPerceptionProvider`.
    It intentionally has no implementation yet: selecting the task target from
    BDDL would leak planning information rather than supply oracle perception.
    """

    def __init__(self, *_: Any, **__: Any) -> None:
        self._last_trace = {"provider": "oracle", "perception_status": "unimplemented"}

    def get_last_trace(self) -> dict[str, Any]:
        return dict(self._last_trace)

    def ground(self, query: str, intent: str, camera: str = "agentview") -> GroundingResult:
        raise NotImplementedError("Oracle perception is reserved but not implemented yet")

    def segment_object(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        raise NotImplementedError("Oracle perception is reserved but not implemented yet")

    def locate_contact_point(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        raise NotImplementedError("Oracle perception is reserved but not implemented yet")


def build_perception_provider(
    *,
    observation_fn: Callable[[], dict[str, Any]],
    sam3_point_prompt_fn: Callable[[Image.Image, tuple[float, float]], list[dict[str, Any]]],
    config: dict[str, Any] | None,
) -> PerceptionProvider:
    merged = {**DEFAULT_LEARNED_PERCEPTION_CONFIG, **(config or {})}
    mode = str(merged["mode"])
    if mode == "visual":
        return VisualPerceptionProvider(observation_fn, sam3_point_prompt_fn, merged)
    if mode == "oracle":
        return OraclePerceptionProvider()
    raise ValueError(f"perception.mode must be 'visual' or 'oracle', got {mode!r}")
