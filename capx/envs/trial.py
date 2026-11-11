"""Single-trial execution for CaP-X environments.

This module handles single trial execution including code generation,
multi-turn decisions, and visual feedback. It contains the core trial
loop extracted from launch.py, covering:

- Initial code generation and oracle code handling
- Code block execution with multi-turn regeneration
- Visual feedback capture and image/video differencing
- Trial artifact saving (code, logs, per-turn videos, combined video)
"""

from __future__ import annotations

import base64
import copy
import gc
import io
import json
import os
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image

from capx.envs.configs.instantiate import instantiate
from capx.envs.tasks.base import CodeExecutionEnvBase

from capx.llm.client import (
    VLM_MODELS,
    ModelQueryArgs,
    query_model as _query_model,
    query_model_ensemble as _query_model_ensemble,
    query_single_model_ensemble as _query_single_model_ensemble,
)
from capx.utils.launch_utils import (
    TrialSummary,
    _build_multi_turn_decision_prompt,
    _build_multi_turn_decision_prompt_legacy,
    _extract_code,
    _get_visual_feedback,
    _parse_multi_turn_decision,
    _save_trial_artifacts,
    _trial_artifact_dir,
)
from capx.utils.video_utils import _encode_video_base64, _write_video

# Use TYPE_CHECKING to avoid circular imports for type hints only
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from capx.envs.launch import LaunchArgs


MULTITURN_LIMIT = 10

# ---------------------------------------------------------------------------
# Shared formatting helpers
# ---------------------------------------------------------------------------

def _annotate_code_blocks(
    code_blocks: list[str],
    code_block_metadata: list[dict[str, Any]],
) -> str:
    """Join code blocks into a single string with ``# Code block N`` headers."""
    annotated = []
    for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata, strict=False)):
        annotated.append(f"# Code block {i}\n{block}")
    return "\n\n".join(annotated)


def _save_model_code_round(
    config: dict[str, Any],
    trial: int,
    round_idx: int,
    decision: str,
    code_blocks: list[str],
    *,
    turn_index: int,
    raw_response: str | None = None,
) -> None:
    """Persist one model generation inside the turn that will execute it."""
    output_dir = config.get("output_dir")
    if not output_dir:
        return

    turn_dir = _turn_dir(config, trial, turn_index)
    os.makedirs(turn_dir, exist_ok=True)
    path = os.path.join(turn_dir, f"model_code_round_{round_idx:02d}_{decision}.py")
    parts = [
        f"# Model generation round {round_idx} ({decision}).",
        "# Each section below is one code block returned in this response.",
    ]
    for block_idx, block in enumerate(code_blocks):
        parts.extend((f"\n# --- Returned code block {block_idx} ---", block))
    if not code_blocks:
        parts.append("# No Python code block was returned.")
    with open(path, "w") as f:
        f.write("\n".join(parts) + "\n")
    if raw_response is not None:
        with open(
            os.path.join(turn_dir, f"model_response_round_{round_idx:02d}_{decision}.txt"), "w"
        ) as f:
            f.write(raw_response)


def _build_log_lines(
    final_code: str,
    info_step: dict[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    num_regenerations: int,
    num_finishes: int,
    num_code_blocks: int,
    *,
    prefix: str = "",
    stderr_override: str | None = None,
) -> list[str]:
    """Build the standard log-line list used for both normal and timeout summaries."""
    stderr = stderr_override if stderr_override is not None else info_step.get("stderr", "")
    lines = ["-" * 100]
    if prefix:
        lines.append(prefix)
    lines.extend([
        "Generated program:",
        final_code if final_code else "(no program available)",
        "\n\nEnvironment response:",
        f"  Sandbox failed: {info_step.get('sandbox_rc', 1)}",
        f"  Stdout: {info_step.get('stdout', '')}",
        f"  Stderr: {stderr}",
        f"  Reward: {reward}",
        f"  Task Completed: {info_step.get('task_completed', False)}",
        f"  Terminated: {terminated}, Truncated: {truncated}",
        f"  Num Regenerations: {num_regenerations}",
        f"  Num Finishes: {num_finishes}",
        f"  Num Code Blocks: {num_code_blocks}",
        "-" * 100,
    ])
    return lines


# ---------------------------------------------------------------------------
# Trial video directory helper
# ---------------------------------------------------------------------------

def _trial_video_dir(
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
) -> str:
    """Return the stable output directory path used by one trial's artifacts."""
    if not config.get("output_dir"):
        return ""
    return str(_trial_artifact_dir(config, trial))


def _turn_dir(config: dict[str, Any], trial: int, turn_index: int) -> str:
    """Return the stable directory that contains one executed code turn."""
    return os.path.join(_trial_video_dir(config, trial, {}, 0.0), f"turn_{turn_index:02d}")


def _relative_to_trial(path: str, trial_dir: str) -> str:
    """Return a portable artifact path relative to one trial directory."""
    return os.path.relpath(path, trial_dir)


def _git_revision() -> str | None:
    """Return the current source revision when the checkout is available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _task_metadata(env: CodeExecutionEnvBase) -> dict[str, Any]:
    """Extract stable task identity without relying on an output-directory name."""
    handle = getattr(getattr(env, "low_level_env", None), "handle", None)
    return {
        "suite": getattr(handle, "suite_name", None),
        "task_id": getattr(handle, "task_id", None),
        "official_task_language": getattr(handle, "task_language", None),
    }


def _teacher_metadata(args: LaunchArgs) -> dict[str, Any]:
    """Record generation settings, deliberately excluding any API secret."""
    return {
        "model": args.model,
        "server_url": args.server_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
    }


def _write_trial_metadata(
    env: CodeExecutionEnvBase,
    args: LaunchArgs,
    config: dict[str, Any],
    trial: int,
) -> dict[str, Any] | None:
    """Write metadata shared by all turns of a trial for SFT provenance."""
    if not config.get("output_dir"):
        return None

    trial_dir = _trial_video_dir(config, trial, {}, 0.0)
    os.makedirs(trial_dir, exist_ok=True)
    metadata = {
        "schema_version": "capx_sft_trial_v1",
        "trial_index": trial,
        "seed": trial,
        "task": _task_metadata(env),
        "teacher": _teacher_metadata(args),
        "config_path": args.config_path,
        "resolved_execution_config": config,
        "git_revision": _git_revision(),
    }
    metadata_name = "metadata.json" if config.get("sft_collection", False) else "trial_metadata.json"
    with open(os.path.join(trial_dir, metadata_name), "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    return metadata


def _write_sft_turn_record(
    config: dict[str, Any],
    trial: int,
    turn_index: int,
    execution_record: dict[str, Any],
    sft_context: dict[str, Any],
) -> None:
    """Write a compact index for one training sample, without duplicating artifacts."""
    trial_dir = _trial_video_dir(config, trial, {}, 0.0)
    turn_dir = _turn_dir(config, trial, turn_index)
    sample_type = (
        "initial_generation"
        if sft_context["input_kind"] == "initial"
        else "feedback_regeneration"
    )
    execution_success = execution_record["sandbox_rc"] == 0
    task_success = bool(execution_record["task_completed"])
    record = {
        "schema_version": "capx_sft_turn_v1",
        "sample_id": f"{sft_context['task'].get('suite', 'unknown')}/"
        f"{sft_context['task'].get('task_id', 'unknown')}/"
        f"seed_{trial:04d}/turn_{turn_index:02d}",
        # Flat identifiers make JSONL conversion and dataset filtering simple.
        "suite": sft_context["task"].get("suite"),
        "task_id": sft_context["task"].get("task_id"),
        "trial_index": trial,
        "seed": trial,
        "teacher_model": sft_context["teacher"].get("model"),
        "turn_index": turn_index,
        "sample_type": sample_type,
        # These labels apply to this program execution only, not the eventual
        # result of a later regenerated program in the same trajectory.
        "execution_success": execution_success,
        "task_success": task_success,
        "accepted_for_sft": task_success,
        "task": sft_context["task"],
        "teacher": sft_context["teacher"],
        "turn": {
            "index": turn_index,
            "generation": sft_context["generation"],
            "regenerated": sft_context["regenerated"],
            "input_kind": sft_context["input_kind"],
            "prompt_path": sft_context["prompt_path"],
            "image_paths": sft_context["image_paths"],
        },
        "target": {
            "code_path": _relative_to_trial(
                os.path.join(turn_dir, "executed_code.py"), trial_dir
            ),
            "raw_response_path": sft_context["raw_response_path"],
        },
        "execution": {
            "record_path": _relative_to_trial(
                os.path.join(turn_dir, "execution.json"), trial_dir
            ),
            "sandbox_rc": execution_record["sandbox_rc"],
            "reward": execution_record["reward"],
            "task_completed_after_turn": execution_record["task_completed"],
            "terminated": execution_record["terminated"],
            "truncated": execution_record["truncated"],
        },
        "trial_result": None,
    }
    with open(os.path.join(turn_dir, "sft_record.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)


def _finalize_sft_turn_records(
    config: dict[str, Any],
    trial: int,
    *,
    trajectory_final_success: bool,
    reward: float,
    sandbox_rc: int,
    num_model_generations: int,
) -> None:
    """Attach final trial-level labels to every already-written SFT record."""
    if not config.get("output_dir"):
        return
    trial_dir = _trial_video_dir(config, trial, {}, 0.0)
    for turn_dir_name in os.listdir(trial_dir) if os.path.isdir(trial_dir) else []:
        record_path = os.path.join(trial_dir, turn_dir_name, "sft_record.json")
        if not os.path.isfile(record_path):
            continue
        with open(record_path) as f:
            record = json.load(f)
        record["trial_result"] = {
            "trajectory_final_success": bool(trajectory_final_success),
            "final_reward": reward,
            "final_sandbox_rc": sandbox_rc,
            "num_model_generations": num_model_generations,
        }
        with open(record_path, "w") as f:
            json.dump(record, f, indent=2, default=str)


def _set_api_debug_output_dir(env: CodeExecutionEnvBase, output_dir: str | None) -> None:
    """Route optional API diagnostics (such as SAM3 masks) into one turn directory."""
    for api in getattr(env, "_apis", {}).values():
        set_debug_output_dir = getattr(api, "set_debug_output_dir", None)
        if callable(set_debug_output_dir):
            set_debug_output_dir(output_dir)


def _prompt_as_text(prompt: list[dict[str, Any]]) -> str:
    """Extract text from a multimodal prompt without dumping embedded image bytes."""
    lines: list[str] = []
    for message in prompt:
        content = message.get("content", [])
        if isinstance(content, str):
            lines.append(content)
            continue
        for part in content:
            if isinstance(part, str):
                lines.append(part)
            elif isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
                lines.append(str(part.get("text", "")))
    return "\n\n".join(line for line in lines if line)


def _rounded_vector(value: Any, length: int) -> list[float] | None:
    """Convert one fixed-size numeric observation to prompt-safe JSON."""
    try:
        vector = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size != length or not np.all(np.isfinite(vector)):
        return None
    return np.round(vector, 4).tolist()


def _format_environment_feedback(
    obs: dict[str, Any],
    info_step: dict[str, Any],
    turn_index: int,
    terminated: bool,
    truncated: bool,
    config: dict[str, Any],
) -> str:
    """Create compact, non-privileged feedback from observed execution facts."""
    if not config.get("structured_environment_feedback", False):
        return "Structured environment feedback is disabled."

    cartesian = _rounded_vector(obs.get("robot_cartesian_pos"), 8)
    joints = _rounded_vector(obs.get("robot_joint_pos"), 8)
    robot: dict[str, Any] = {}
    if cartesian is not None:
        robot["end_effector_position_xyz"] = cartesian[:3]
        robot["end_effector_quaternion_wxyz"] = cartesian[3:7]
        robot["gripper_opening"] = cartesian[7]
    if joints is not None:
        robot["joint_positions_with_gripper"] = joints

    return json.dumps(
        {
            "execution": {
                "sandbox_rc": info_step.get("sandbox_rc"),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            },
            "robot_final_state": robot,
            # Keep the full, raw trace in execution.json. The model only needs
            # a compact causal summary of API behaviour for regeneration.
            "api_trace": _compact_api_trace_for_model(info_step.get("api_trace", [])),
            "attempt_summary": _summarize_attempt(turn_index, info_step),
        },
        indent=2,
        default=str,
    )


def _compact_api_trace_for_model(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Return factual, low-token API feedback for the next model turn.

    Successful perception and grasp calls retain their useful parameters. Other
    successful calls are counted, while every failing call retains the inputs
    that are useful for correcting the program. This deliberately does *not*
    infer whether a SAM3 mask is the semantically correct object.
    """
    events: list[dict[str, Any]] = []
    successful_call_counts: dict[str, int] = {}

    for event_id, event in enumerate(trace, start=1):
        api = str(event.get("api", "unknown"))
        status = str(event.get("status", "unknown"))
        stage = str(event.get("stage", "unknown"))

        if status == "ok" and api not in {
            "ground_point",
            "segment_sam3_point_prompt",
            "plan_grasp",
        }:
            successful_call_counts[api] = successful_call_counts.get(api, 0) + 1
            continue

        compact: dict[str, Any] = {
            "id": event_id,
            "api": api,
            "stage": stage,
            "status": status,
        }

        if api == "ground_point":
            compact.update(
                {
                    "query": event.get("query"),
                    "point_pixel": event.get("pixel_xy"),
                    "grounding_confidence": event.get("grounding_confidence"),
                }
            )
        elif api == "segment_sam3_point_prompt":
            compact.update(
                {
                    "point_input": event.get("point_input"),
                    "point_coordinate_mode": event.get("point_coordinate_mode"),
                    "point_pixel": event.get("point_xy"),
                }
            )
            if status == "ok":
                candidates = event.get("candidates") or []
                top = max(candidates, key=lambda candidate: candidate.get("score", float("-inf")), default={})
                compact.update(
                    {
                        "mask_candidates": event.get("candidate_count", 0),
                        "top_score": top.get("score"),
                        "top_mask_area": top.get("area_pixels"),
                        "target_verification": "unavailable",
                    }
                )
        elif api == "plan_grasp":
            compact.update(
                {
                    "candidate_count": event.get("candidate_count"),
                    "top_score": event.get("top_score"),
                    "mask_pixels": event.get("mask_pixels"),
                    "z_range": event.get("z_range"),
                }
            )
        elif api == "solve_ik":
            compact.update(
                {
                    "target_position": event.get("target_position"),
                    "target_quaternion_wxyz": event.get("target_quaternion_wxyz"),
                    "orientation": event.get("orientation"),
                }
            )
        elif api == "move_to_joints" and status == "error":
            compact["target_joints"] = event.get("target_joints")

        if status == "error":
            compact.update(
                {
                    "error_type": event.get("error_type", "unknown"),
                    "error": event.get("error", ""),
                }
            )
        events.append({key: value for key, value in compact.items() if value is not None})

    return {
        "events": events,
        "successful_call_counts": successful_call_counts,
    }


def _compact_console_text(text: Any, max_chars: int = 1600) -> str:
    """Keep raw console logs on disk but avoid flooding the next prompt."""
    content = str(text or "")
    if len(content) <= max_chars:
        return content
    return f"[truncated; showing final {max_chars} characters]\n{content[-max_chars:]}"


def _summarize_attempt(turn_index: int, info_step: dict[str, Any]) -> dict[str, Any]:
    """Summarise one attempt without inferring object state or task semantics."""
    trace = info_step.get("api_trace", [])
    errors = [event for event in trace if event.get("status") == "error"]
    successful_call_counts: dict[str, int] = {}
    for event in trace:
        if event.get("status") == "ok":
            api = str(event.get("api", "unknown"))
            successful_call_counts[api] = successful_call_counts.get(api, 0) + 1

    summary: dict[str, Any] = {
        "attempt": turn_index + 1,
        "sandbox_rc": info_step.get("sandbox_rc"),
        "successful_call_counts": successful_call_counts,
    }
    if errors:
        error = errors[-1]
        summary.update(
            {
                "failure_stage": error.get("stage", "unknown"),
                "failure_type": error.get("error_type", "unknown"),
                "error": error.get("error", ""),
            }
        )
    elif info_step.get("sandbox_rc") != 0:
        stderr_lines = (info_step.get("stderr") or "").splitlines()
        summary.update(
            {
                "failure_stage": "python_runtime",
                "failure_type": "execution_error",
                "error": stderr_lines[-1] if stderr_lines else "unknown error",
            }
        )
    else:
        summary["failure_stage"] = None
        summary["execution_status"] = "completed_without_api_error"
    return summary


def _format_attempt_history(attempt_history: list[dict[str, Any]]) -> str:
    """Format only earlier attempts; the immediately prior attempt is full above."""
    if not attempt_history:
        return "No earlier attempts exist."
    return json.dumps(attempt_history, indent=2, default=str)


def _save_turn_feedback(
    config: dict[str, Any],
    trial: int,
    turn_index: int,
    decision_prompt: list[dict[str, Any]],
    decision: str,
    reasoning: str | None,
    feedback_images: list[Image.Image],
) -> None:
    """Save the feedback shown to the model after one execution turn."""
    if not config.get("output_dir"):
        return
    turn_dir = _turn_dir(config, trial, turn_index)
    os.makedirs(turn_dir, exist_ok=True)
    with open(os.path.join(turn_dir, "feedback_prompt.txt"), "w") as f:
        f.write(_prompt_as_text(decision_prompt))
    with open(os.path.join(turn_dir, "feedback_decision.json"), "w") as f:
        json.dump({"decision": decision, "reasoning": reasoning or ""}, f, indent=2)
    for image_idx, image in enumerate(feedback_images):
        name = "feedback_current_agentview.png" if image_idx == 0 else "feedback_current_wrist.png"
        image.save(os.path.join(turn_dir, name))


def _save_initial_turn_images(
    config: dict[str, Any], trial: int, visual_feedback_imgs: list[Image.Image]
) -> None:
    """Save the initial model inputs in turn_00 beside its generated program."""
    if not config.get("output_dir"):
        return
    turn_dir = _turn_dir(config, trial, 0)
    os.makedirs(turn_dir, exist_ok=True)
    for image_idx, image in enumerate(visual_feedback_imgs):
        name = "input_initial_agentview.png" if image_idx == 0 else "input_initial_wrist.png"
        image.save(os.path.join(turn_dir, name))


def _save_reset_turn_images(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    turn_index: int,
) -> None:
    """Save the initial scene restored before a regenerated program runs."""
    if not config.get("output_dir"):
        return
    turn_dir = _turn_dir(config, trial, turn_index)
    os.makedirs(turn_dir, exist_ok=True)
    if hasattr(env, "render"):
        image = env.render()
        if image is not None:
            Image.fromarray(image).save(os.path.join(turn_dir, "input_reset_agentview.png"))
    if config.get("use_wrist_camera") and hasattr(env, "render_wrist"):
        wrist_image = env.render_wrist()
        if wrist_image is not None:
            Image.fromarray(wrist_image).save(
                os.path.join(turn_dir, "input_reset_wrist.png")
            )


def _reset_before_regeneration(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    turn_index: int,
) -> dict[str, Any]:
    """Restore the identical trial initial state for a replacement program.

    Feedback has already been captured from the failed attempt when this
    helper is called. Video capture is paused during reset so LIBERO's
    settling steps are not attributed to either program execution.
    """
    should_record = config["record_video"] or config.get("use_video_differencing", False)
    use_wrist = config.get("use_wrist_camera", False)
    if should_record and hasattr(env, "enable_video_capture"):
        env.enable_video_capture(False, clear=False, wrist_camera=use_wrist)

    obs, _ = env.reset(options={"trial": trial}, seed=trial)
    obs["full_prompt"] = copy.deepcopy(obs["full_prompt"])
    _patch_libero_goal(env, obs)

    if should_record and hasattr(env, "enable_video_capture"):
        # Retain prior turns in the trial-wide buffer; the next frame range
        # begins after this reset-state frame.
        env.enable_video_capture(True, clear=False, wrist_camera=use_wrist)

    _save_reset_turn_images(env, config, trial, turn_index)
    return obs


def _save_trial_video(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
    num_code_blocks: int,
    *,
    suffix_extra: str = "",
) -> None:
    """Save recorded video frames from the environment, if available."""
    if (
        not config["record_video"]
        or not config.get("save_aggregate_code_and_video", True)
        or not hasattr(env, "get_video_frames")
    ):
        return
    frames = env.get_video_frames(clear=True)
    if not frames or not config["output_dir"]:
        return

    base_dir = _trial_video_dir(config, trial, info_step, reward)
    suffix = f"{reward:.3f}"
    if suffix_extra:
        suffix += f"_{suffix_extra}"

    if isinstance(frames, list):
        _write_video(frames, base_dir, suffix=suffix)
    elif isinstance(frames, dict):
        for key, frame in frames.items():
            _write_video(frame, base_dir, suffix=f"{suffix}_{key}")


def _save_turn_snapshot(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
    turn_index: int,
    frame_start: int,
    frame_end: int,
) -> None:
    """Persist a completed turn without clearing the trial-wide frame buffer.

    The final combined video is still produced at trial completion.  This
    snapshot exists so an ongoing multi-turn run exposes its latest execution
    before the next remote-model response finishes.
    """
    if not config["record_video"] or not config["output_dir"]:
        return

    base_dir = _turn_dir(config, trial, turn_index)
    suffix = "execution"

    if hasattr(env, "get_video_frames_range"):
        frames = env.get_video_frames_range(frame_start, frame_end)
        if frames:
            _write_video(frames, base_dir, suffix=suffix)

    if config.get("use_wrist_camera") and hasattr(env, "get_wrist_video_frames_range"):
        wrist_frames = env.get_wrist_video_frames_range(frame_start, frame_end)
        if wrist_frames:
            _write_video(wrist_frames, base_dir, suffix=f"{suffix}_wrist")

    # A still image makes the state available immediately even for a very short
    # code block that did not accumulate enough frames for a useful video.
    try:
        state_img = env.render()
        if state_img is not None:
            os.makedirs(base_dir, exist_ok=True)
            Image.fromarray(np.asarray(state_img)).save(
                os.path.join(base_dir, "state.png")
            )
        if config.get("use_wrist_camera") and hasattr(env, "render_wrist"):
            wrist_img = env.render_wrist()
            if wrist_img is not None:
                Image.fromarray(np.asarray(wrist_img)).save(
                    os.path.join(base_dir, "state_wrist.png")
                )
    except Exception as exc:  # Diagnostics must not interrupt a trial.
        print(f"Warning: could not save turn {turn_index} state snapshot: {exc}")


def _save_turn_execution_record(
    config: dict[str, Any],
    trial: int,
    turn_index: int,
    code: str,
    info_step: dict[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist one executed code block and its result under a stable trial directory."""
    if not config.get("output_dir"):
        return

    turn_dir = _turn_dir(config, trial, turn_index)
    os.makedirs(turn_dir, exist_ok=True)
    record = {
        "turn_index": turn_index,
        "code": code,
        "sandbox_rc": info_step.get("sandbox_rc"),
        "reward": reward,
        "task_completed": bool(info_step.get("task_completed", False)),
        "terminated": terminated,
        "truncated": truncated,
        "stdout": info_step.get("stdout", ""),
        "stderr": info_step.get("stderr", ""),
        "api_trace": info_step.get("api_trace", []),
        "attempt_summary": _summarize_attempt(turn_index, info_step),
        "model_generation": (metadata or {}).get("generation"),
        "regenerated": bool((metadata or {}).get("regenerated", False)),
    }
    with open(os.path.join(turn_dir, "execution.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)
    with open(os.path.join(turn_dir, "executed_code.py"), "w") as f:
        f.write(code)
    sft_context = (metadata or {}).get("sft_context")
    if sft_context is not None:
        _write_sft_turn_record(config, trial, turn_index, record, sft_context)


def _save_turn_and_combined_videos(
    env: CodeExecutionEnvBase,
    config: dict[str, Any],
    trial: int,
    info_step: dict[str, Any],
    reward: float,
    turn_frame_ranges: list[tuple[int, int]],
) -> None:
    """Save per-turn videos and, optionally, a combined video of all turns.

    Gets all frames from the environment (clearing the buffer), then writes:
      - ``turn_XX/video_execution.mp4`` for each turn
      - optionally ``video_combined.mp4`` at the trial root
      - If wrist camera is enabled: ``turn_XX/video_execution_wrist.mp4``.
    """
    if not config["record_video"] or not config["output_dir"]:
        return
    if not hasattr(env, "get_video_frames"):
        return

    all_frames = env.get_video_frames(clear=True)
    if not all_frames:
        return

    base_dir = _trial_video_dir(config, trial, info_step, reward)

    # all_frames may be a list (Robosuite) or a dict of lists (R1Pro multi-camera).
    # Normalise to a list for slicing; dict case is handled by _write_multi_video.
    if isinstance(all_frames, dict):
        # Multi-camera: write each camera stream as a combined video
        for key, frames in all_frames.items():
            if frames:
                _write_video(frames, base_dir, suffix=f"combined_{key}")
        return

    # Per-turn videos live beside that turn's code, diagnostics, and result.
    for i, (start, end) in enumerate(turn_frame_ranges):
        turn_frames = all_frames[start:end]
        if turn_frames:
            _write_video(turn_frames, _turn_dir(config, trial, i), suffix="execution")

    save_aggregate = config.get("save_aggregate_code_and_video", True)
    if save_aggregate:
        _write_video(all_frames, base_dir, suffix="combined")

    # Wrist camera videos
    if config.get("use_wrist_camera") and hasattr(env, "get_wrist_video_frames"):
        wrist_frames = env.get_wrist_video_frames(clear=True)
        if wrist_frames:
            for i, (start, end) in enumerate(turn_frame_ranges):
                wrist_turn = wrist_frames[start:end]
                if wrist_turn:
                    _write_video(wrist_turn, _turn_dir(config, trial, i), suffix="execution_wrist")
            if save_aggregate:
                _write_video(wrist_frames, base_dir, suffix="combined_wrist")


# ---------------------------------------------------------------------------
# Visual feedback and image differencing
# ---------------------------------------------------------------------------

def _capture_initial_visual_feedback(
    env: CodeExecutionEnvBase,
    obs: dict[str, Any],
    config: dict[str, Any],
    args: LaunchArgs,
    visual_differencing_args: ModelQueryArgs,
) -> tuple[list, list[str], str]:
    """Capture the initial environment image and optionally describe it.

    Returns:
        (visual_feedback_imgs, visual_feedback_base64_history, task_description)
    """
    visual_feedback_imgs: list = []
    visual_feedback_base64_history: list[str] = []
    task_description = ""

    use_wrist = config.get("use_wrist_camera", False)

    needs_visual = (
        (config["use_visual_feedback"] and args.model in VLM_MODELS)
        or (config["use_img_differencing"] and visual_differencing_args.model in VLM_MODELS)
        or config.get("use_video_differencing", False)
    )
    if not (needs_visual and hasattr(env, "render")):
        return visual_feedback_imgs, visual_feedback_base64_history, task_description

    initial_base64, initial_img = _get_visual_feedback(env)
    visual_feedback_imgs.append(initial_img)
    visual_feedback_base64_history.append(initial_base64)
    task_description = copy.deepcopy(obs["full_prompt"][-1]["content"][0]["text"])

    # Also capture wrist camera image for multiview initial description
    initial_wrist_base64 = None
    if use_wrist and hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            pil_wrist = Image.fromarray(wrist_img)
            buf = io.BytesIO()
            pil_wrist.save(buf, format="png")
            initial_wrist_base64 = (
                f"data:image/png;base64,"
                f"{base64.b64encode(buf.getvalue()).decode('utf-8')}"
            )
            visual_feedback_imgs.append(pil_wrist)

    # Append image to the prompt for VLM visual feedback
    if config["use_visual_feedback"]:
        obs["full_prompt"][-1]["content"][0]["text"] += (
            "\n\nIncluded below is an image of the initial state of the environment."
        )
        obs["full_prompt"][-1]["content"].append(
            {"type": "image_url", "image_url": {"url": initial_base64}}
        )
        if initial_wrist_base64 is not None:
            obs["full_prompt"][-1]["content"].append(
                {
                    "type": "text",
                    "text": "Included below is an image from the robot's wrist camera.",
                }
            )
            obs["full_prompt"][-1]["content"].append(
                {"type": "image_url", "image_url": {"url": initial_wrist_base64}}
            )

    # Image differencing: ask a VLM to describe the initial scene
    if config["use_img_differencing"] or config.get("use_video_differencing", False):
        description = _describe_initial_scene(
            visual_differencing_args, task_description, initial_base64,
            wrist_image_base64=initial_wrist_base64,
        )
        feedback = f"The initial state of the environment is described as follows:\n{description}"
        obs["full_prompt"][-1]["content"][0]["text"] += f"\n\n{feedback}"
        if args.debug:
            print(description)

    return visual_feedback_imgs, visual_feedback_base64_history, task_description


def _describe_initial_scene(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    image_base64: str,
    wrist_image_base64: str | None = None,
) -> str:
    """Query a VLM to describe the initial environment state."""
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "Describe the initial state of the environment with the goal of the "
                "task in mind. You should try to provide objective information and no "
                "assumptions. Do *NOT* write any code."
            ),
        },
        {"type": "text", "text": "Main camera view:"},
        {"type": "image_url", "image_url": {"url": image_base64}},
    ]
    if wrist_image_base64 is not None:
        user_content.extend([
            {"type": "text", "text": "Wrist camera view:"},
            {"type": "image_url", "image_url": {"url": wrist_image_base64}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that describes the initial state of the "
                "environment with the goal of the task in mind. You should try to provide "
                "objective information and no assumptions. Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


def _get_visual_differencing_feedback(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    visual_feedback_base64_history: list[str],
    wrist_base64_history: list[str] | None = None,
) -> str | None:
    """Query a VLM to describe what changed between the two most recent frames.

    Args:
        wrist_base64_history: Optional history of wrist camera images.  When provided
            and has >=2 entries, the before/after wrist images are included in the prompt.
    """
    if len(visual_feedback_base64_history) < 2:
        return None

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "Describe the difference between the current state of the "
                "environment and the previous state of the environment with the "
                "goal of the task in mind and whether the task has been completed. "
                "You should try to provide objective information and no assumptions. "
                "Do *NOT* write any code.."
            ),
        },
        {"type": "text", "text": "Previous state (main camera):"},
        {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-2]}},
        {"type": "text", "text": "Current state (main camera):"},
        {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-1]}},
    ]

    if wrist_base64_history and len(wrist_base64_history) >= 2:
        user_content.extend([
            {"type": "text", "text": "Previous state (wrist camera):"},
            {"type": "image_url", "image_url": {"url": wrist_base64_history[-2]}},
            {"type": "text", "text": "Current state (wrist camera):"},
            {"type": "image_url", "image_url": {"url": wrist_base64_history[-1]}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that describes the difference between the "
                "current state of the environment and the previous state of the environment "
                "with the goal of the task in mind and whether the task has been completed. "
                "You should try to provide objective information and no assumptions. "
                "Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


# ---------------------------------------------------------------------------
# Video differencing
# ---------------------------------------------------------------------------

def _get_video_differencing_feedback(
    visual_differencing_args: ModelQueryArgs,
    task_description: str,
    turn_frames: list[np.ndarray],
    wrist_turn_frames: list[np.ndarray] | None = None,
) -> str | None:
    """Query a VLM with a video of the turn execution to describe what happened.

    Args:
        visual_differencing_args: Model query args for the VDM model.
        task_description: The task goal.
        turn_frames: RGB frames from the main camera for this turn.
        wrist_turn_frames: RGB frames from the wrist camera for this turn (optional).

    Returns:
        Text description of the execution, or None if no frames.
    """
    if not turn_frames:
        return None

    video_base64 = _encode_video_base64(turn_frames)

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": task_description},
        {
            "type": "text",
            "text": (
                "The following video shows the robot executing code in the "
                "environment from the main camera view. Describe what happened "
                "during execution, including what actions the robot took, how "
                "the objects in the scene changed, and whether the task appears "
                "to have been completed. Provide objective information and no "
                "assumptions. Do *NOT* write any code."
            ),
        },
        {"type": "text", "text": "Main camera video:"},
        {"type": "image_url", "image_url": {"url": video_base64}},
    ]

    if wrist_turn_frames:
        wrist_video_base64 = _encode_video_base64(wrist_turn_frames)
        user_content.extend([
            {
                "type": "text",
                "text": (
                    "The following video shows the same execution from the "
                    "robot's wrist-mounted camera (eye-in-hand view), providing "
                    "a close-up perspective of the gripper and objects being "
                    "manipulated."
                ),
            },
            {"type": "text", "text": "Wrist camera video:"},
            {"type": "image_url", "image_url": {"url": wrist_video_base64}},
        ])

    prompt = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that analyzes robot execution "
                "videos. You describe what happened during the robot's code "
                "execution, what actions were taken, how the environment "
                "changed, and whether the task appears to have been completed. "
                "Provide objective information and no assumptions. "
                "Do *NOT* write any code."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    return _query_model(visual_differencing_args, prompt)["content"]


# ---------------------------------------------------------------------------
# Initial code generation
# ---------------------------------------------------------------------------

def _query_initial_code(
    args: LaunchArgs,
    config: dict[str, Any],
    obs: dict[str, Any],
    trial: int,
) -> tuple[str, str | None, dict | None]:
    """Query the model for the initial code generation.

    Returns:
        (raw_code, reasoning, ensemble_data)
    """
    # Keep every model input next to the turn that consumes it.
    if config.get("output_dir"):
        turn_dir = _turn_dir(config, trial, 0)
        os.makedirs(turn_dir, exist_ok=True)
        with open(os.path.join(turn_dir, "model_prompt_initial.txt"), "w") as f:
            f.write(_prompt_as_text(obs["full_prompt"]))

    ensemble_data = None
    if config["use_parallel_ensemble"]:
        if config.get("use_multimodel", False):
            print("RUNNING MULTIMODEL ENSEMBLE QUERY")
            out = _query_model_ensemble(args, obs["full_prompt"], is_multiturn=False)
        else:
            print("RUNNING SINGLE MODEL ENSEMBLE QUERY")
            out = _query_single_model_ensemble(args, obs["full_prompt"], args.model, is_multiturn=False)
        ensemble_data = {
            "ensemble_candidates_txt": out["ensemble_candidates_txt"],
            "ensemble_synthesis_txt": out["ensemble_synthesis_txt"],
        }
    else:
        out = _query_model(args, obs["full_prompt"])

    return out["content"], out["reasoning"], ensemble_data


# ---------------------------------------------------------------------------
# Multi-turn decision handling
# ---------------------------------------------------------------------------

def _handle_multi_turn_step(
    env: CodeExecutionEnvBase,
    obs: dict[str, Any],
    args: LaunchArgs,
    config: dict[str, Any],
    visual_differencing_args: ModelQueryArgs,
    multi_turn_prompt: str,
    code_blocks: list[str],
    code_block_idx: int,
    info_step: dict[str, Any],
    task_description: str,
    visual_feedback_imgs: list,
    visual_feedback_base64_history: list[str],
    stderr_history: list[str],
    attempt_history: list[dict[str, Any]],
    initial_visual_feedback: list[str],
    reward: float,
    terminated: bool,
    truncated: bool,
    turn_frames: list[np.ndarray] | None = None,
    wrist_turn_frames: list[np.ndarray] | None = None,
    wrist_base64_history: list[str] | None = None,
) -> tuple[str, str | None, str | None, dict | None, list | None]:
    """Execute one multi-turn decision step.

    Captures visual feedback, builds the decision prompt, queries the model,
    and returns the parsed decision.

    Args:
        turn_frames: Frames from the main camera for this turn (for video differencing).
        wrist_turn_frames: Frames from the wrist camera for this turn (for video differencing).
        wrist_base64_history: History of wrist camera base64 images for image-based
            differencing with multiview.

    Returns:
        (decision, new_code, reasoning, multiturn_ensemble_entry)
        where decision is "regenerate", "finish", or "continue".
    """
    use_wrist = config.get("use_wrist_camera", False)

    # When every regenerated program starts from a reset scene, show only the
    # program whose result is being revised, not a misleading sequential join.
    if config.get("reset_before_regeneration", False):
        executed_code = code_blocks[code_block_idx - 1]
    else:
        executed_code = "\n".join(code_blocks[:code_block_idx])
    complete_multi_turn_prompt = multi_turn_prompt.format(
        executed_code=executed_code,
        console_stdout=_compact_console_text(info_step["stdout"]),
        console_stderr=_compact_console_text(info_step["stderr"]),
        environment_feedback=_format_environment_feedback(
            obs, info_step, code_block_idx - 1, terminated, truncated, config
        ),
        attempt_history=_format_attempt_history(attempt_history),
    )

    if info_step["stderr"] != "":
        stderr_history.append(info_step["stderr"])

    # Capture visual feedback if applicable
    visual_feedback_base64: list[str] | None = None
    needs_visual = (
        (config["use_visual_feedback"] and args.model in VLM_MODELS)
        or (config["use_img_differencing"] and visual_differencing_args.model in VLM_MODELS)
    )
    if needs_visual and hasattr(env, "render"):
        vf_base64, vf_img = _get_visual_feedback(env, use_wrist_camera=use_wrist)
        if isinstance(vf_base64, list) and isinstance(vf_img, list):
            visual_feedback_base64 = vf_base64
            visual_feedback_imgs.extend(vf_img)
            visual_feedback_base64_history.append(vf_base64[0])
            if len(vf_base64) > 1 and wrist_base64_history is not None:
                wrist_base64_history.append(vf_base64[1])
        elif isinstance(vf_base64, str) and isinstance(vf_img, Image.Image):
            visual_feedback_base64 = [vf_base64]
            visual_feedback_imgs.append(vf_img)
            visual_feedback_base64_history.append(vf_base64)

    # Determine differencing feedback
    differencing_feedback = None
    is_video_feedback = False

    if config.get("use_video_differencing") and turn_frames:
        # Video-based differencing: pass video of this turn to VDM
        differencing_feedback = _get_video_differencing_feedback(
            visual_differencing_args, task_description, turn_frames, wrist_turn_frames,
        )
        is_video_feedback = True
    elif config["use_img_differencing"] and len(visual_feedback_base64_history) >= 2:
        # Image-based differencing: pass before/after images to VDM
        differencing_feedback = _get_visual_differencing_feedback(
            visual_differencing_args, task_description, visual_feedback_base64_history,
            wrist_base64_history=wrist_base64_history,
        )

    # Only pass visual feedback to prompt if visual_feedback is enabled
    if not config["use_visual_feedback"]:
        visual_feedback_base64 = None

    # Build decision prompt
    if args.use_legacy_multi_turn_decision_prompt:
        print("Using legacy multi-turn decision prompt")
        decision_prompt = _build_multi_turn_decision_prompt_legacy(
            obs, complete_multi_turn_prompt, visual_feedback_base64, differencing_feedback,
            initial_visual_feedback=initial_visual_feedback,
            is_video_feedback=is_video_feedback,
        )
    else:
        decision_prompt = _build_multi_turn_decision_prompt(
            obs, complete_multi_turn_prompt, visual_feedback_base64, differencing_feedback,
            initial_visual_feedback=initial_visual_feedback,
            is_video_feedback=is_video_feedback,
        )

    # Query model
    multiturn_ensemble_entry = None
    if config["use_parallel_ensemble"]:
        if config.get("use_multimodel", False):
            print("RUNNING MULTITURN MULTIMODEL ENSEMBLE QUERY")
            content = _query_model_ensemble(args, decision_prompt, is_multiturn=True)
        else:
            print("RUNNING MULTITURN SINGLE MODEL ENSEMBLE QUERY")
            content = _query_single_model_ensemble(args, decision_prompt, args.model, is_multiturn=True)
        multiturn_ensemble_entry = {
            "ensemble_candidates_txt": content.get("ensemble_candidates_txt", ""),
            "ensemble_synthesis_txt": content.get("ensemble_synthesis_txt", ""),
        }
    else:
        content = _query_model(args, decision_prompt)

    reasoning = content["reasoning"]
    decision, new_code = _parse_multi_turn_decision(content["content"])

    return decision, new_code, reasoning, multiturn_ensemble_entry, decision_prompt


# ---------------------------------------------------------------------------
# Core single-trial execution
# ---------------------------------------------------------------------------

def _run_single_trial(
    env: CodeExecutionEnvBase,
    trial: int,
    args: LaunchArgs,
    config: dict[str, Any],
    multi_turn_prompt: str | None,
    partial_artifacts: dict[str, Any] | None = None,
) -> TrialSummary:
    """Execute a single trial end-to-end.

    Steps:
        1. Reset the environment.
        2. Capture initial visual feedback (if configured).
        3. Query the model for initial code generation.
        4. Execute code blocks one-by-one, with optional multi-turn regeneration.
        5. Save artifacts (code, logs, per-turn videos, combined video) and return a TrialSummary.
    """
    trial_start_time = time.time()

    use_video_diff = config.get("use_video_differencing", False)
    use_wrist = config.get("use_wrist_camera", False)

    # --- 1. Reset environment ---
    obs, _ = env.reset(options={"trial": trial}, seed=trial)
    # Reset the SIGALRM timer AFTER env.reset() so the timeout only covers
    # actual task execution, not scene loading / cuRobo JIT compilation.
    import signal
    remaining = signal.alarm(0)  # cancel current alarm
    if remaining > 0:
        signal.alarm(1000)  # restart fresh 1000s from now
    obs["full_prompt"] = copy.deepcopy(obs["full_prompt"])
    _patch_libero_goal(env, obs)
    trial_sft_metadata = _write_trial_metadata(env, args, config, trial)
    sft_shared = {
        "task": (trial_sft_metadata or {"task": _task_metadata(env)})["task"],
        "teacher": (trial_sft_metadata or {"teacher": _teacher_metadata(args)})["teacher"],
    }

    if config["record_video"] and hasattr(env, "enable_video_capture"):
        env.enable_video_capture(True, clear=True, wrist_camera=use_wrist)
    elif use_video_diff and hasattr(env, "enable_video_capture"):
        # Video differencing needs frame recording even without record_video
        env.enable_video_capture(True, clear=True, wrist_camera=use_wrist)

    # --- Shared trial state ---
    code_blocks: list[str] = []
    code_block_metadata: list[dict[str, Any]] = []
    all_responses: list[dict[str, Any]] = []
    stderr_history: list[str] = []
    attempt_history: list[dict[str, Any]] = []
    executed_programs: list[dict[str, Any]] = []
    num_regenerations = 0
    num_finishes = 0
    # Includes the initial response. A value of 3 means: initial code plus at
    # most two feedback-driven model responses.
    configured_max_model_generations = config.get(
        "max_model_generations", MULTITURN_LIMIT + 1
    )
    if configured_max_model_generations is None:
        configured_max_model_generations = MULTITURN_LIMIT + 1
    max_model_generations = int(configured_max_model_generations)
    if max_model_generations < 1:
        raise ValueError("max_model_generations must be at least 1")
    num_model_generations = 0
    info_step: dict[str, Any] = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False
    sandbox_rc_override = None
    ensemble_data = None
    multiturn_ensemble_data: list[dict[str, Any]] = []

    # Per-turn frame tracking (for video differencing and per-turn video saving)
    turn_frame_ranges: list[tuple[int, int]] = []

    # Wrist camera base64 history for image-based multiview differencing
    wrist_base64_history: list[str] | None = [] if use_wrist else None

    visual_differencing_args = ModelQueryArgs(
        model=args.visual_differencing_model,
        server_url=args.visual_differencing_model_server_url,
        api_key=args.visual_differencing_model_api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        debug=args.debug,
    )

    if config["use_img_differencing"] or use_video_diff:
        assert visual_differencing_args.model in VLM_MODELS, (
            "Image/video differencing model must be in the list of VLM models"
        )

    # --- 2. Capture initial visual feedback ---
    visual_feedback_imgs, visual_feedback_base64_history, task_description = (
        _capture_initial_visual_feedback(env, obs, config, args, visual_differencing_args)
    )
    _save_initial_turn_images(config, trial, visual_feedback_imgs)

    # Seed wrist base64 history with initial wrist image
    if use_wrist and wrist_base64_history is not None and hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            pil_wrist = Image.fromarray(wrist_img)
            buf = io.BytesIO()
            pil_wrist.save(buf, format="png")
            wrist_base64_history.append(
                f"data:image/png;base64,"
                f"{base64.b64encode(buf.getvalue()).decode('utf-8')}"
            )

    initial_visual_feedback = list(visual_feedback_base64_history[:1])
    if wrist_base64_history:
        initial_visual_feedback.extend(wrist_base64_history[:1])

    # --- 3. Initial code generation ---
    trial_dir = _trial_video_dir(config, trial, {}, 0.0)
    initial_turn_dir = _turn_dir(config, trial, 0)
    if config.get("output_dir"):
        os.makedirs(trial_dir, exist_ok=True)
        os.makedirs(initial_turn_dir, exist_ok=True)
    if config["use_oracle_code"]:
        raw_code = env.oracle_code
        if config.get("output_dir"):
            with open(os.path.join(initial_turn_dir, "oracle_code.py"), "w") as f:
                f.write(raw_code)
        reasoning = None
        ensemble_data = None
    else:
        raw_code, reasoning, ensemble_data = _query_initial_code(args, config, obs, trial)
    num_model_generations = 1

    # Initialize partial artifacts for timeout recovery
    if partial_artifacts is not None:
        partial_artifacts.update({
            "raw_code": raw_code,
            "code_blocks": code_blocks,
            "code_block_metadata": code_block_metadata,
            "all_responses": all_responses,
            "visual_feedback_imgs": visual_feedback_imgs,
            "info_step": info_step,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "num_regenerations": num_regenerations,
            "num_finishes": num_finishes,
            "num_code_blocks": 0,
            "executed_programs": executed_programs,
            "num_model_generations": num_model_generations,
            "ensemble_data": ensemble_data,
            "multiturn_ensemble_data": multiturn_ensemble_data,
        })

    # Parse initial code into blocks
    initial_blocks = _extract_code(raw_code)
    code_blocks.extend(initial_blocks)
    initial_image_paths = (
        [
            path
            for path in (
                "turn_00/input_initial_agentview.png",
                "turn_00/input_initial_wrist.png",
            )
            if os.path.isfile(os.path.join(trial_dir, path))
        ]
        if trial_dir
        else []
    )
    initial_sft_context = {
        **sft_shared,
        "generation": 0,
        "regenerated": False,
        "input_kind": "initial",
        "prompt_path": "turn_00/model_prompt_initial.txt",
        "image_paths": initial_image_paths,
        "raw_response_path": (
            "turn_00/oracle_code.py"
            if config["use_oracle_code"]
            else "turn_00/model_response_round_00_initial.txt"
        ),
    }
    code_block_metadata.extend(
        [
            {
                "generation": 0,
                "regenerated": False,
                "sft_context": initial_sft_context,
            }
        ]
        * len(initial_blocks)
    )
    all_responses.append({
        "block_idx": [0],
        "code_blocks": initial_blocks,
        "decision": "initial",
        "initial_prompt": copy.deepcopy(obs["full_prompt"]),
        "reasoning": reasoning if reasoning is not None else "",
    })
    _save_model_code_round(
        config, trial, 0, "initial", initial_blocks, turn_index=0, raw_response=raw_code
    )

    if config.get("output_dir"):
        with open(os.path.join(initial_turn_dir, "responses_initial.json"), "w") as f:
            json.dump(all_responses, f)

        if args.debug:
            with open(os.path.join(initial_turn_dir, "model_code_initial_debug.py"), "w") as f:
                f.write("\n".join(initial_blocks))

    # --- 4. Execute code blocks (with optional multi-turn) ---
    info_step = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False
    code_block_idx = 0

    # Track whether we're recording frames (for video diff or record_video)
    recording_frames = (
        (config["record_video"] or use_video_diff)
        and hasattr(env, "get_video_frame_count")
    )

    while code_block_idx < len(code_blocks) and code_block_idx <= MULTITURN_LIMIT:
        turn_index = code_block_idx
        code = code_blocks[code_block_idx]
        code_block_idx += 1

        # SAM3 and other optional API diagnostics from this program belong to
        # the same turn directory as its code, logs, and video.
        if config.get("output_dir"):
            _set_api_debug_output_dir(env, _turn_dir(config, trial, turn_index))

        # Record frame index before step
        frame_start = env.get_video_frame_count() if recording_frames else 0

        obs_next, reward, terminated, truncated, info_step = env.step(code)

        # Keep only compact execution facts in memory.  This lets evaluation
        # report first-attempt, final-attempt, and any-attempt outcomes without
        # requiring per-turn artifacts to be written to disk.
        executed_programs.append(
            {
                "turn_index": turn_index,
                "sandbox_rc": int(info_step.get("sandbox_rc", 1)),
                "task_completed": bool(info_step.get("task_completed", False)),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )

        # Record frame index after step
        frame_end = env.get_video_frame_count() if recording_frames else 0
        turn_frame_ranges.append((frame_start, frame_end))

        if partial_artifacts is not None:
            partial_artifacts.update({
                "info_step": info_step,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "executed_programs": executed_programs,
                "num_model_generations": num_model_generations,
            })

        _save_turn_execution_record(
            config,
            trial,
            turn_index,
            code,
            info_step,
            reward,
            terminated,
            truncated,
            metadata=code_block_metadata[turn_index],
        )

        if recording_frames:
            _save_turn_snapshot(
                env,
                config,
                trial,
                info_step,
                reward,
                turn_index,
                frame_start,
                frame_end,
            )

        # ``env.step()`` returns a fresh observation whose prompt still contains
        # the LIBERO goal placeholder. Re-apply the task language before this
        # observation is used to build a multi-turn feedback request.
        obs = obs_next
        _patch_libero_goal(env, obs)

        # A completed LIBERO task is the terminal success condition for this
        # episode.  Do not solicit a feedback response that could regenerate a
        # program after the goal has already been reached.
        if info_step.get("task_completed", False):
            break

        # Multi-turn decision
        if multi_turn_prompt:
            # A program can exhaust the simulator episode budget before it
            # finishes.  This is feedback about this attempt, not a reason to
            # abandon the trajectory: when REGENERATE is selected below,
            # reset_before_regeneration restores the same initial state.
            if num_model_generations >= max_model_generations:
                print(
                    "Reached max_model_generations="
                    f"{max_model_generations}; ending this episode."
                )
                break

            # Get turn frames for video differencing
            turn_frames = None
            wrist_turn_frames = None
            if use_video_diff and recording_frames:
                turn_frames = env.get_video_frames_range(frame_start, frame_end)
                if use_wrist and hasattr(env, "get_wrist_video_frames_range"):
                    wrist_turn_frames = env.get_wrist_video_frames_range(
                        frame_start, frame_end,
                    )

            feedback_image_count = len(visual_feedback_imgs)
            decision, new_code, mt_reasoning, mt_ensemble, decision_prompt = _handle_multi_turn_step(
                env, obs, args, config, visual_differencing_args,
                multi_turn_prompt, code_blocks, code_block_idx, info_step,
                task_description, visual_feedback_imgs, visual_feedback_base64_history,
                stderr_history, attempt_history, initial_visual_feedback,
                reward, terminated, truncated,
                turn_frames=turn_frames,
                wrist_turn_frames=wrist_turn_frames,
                wrist_base64_history=wrist_base64_history,
            )
            num_model_generations += 1
            _save_turn_feedback(
                config, trial, turn_index, decision_prompt, decision, mt_reasoning,
                visual_feedback_imgs[feedback_image_count:],
            )

            # The immediately prior attempt is present in full in this query;
            # this list is only sent on later queries as compact history.
            attempt_history.append(_summarize_attempt(turn_index, info_step))

            if mt_ensemble is not None:
                mt_ensemble["regeneration"] = num_regenerations + 1
                multiturn_ensemble_data.append(mt_ensemble)

            if decision == "regenerate":
                print("Model chose to regenerate code")
                new_blocks = _extract_code(new_code)
                all_responses.append({
                    "multi_turn_prompt": decision_prompt if config.get("save_multiturn_prompts", False) else None,
                    "block_idx": [code_block_idx],
                    "code_blocks": new_blocks,
                    "decision": "regenerate",
                    "reasoning": mt_reasoning if mt_reasoning is not None else "",
                })
                _save_model_code_round(
                    config,
                    trial,
                    num_regenerations + 1,
                    "regenerate",
                    new_blocks,
                    turn_index=code_block_idx,
                    raw_response=new_code,
                )
                del code_blocks[code_block_idx:]
                del code_block_metadata[code_block_idx:]
                code_blocks.extend(new_blocks)
                feedback_image_paths = (
                    [
                        path
                        for path in (
                            f"turn_{turn_index:02d}/feedback_current_agentview.png",
                            f"turn_{turn_index:02d}/feedback_current_wrist.png",
                        )
                        if os.path.isfile(os.path.join(trial_dir, path))
                    ]
                    if trial_dir
                    else []
                )
                regenerated_sft_context = {
                    **sft_shared,
                    "generation": num_regenerations + 1,
                    "regenerated": True,
                    "input_kind": "feedback",
                    "prompt_path": f"turn_{turn_index:02d}/feedback_prompt.txt",
                    "image_paths": feedback_image_paths,
                    "raw_response_path": (
                        f"turn_{code_block_idx:02d}/model_response_round_"
                        f"{num_regenerations + 1:02d}_regenerate.txt"
                    ),
                }
                code_block_metadata.extend(
                    [
                        {
                            "generation": num_regenerations + 1,
                            "regenerated": True,
                            "regenerated_at_idx": code_block_idx,
                            "sft_context": regenerated_sft_context,
                        }
                    ]
                    * len(new_blocks)
                )
                num_regenerations += 1
                if new_blocks and config.get("reset_before_regeneration", False):
                    obs = _reset_before_regeneration(
                        env, config, trial, turn_index=code_block_idx,
                    )
                if partial_artifacts is not None:
                    partial_artifacts["num_regenerations"] = num_regenerations

            elif decision == "finish":
                all_responses.append({
                    "decision": "finish",
                    "reasoning": mt_reasoning if mt_reasoning is not None else (new_code or ""),
                })
                print("Model chose to finish")
                num_finishes += 1
                if partial_artifacts is not None:
                    partial_artifacts["num_finishes"] = num_finishes
                break

        print(f"Code block {code_block_idx} done")
        print(f"Number of code blocks: {len(code_blocks)}")

        # Save intermediate artifacts (code, logs) per code block
        final_code = _annotate_code_blocks(code_blocks, code_block_metadata)
        _save_trial_artifacts(
            config, trial, info_step["sandbox_rc"], reward,
            info_step.get("task_completed", False), final_code, raw_code,
            all_responses, ["-" * 100, "Generated program:", final_code],
            visual_feedback_imgs,
            artifact_label="after_execution",
            artifact_turn_index=turn_index,
        )

        # Only save intermediate video if NOT doing per-turn saving
        # (per-turn saving is deferred to after the loop to avoid clearing the buffer)
        if not recording_frames:
            _save_trial_video(
                env, config, trial, info_step, reward, len(code_blocks),
                suffix_extra=str(len(code_blocks)),
            )

    print("Code blocks done")

    # --- 5. Build final summary ---
    final_code = _annotate_code_blocks(code_blocks, code_block_metadata)
    num_code_blocks = len(code_blocks)

    if partial_artifacts is not None:
        partial_artifacts["final_code"] = final_code
        partial_artifacts["num_code_blocks"] = num_code_blocks

    # Override sandbox_rc for terminated-episode stderr
    if "executing action in terminated episode" in info_step["stderr"]:
        sandbox_rc_override = 0
    if sandbox_rc_override is not None:
        info_step["sandbox_rc"] = sandbox_rc_override
        if executed_programs:
            executed_programs[-1]["sandbox_rc"] = sandbox_rc_override

    stderr = "\n\n".join(stderr_history) if stderr_history else info_step["stderr"]
    log_lines = _build_log_lines(
        final_code, info_step, reward, terminated, truncated,
        num_regenerations, num_finishes, num_code_blocks,
        stderr_override=stderr,
    )

    code_path = _save_trial_artifacts(
        config, trial, info_step["sandbox_rc"], reward,
        info_step.get("task_completed", False), final_code, raw_code,
        all_responses, log_lines, visual_feedback_imgs,
        ensemble_data=ensemble_data,
        multiturn_ensemble_data=multiturn_ensemble_data,
    )
    if code_path is None and code_block_idx > 0:
        latest_turn_code = os.path.join(
            _turn_dir(config, trial, code_block_idx - 1), "executed_code.py"
        )
        if os.path.exists(latest_turn_code):
            code_path = latest_turn_code

    # Save per-turn and combined videos
    if recording_frames and turn_frame_ranges:
        _save_turn_and_combined_videos(
            env, config, trial, info_step, reward, turn_frame_ranges,
        )
    elif config.get("save_aggregate_code_and_video", True):
        _save_trial_video(env, config, trial, info_step, reward, num_code_blocks)

    success = info_step["sandbox_rc"] == 0
    _finalize_sft_turn_records(
        config,
        trial,
        trajectory_final_success=bool(info_step.get("task_completed", False)),
        reward=reward,
        sandbox_rc=info_step["sandbox_rc"],
        num_model_generations=num_model_generations,
    )

    # --- Evolving skill library integration (opt-in) ---
    if config.get("evolve_skill_library", False) and info_step.get("task_completed", False):
        try:
            from capx.skills import SkillLibrary

            skill_lib_path = config.get("skill_library_path", None)
            skill_lib = SkillLibrary(path=skill_lib_path)
            task_name = config.get("task_name", f"trial_{trial}")
            new_skills = skill_lib.extract_from_code(final_code, task_name=task_name)
            skill_lib.save()
            if new_skills:
                print(f"[SkillLibrary] Extracted {len(new_skills)} new skill(s): {new_skills}")
        except Exception as exc:
            print(f"[SkillLibrary] Skill extraction failed: {exc}")

    print(f"Trial {trial} took {time.time() - trial_start_time:.2f} seconds")

    gc.collect()

    return TrialSummary(
        trial=trial,
        success=success,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        sandbox_rc=info_step["sandbox_rc"],
        log="\n".join(log_lines),
        task_completed=info_step.get("task_completed", None),
        code_path=code_path,
        num_regenerations=num_regenerations,
        num_finishes=num_finishes,
        num_code_blocks=num_code_blocks,
        executed_programs=executed_programs,
        num_model_generations=num_model_generations,
    )


def _patch_libero_goal(env: CodeExecutionEnvBase, obs: dict[str, Any]) -> None:
    """Inject the LIBERO task language into the prompt template if applicable."""
    if not hasattr(env.low_level_env, "handle"):
        return
    handle = env.low_level_env.handle
    if (
        hasattr(handle, "task_language")
        and "libero_environment_goal" in obs["full_prompt"][-1]["content"][0]["text"]
    ):
        goal = getattr(handle, "task_language")
        obs["full_prompt"][-1]["content"][0]["text"] = (
            obs["full_prompt"][-1]["content"][0]["text"].format(
                libero_environment_goal=goal
            )
        )
