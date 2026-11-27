"""Utility functions for launch.py."""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import multiprocessing
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fastapi
import numpy as np
import requests
import uvicorn
from PIL import Image

from capx.envs.configs.instantiate import instantiate
from capx.envs.configs.loader import DictLoader

# Re-export LLM client symbols for backward compatibility
from capx.llm.client import (  # noqa: F401
    CLAUDE_MODELS,
    ENSEMBLE_CONFIGS,
    GPT_MODELS,
    OPENROUTER_MODELS,
    OPENROUTER_SERVER_URL,
    OSS_MODELS,
    VLM_MODELS,
    ModelQueryArgs,
    _completions_to_responses_convert_prompt,
    collapse_text_image_inputs,
    is_openrouter_model,
    query_model as _query_model,
    query_model_streaming as _query_model_streaming,
    query_model_ensemble as _query_model_ensemble,
    query_single_model_ensemble as _query_single_model_ensemble,
)

if TYPE_CHECKING:
    from capx.envs.launch import LaunchArgs

multiprocessing.set_start_method("spawn", force=True)


@dataclass
class TrialSummary:
    """Summary of a single trial execution."""

    trial: int
    success: bool
    reward: float
    terminated: bool
    truncated: bool
    sandbox_rc: int
    log: str
    task_completed: bool | None = None
    code_path: str | None = None
    num_regenerations: int = 0
    num_finishes: int = 0
    num_code_blocks: int = 0
    # Compact per-program outcomes used by the result-only LIBERO evaluator.
    # They remain in memory unless an evaluator explicitly writes its JSONL.
    executed_programs: list[dict[str, Any]] = field(default_factory=list)
    num_model_generations: int = 0


def _trial_artifact_dir(config: dict[str, Any], trial: int) -> Path:
    """Return the artifact directory for one trial (or one SFT seed)."""
    episode_artifact_dir = config.get("episode_artifact_dir")
    if episode_artifact_dir:
        return Path(episode_artifact_dir)
    output_dir = Path(config["output_dir"])
    if config.get("sft_collection", False):
        return output_dir / f"seed_{trial:04d}" / config["sft_run_dir_name"]
    return output_dir / f"trial_{trial:02d}"


def run_server_proc(api_cfg) -> multiprocessing.Process:
    # Make sure we use spawn for CUDA
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=instantiate,  # child will call main(**cfg) via Hydra-style instantiate
        args=(api_cfg,),
        daemon=True,
    )
    proc.start()
    return proc


def _load_config(args: LaunchArgs) -> tuple[Any, dict[str, Any], list]:
    """Load YAML configuration and merge with command-line arguments.

    Args:
        args: Command-line arguments

    Returns:
        Tuple of (env_factory, merged_config_dict)
        - env_factory: Dict with _target_ for instantiating the environment
        - merged_config_dict: Execution config with CLI overrides applied
    """
    config_path = os.path.expanduser(args.config_path)
    configs_dict = DictLoader.load([config_path])

    # Extract environment factory (don't instantiate yet - that happens per worker)
    if "env" not in configs_dict:
        raise ValueError(
            f"YAML config {config_path} must contain 'env' key with environment configuration"
        )
    env_factory = configs_dict["env"]

    api_servers = configs_dict.get("api_servers", None)

    # Merge server URLs and VDM model settings from YAML into args
    # (CLI args take priority; YAML fills in when CLI uses defaults)
    _CLI_DEFAULTS = {
        "server_url": "http://127.0.0.1:8110/chat/completions",
        "visual_differencing_model": "google/gemini-3.1-pro-preview",
        "visual_differencing_model_server_url": "http://127.0.0.1:8110/chat/completions",
        "visual_differencing_model_api_key": None,
    }
    for field, cli_default in _CLI_DEFAULTS.items():
        current_value = getattr(args, field, cli_default)
        if current_value == cli_default and field in configs_dict:
            setattr(args, field, configs_dict[field])

    # Build merged config dict (CLI args override YAML)
    merged_config = {
        "total_trials": args.total_trials
        if args.total_trials is not None
        else configs_dict.get("trials", 10),
        "max_model_generations": args.max_model_generations
        if args.max_model_generations is not None
        else configs_dict.get("max_model_generations", None),
        "seed": args.seed if args.seed is not None else configs_dict.get("seed", None),
        "num_workers": args.num_workers
        if args.num_workers is not None
        else configs_dict.get("num_workers", 1),
        "record_video": args.record_video
        if args.record_video is not None
        else configs_dict.get("record_video", False),
        "output_dir": args.output_dir
        if args.output_dir is not None
        else configs_dict.get("output_dir", None),
        "use_oracle_code": args.use_oracle_code
        if args.use_oracle_code is not None
        else configs_dict.get("use_oracle_code", False),
        "resume_idx": configs_dict.get("resume_idx", None),
        "use_visual_feedback": args.use_visual_feedback
        if args.use_visual_feedback is not None
        else configs_dict.get("use_visual_feedback", False),
        "use_img_differencing": args.use_img_differencing
        if args.use_img_differencing is not None
        else configs_dict.get("use_img_differencing", False),
        "use_parallel_ensemble": args.use_parallel_ensemble
        if args.use_parallel_ensemble is not None
        else configs_dict.get("use_parallel_ensemble", False),
        "use_video_differencing": args.use_video_differencing
        if args.use_video_differencing is not None
        else configs_dict.get("use_video_differencing", False),
        "use_wrist_camera": args.use_wrist_camera
        if args.use_wrist_camera is not None
        else configs_dict.get("use_wrist_camera", False),
        "use_multimodel": args.use_multimodel
        if args.use_multimodel is not None
        else configs_dict.get("use_multimodel", False),
        "web_ui": getattr(args, "web_ui", None)
        if getattr(args, "web_ui", None) is not None
        else configs_dict.get("web_ui", False),
        "web_ui_port": getattr(args, "web_ui_port", None)
        if getattr(args, "web_ui_port", None) is not None
        else configs_dict.get("web_ui_port", 8200),
        "save_multiturn_prompts": configs_dict.get("save_multiturn_prompts", False),
        # Multi-turn execution controls are YAML-level experiment settings.
        # They must be forwarded explicitly because the runner only receives
        # this merged config, rather than the full YAML dictionary.
        "reset_before_regeneration": configs_dict.get("reset_before_regeneration", False),
        "structured_environment_feedback": configs_dict.get(
            "structured_environment_feedback", False
        ),
        "save_aggregate_code_and_video": configs_dict.get(
            "save_aggregate_code_and_video", True
        ),
        "sft_collection": configs_dict.get("sft_collection", None),
    }

    return env_factory, merged_config, api_servers


def _extract_code(content: str) -> list[str]:
    """Extract one executable Python program from a model response.

    Args:
        content: Raw model response

    Returns:
        Extracted Python code list
    """
    # Qwen reasoning models can return their thinking and final answer in one
    # ``content`` field when the server is not configured with a reasoning
    # parser. The program after the final closing marker is the answer.
    if "</think>" in content:
        content = content.rsplit("</think>", maxsplit=1)[-1].lstrip()

    fence_start = "```python\n"
    fence_end = "```"
    if fence_start in content:
        # A model may emit a draft, discuss it, then emit a revised program.
        # Keep the last *independent, complete* Python block rather than
        # slicing from the first opening fence to the final closing fence.
        # The latter merges prose and several programs into invalid Python.
        fenced_blocks: list[str] = []
        search_from = 0
        while True:
            start_idx = content.find(fence_start, search_from)
            if start_idx < 0:
                break
            code_start = start_idx + len(fence_start)
            end_idx = content.find(fence_end, code_start)
            if end_idx < 0:
                break
            fenced_blocks.append(content[code_start:end_idx].strip())
            search_from = end_idx + len(fence_end)

        if fenced_blocks:
            # Prefer the final revision, but do not replace a valid earlier
            # program with a truncated/invalid final block.
            for candidate in reversed(fenced_blocks):
                try:
                    compile(candidate, "<model-response>", "exec")
                except SyntaxError:
                    continue
                content = candidate
                break
            else:
                content = fenced_blocks[-1]

    content = content.strip()
    # NOTE: might gen empty code block at the end
    # content_list = content.split("breakpoint_code_block()")

    return [content]


def _append_labeled_images(
    content: list[dict],
    label: str,
    images: str | list[str] | None,
) -> None:
    """Append one or two labelled images to a chat content list."""
    if images is None:
        return
    image_list = [images] if isinstance(images, str) else images
    if not image_list:
        return
    content.append({"type": "text", "text": label})
    view_names = ("agentview", "wrist view")
    for image_idx, image in enumerate(image_list):
        if len(image_list) > 1:
            content.append(
                {"type": "text", "text": f"{view_names[min(image_idx, 1)]}:"}
            )
        content.append({"type": "image_url", "image_url": {"url": image}})


def _build_multi_turn_decision_prompt_legacy(
    obs: dict[str, np.ndarray],
    complete_multi_turn_prompt: str,
    visual_feedback: str | list[str] | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    initial_visual_feedback: str | list[str] | None = None,
    is_video_feedback: bool = False,
) -> list[dict]:
    """Build the multi-turn decision prompt for the model.

    Args:
        obs: The observation
        complete_multi_turn_prompt: The formatted multi-turn prompt with the executed and remaining code blocks
        visual_feedback: The base64 encoded image of the current state of the environment
        visual_differencing_feedback: Text description from VDM (image or video based)
        is_video_feedback: If True, use video-appropriate framing for the differencing feedback.

    Returns:
        The multi-turn decision prompt as a list of dictionaries
    """
    multi_turn_decision_prompt = copy.deepcopy(obs["full_prompt"])
    _append_labeled_images(
        multi_turn_decision_prompt[-1]["content"],
        "Included below are images of the original initial state. "
        "A regenerated program will start from this state.",
        initial_visual_feedback,
    )
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": complete_multi_turn_prompt}
    )
    _append_labeled_images(
        multi_turn_decision_prompt[-1]["content"],
        "Included below are images of the environment after the program above was executed.",
        visual_feedback,
    )
    if visual_differencing_feedback is not None:
        if is_video_feedback:
            feedback_header = (
                "Included below is a description of the robot's execution based "
                "on video observation of this turn:"
            )
        else:
            feedback_header = (
                "Included below is the observed differences between the current "
                "state of the environment (afer the code above was executed) and "
                "the previous state of the environment (before the code above was "
                "executed):"
            )
        multi_turn_decision_prompt[-1]["content"].append(
            {"type": "text", "text": f"{feedback_header}\n{visual_differencing_feedback}"}
        )
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": "Based on the code output, potential error messages, and the observation made above, carefully reason about the following:\nPlease respond with EXACTLY ONE of the following:\n- The word 'REGENERATE' followed immediately by new Python code in a fenced code block (```python...```) if you want to modify the code.\n- The word 'FINISH' if the task appears to be complete"}
    )
    # collapse the last message
    multi_turn_decision_prompt[-1]["content"] = collapse_text_image_inputs(multi_turn_decision_prompt[-1]["content"])
    return multi_turn_decision_prompt


def _build_multi_turn_decision_prompt(
    obs: dict[str, np.ndarray],
    complete_multi_turn_prompt: str,
    visual_feedback: str | list[str] | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    initial_visual_feedback: str | list[str] | None = None,
    is_video_feedback: bool = False,
) -> list[dict]:
    """Build the multi-turn decision prompt for the model.

    Args:
        obs: The observation
        complete_multi_turn_prompt: The formatted multi-turn prompt with the executed and remaining code blocks
        visual_feedback: The base64 encoded image of the current state of the environment
        visual_differencing_feedback: Text description from VDM (image or video based)
        is_video_feedback: If True, use video-appropriate framing for the differencing feedback.

    Returns:
        The multi-turn decision prompt as a list of dictionaries
    """
    multi_turn_decision_prompt = copy.deepcopy(obs["full_prompt"])
    _append_labeled_images(
        multi_turn_decision_prompt[-1]["content"],
        "Included below are images of the original initial state. "
        "A regenerated program will start from this state.",
        initial_visual_feedback,
    )
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": complete_multi_turn_prompt}
    )
    _append_labeled_images(
        multi_turn_decision_prompt[-1]["content"],
        "Included below are images of the environment after the program above was executed.",
        visual_feedback,
    )
    if visual_differencing_feedback is not None:
        if is_video_feedback:
            feedback_header = (
                "Included below is a description of the robot's execution based "
                "on video observation of this turn:"
            )
        else:
            feedback_header = (
                "Included below is the observed differences between the current "
                "state of the environment (afer the code above was executed) and "
                "the previous state of the environment (before the code above was "
                "executed):"
            )
        multi_turn_decision_prompt[-1]["content"].append(
            {"type": "text", "text": f"{feedback_header}\n{visual_differencing_feedback}"}
        )
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": "Based on the code output, potential error messages, and the observation made above, carefully reason about the following:\nPlease respond with EXACTLY ONE of the following:\n- The word 'REGENERATE' followed immediately by new Python code in a fenced code block (```python...```) if you want to modify the code.\n- The word 'FINISH' if the task appears to be complete"}
    )
    # collapse the last message
    multi_turn_decision_prompt[-1]["content"] = collapse_text_image_inputs(multi_turn_decision_prompt[-1]["content"])
    return multi_turn_decision_prompt


def _parse_multi_turn_decision(content: str) -> tuple[str, str | None]:
    """Parses the multi-turn decision response from the model

    Args:
        content: The model's response to the multi-turn decision prompt

    Returns:
        A tuple containing the decision and the new code (if any)
    """
    if content is not None and ("REGENERATE" in content):
        return "regenerate", content.split("REGENERATE")[1].strip()  # new code
    else:
        return "finish", content


def _get_visual_feedback(
    env, use_wrist_camera: bool = False,
) -> tuple[str | list[str] | None, Image.Image | list[Image.Image] | None]:
    """Get visual feedback from the environment.

    Args:
        env: The environment.
        use_wrist_camera: If True, also render from the wrist camera and return
            lists of base64/PIL images (main camera first, wrist camera second).
            When False (default), returns a single base64 string and PIL image
            for backward compatibility.

    Returns:
        When ``use_wrist_camera`` is False (default):
            ``(base64_image, pil_image)`` — a single data-URL string and PIL image,
            or ``(None, None)`` on failure.
        When ``use_wrist_camera`` is True:
            ``(base64_list, pil_list)`` — lists of data-URL strings and PIL images
            (index 0 = main camera, index 1 = wrist camera), or ``(None, None)``
            on failure.
    """
    render_img = env.render()
    if render_img is None:
        return None, None

    def _encode(img_array):
        pil_img = Image.fromarray(img_array)
        buf = io.BytesIO()
        pil_img.save(buf, format="png")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}", pil_img

    main_b64, main_pil = _encode(render_img)

    if not use_wrist_camera:
        return main_b64, main_pil

    # Multiview: collect main + wrist camera images
    b64_list = [main_b64]
    pil_list = [main_pil]

    if hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            wrist_b64, wrist_pil = _encode(wrist_img)
            b64_list.append(wrist_b64)
            pil_list.append(wrist_pil)

    return b64_list, pil_list


def _save_trial_artifacts(
    config: dict[str, Any],
    trial: int,
    sandbox_rc: int,
    reward: float,
    task_completed: bool,
    final_code: str,
    raw_code: str | None,
    all_responses: list[dict],
    log_lines: list[str],
    visual_feedback_imgs: list[Image.Image],
    ensemble_data: dict[str, str] | None = None,
    multiturn_ensemble_data: list[dict[str, str]] | None = None,
    artifact_label: str = "final",
    artifact_turn_index: int | None = None,
) -> str | None:
    """Save final aggregate artifacts or one turn's program-state snapshot.

    Returns:
        Path to the saved aggregate code file, or None when aggregate code
        output is disabled or output_dir is not set.
    """
    if not config["output_dir"]:
        return None
    trial_dir = _trial_artifact_dir(config, trial)
    trial_dir.mkdir(parents=True, exist_ok=True)

    is_final = artifact_label == "final"
    if is_final:
        artifact_dir = trial_dir
        code_name = "code.py" if config.get("save_aggregate_code_and_video", True) else None
        responses_name = "all_responses.json"
        summary_name = "summary.txt"
    else:
        if artifact_turn_index is None:
            raise ValueError("artifact_turn_index is required for non-final trial artifacts")
        artifact_dir = trial_dir / f"turn_{artifact_turn_index:02d}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        code_name = "program_state_after_execution.py"
        responses_name = "responses_after_execution.json"
        summary_name = "summary_after_execution.txt"

    code_path = None
    if code_name is not None:
        code_path_obj = artifact_dir / code_name
        code_path_obj.write_text(final_code)
        code_path = str(code_path_obj)

    (artifact_dir / responses_name).write_text(json.dumps(all_responses, indent=2))
    (artifact_dir / summary_name).write_text("\n".join(log_lines))

    # Save initial ensemble data if provided
    if ensemble_data:
        if ensemble_data.get("ensemble_candidates_txt"):
            (trial_dir / "ensemble_candidates.txt").write_text(ensemble_data["ensemble_candidates_txt"])
        if ensemble_data.get("ensemble_synthesis_txt"):
            (trial_dir / "ensemble_synthesis.txt").write_text(ensemble_data["ensemble_synthesis_txt"])

    # Save multi-turn ensemble data (one file per regeneration)
    if multiturn_ensemble_data:
        for entry in multiturn_ensemble_data:
            regen_num = entry.get("regeneration", 0)
            if entry.get("ensemble_candidates_txt"):
                (trial_dir / f"ensemble_candidates_regen_{regen_num:02d}.txt").write_text(
                    entry["ensemble_candidates_txt"]
                )
            if entry.get("ensemble_synthesis_txt"):
                (trial_dir / f"ensemble_synthesis_regen_{regen_num:02d}.txt").write_text(
                    entry["ensemble_synthesis_txt"]
                )

    return code_path



def _print_and_save_summary(
    summaries: list[TrialSummary], args: LaunchArgs, config: dict[str, Any], start_time: float
) -> None:
    """Compute statistics, print them, and save to a file.

    Args:
        summaries: List of trial summaries
        args: Launch arguments
        config: Configuration dictionary
    """
    # Compute statistics
    success_count = 0
    task_completed_count = 0
    total_reward = 0.0
    total_code_blocks = 0
    total_regenerations = 0
    total_finishes = 0
    executed_trials = len(summaries)

    for summary in summaries:
        print(summary.log)
        if summary.code_path:
            print(f"Code saved to {summary.code_path}")
        success_count += int(summary.success)
        total_reward += summary.reward
        task_completed_count += int(summary.task_completed is not None and summary.task_completed)
        total_code_blocks += summary.num_code_blocks
        total_regenerations += summary.num_regenerations
        total_finishes += summary.num_finishes

    if executed_trials == 0:
        print("No trials completed.")
        return

    success_rate = success_count / executed_trials
    average_reward = total_reward / executed_trials
    average_code_blocks = total_code_blocks / executed_trials
    average_regenerations = total_regenerations / executed_trials
    average_finishes = total_finishes / executed_trials

    # Retrieve Git info
    import subprocess

    try:
        git_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.STDOUT
            )
            .decode("utf-8")
            .strip()
        )
        git_dirty = (
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.STDOUT)
            .decode("utf-8")
            .strip()
        )
        is_dirty = bool(git_dirty)
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_commit = "unknown"
        is_dirty = False

    import time

    elapsed_time = time.time() - start_time
    print("\nSummary Statistics:")
    print(f"Model: {args.model}")
    print(f"Visual Differencing Model: {args.visual_differencing_model}") if config[
        "use_img_differencing"
    ] else ""
    print(f"Config Path: {args.config_path}")
    print(f"Git Commit: {git_commit} (Dirty: {is_dirty})")
    print(f"Total number of trials: {executed_trials}")
    print(
        f"Code generation success rate / Average reward / Task completed: \n{success_rate:.3f}/{average_reward:.3f}/{task_completed_count}"
    )
    print(f"Average code blocks: {average_code_blocks:.3f}")
    print(f"Average regenerations: {average_regenerations:.3f}")
    print(f"Average finishes: {average_finishes:.3f}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")

    # Write summaries to a txt file
    if config["output_dir"]:
        summary_dir = Path(config.get("sft_summary_dir") or config["output_dir"])
        summary_dir.mkdir(parents=True, exist_ok=True)
        with open(summary_dir / "summaries.txt", "w") as f:
            f.write(f"Model: {args.model}\n")
            f.write(f"Visual Differencing Model: {args.visual_differencing_model}\n") if config[
                "use_img_differencing"
            ] else ""
            f.write(f"Config Path: {args.config_path}\n")
            f.write(f"Git Commit: {git_commit} (Dirty: {is_dirty})\n")
            f.write(f"Total number of trials: {executed_trials}\n")
            f.write(
                f"Code generation success rate / Average reward / Task completed: \n{success_rate:.3f}/{average_reward:.3f}/{task_completed_count}\n"
            )
            f.write(f"Average code blocks: {average_code_blocks:.3f}\n")
            f.write(f"Average regenerations: {average_regenerations:.3f}\n")
            f.write(f"Average finishes: {average_finishes:.3f}\n")
            f.write(f"Elapsed time: {elapsed_time:.2f} seconds\n")
