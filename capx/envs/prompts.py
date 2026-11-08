"""Shared prompt templates and resolution helpers for code-execution tasks."""

from __future__ import annotations

from typing import Any


LIBERO_INITIAL_PROMPT = """You are controlling a Franka Emika robot with API described below.
Goal: {libero_environment_goal}
You receive an image of the initial scene. You may write Python comments
for reasoning but ONLY write executable Python code, without code fences.
Use the available APIs to observe, reason, and act.
"""


LIBERO_RESET_MULTITURN_PROMPT = """The following complete program was just executed from the initial state:
```python
{executed_code}
```
The current console stdout is:
```
{console_stdout}
```
The current console stderr is:
```
{console_stderr}
```
Structured non-privileged environment feedback from this execution:
```json
{environment_feedback}
```
Earlier attempt history (the complete previous attempt is already shown above):
```json
{attempt_history}
```
The reported failure stage indicates where execution failed, not necessarily
the root cause. When revising the program, consider whether earlier target
selection, segmentation, geometric reasoning, or planning decisions
contributed to the failure.
If you choose `REGENERATE`, the simulator will reset to the exact same
initial state (same trial seed) before your program runs. Return one
complete standalone replacement program: include every observation,
perception, motion, and gripper action required for the goal. Do not
return a patch, continuation, or only the missing tail of the program.
"""


def resolve_multi_turn_prompt(
    env_factory: dict[str, Any], config: dict[str, Any]
) -> str | None:
    """Return an explicit YAML override or the shared reset-feedback template.

    A missing template preserves the historical single-turn behaviour unless the
    experiment explicitly enables both reset-before-regeneration and structured
    environment feedback, which is the protocol represented by the shared LIBERO
    template.
    """
    cfg = env_factory.get("cfg", {})
    if "multi_turn_prompt" in cfg:
        return cfg["multi_turn_prompt"]
    if config.get("reset_before_regeneration") and config.get(
        "structured_environment_feedback"
    ):
        return LIBERO_RESET_MULTITURN_PROMPT
    return None
