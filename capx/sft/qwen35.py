"""Qwen3.5 multimodal SFT support for CaP-X exported trajectories.

Qwen3.5's native chat template opens a reasoning block by default.  CaP-X
targets are executable Python code, so SFT must use the template's
``enable_thinking=False`` generation form.  This preserves the actual saved
CaP-X request (system prompt, history, feedback, images and order) while
making the prompt a strict token prefix of the completed code response.
"""

from __future__ import annotations

from typing import Any

import torch

from capx.sft.qwen3vl import Qwen3VLCaPCollator


class Qwen35CaPCollator(Qwen3VLCaPCollator):
    """CaP-X collator using Qwen3.5's non-thinking code-generation template."""

    def _render_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool
    ) -> str:
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )

    def _one(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Mask every template-control token, including Qwen3.5's end marker.

        The base collator establishes the exact image-expanded prompt prefix.
        Qwen3.5 then appends an ``<|im_end|>`` control token after the code.
        The base model already knows that delimiter; supervising it would make
        the SFT loss include something other than the collected Assistant code.
        """

        example = super()._one(row)
        answer_ids = self.processor.tokenizer(
            row["answer"], add_special_tokens=False
        )["input_ids"]
        if not answer_ids:
            raise ValueError(f"No target-code tokens for {row['sample_key']}")
        first_label = torch.nonzero(example["labels"] != -100, as_tuple=False)[0].item()
        target_end = first_label + len(answer_ids)
        if target_end > example["input_ids"].numel() or not torch.equal(
            example["input_ids"][first_label:target_end],
            torch.tensor(answer_ids, dtype=example["input_ids"].dtype),
        ):
            raise ValueError(
                f"Qwen3.5 template does not preserve the target-code token span for "
                f"{row['sample_key']}"
            )
        labels = torch.full_like(example["input_ids"], -100)
        labels[first_label:target_end] = example["input_ids"][first_label:target_end]
        example["labels"] = labels
        return example
