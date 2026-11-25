"""Qwen3-VL supervised fine-tuning building blocks for CaP-X JSONL datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at {path}:{line_number}")
                rows.append(row)
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def select_rows(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows
    return sorted(rows, key=lambda row: row["sample_key"])[:limit]


class Qwen3VLCaPCollator:
    """Build padded Qwen3-VL batches with loss restricted to assistant code."""

    def __init__(self, processor: Any, dataset_dir: Path, max_length: int = 16384) -> None:
        self.processor = processor
        self.dataset_dir = dataset_dir
        self.max_length = max_length
        self.pad_token_id = (
            processor.tokenizer.pad_token_id
            if processor.tokenizer.pad_token_id is not None
            else processor.tokenizer.eos_token_id
        )
        if self.pad_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")

    def _messages_and_images(self, row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for message in row["messages"]:
            content = message["content"]
            if isinstance(content, str):
                messages.append({"role": message["role"], "content": content})
                continue
            rebuilt: list[dict[str, Any]] = []
            for part in content:
                if part["type"] == "text":
                    rebuilt.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image":
                    image_path = self.dataset_dir / part["path"]
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Dataset image is missing: {image_path}")
                    with Image.open(image_path) as source:
                        image = source.convert("RGB")
                    images.append(image)
                    rebuilt.append({"type": "image", "image": image})
                else:
                    raise ValueError(f"Unsupported exported content type {part['type']!r}")
            messages.append({"role": message["role"], "content": rebuilt})
        if len(images) != row["input_image_count"]:
            raise ValueError(f"Image count mismatch for {row['sample_key']}")
        if not 1 <= len(images) <= 4:
            raise ValueError(f"Unsupported image count for {row['sample_key']}: {len(images)}")
        return messages, images

    def _render_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool
    ) -> str:
        """Render the model-native template for one saved CaP-X request.

        Subclasses may override this narrow hook when a model family requires
        an explicit template option.  Keeping message construction and image
        order in the base collator prevents model-specific training entrypoints
        from reconstructing CaP-X history differently.
        """

        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    def _one(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        messages, images = self._messages_and_images(row)
        prompt_text = self._render_chat_template(messages, add_generation_prompt=True)
        complete_messages = [*messages, {"role": "assistant", "content": row["answer"]}]
        complete_text = self._render_chat_template(complete_messages, add_generation_prompt=False)
        prompt = self.processor(text=[prompt_text], images=[images], return_tensors="pt")
        complete = self.processor(text=[complete_text], images=[images], return_tensors="pt")
        prompt_ids = prompt["input_ids"][0]
        input_ids = complete["input_ids"][0]
        if input_ids.numel() > self.max_length:
            raise ValueError(
                f"{row['sample_key']} is {input_ids.numel()} tokens, above the {self.max_length} token limit; "
                "refusing to silently truncate CaP context"
            )
        if input_ids.numel() <= prompt_ids.numel() or not torch.equal(
            input_ids[: prompt_ids.numel()], prompt_ids
        ):
            raise ValueError(f"Chat-template prefix mismatch for {row['sample_key']}")
        labels = input_ids.clone()
        # This masks system/user text, every expanded image token, and the
        # assistant role marker. Only executable code and its closing delimiter
        # contribute to loss.
        labels[: prompt_ids.numel()] = -100
        if not torch.any(labels != -100):
            raise ValueError(f"No assistant labels for {row['sample_key']}")
        example = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "pixel_values": complete["pixel_values"],
            "image_grid_thw": complete["image_grid_thw"],
        }
        # Qwen3.5 supplies this sequence alongside input_ids to distinguish
        # text and multimodal placeholders for M-RoPE.  Older Qwen3-VL
        # Processors do not expose it, so retain it only when present.
        if "mm_token_type_ids" in complete:
            example["mm_token_type_ids"] = complete["mm_token_type_ids"][0]
        return example

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        examples = [self._one(feature) for feature in features]
        batch = {
            "input_ids": pad_sequence(
                [example["input_ids"] for example in examples],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [example["attention_mask"] for example in examples],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [example["labels"] for example in examples],
                batch_first=True,
                padding_value=-100,
            ),
            # Qwen3-VL consumes visual patches as one flat image batch and uses
            # image_grid_thw to map them back to each prompt.
            "pixel_values": torch.cat([example["pixel_values"] for example in examples], dim=0),
            "image_grid_thw": torch.cat([example["image_grid_thw"] for example in examples], dim=0),
        }
        mm_token_type_ids = [example.get("mm_token_type_ids") for example in examples]
        if any(value is not None for value in mm_token_type_ids):
            if not all(value is not None for value in mm_token_type_ids):
                raise ValueError("Cannot mix samples with and without mm_token_type_ids in one batch")
            batch["mm_token_type_ids"] = pad_sequence(
                mm_token_type_ids, batch_first=True, padding_value=0
            )
        return batch
