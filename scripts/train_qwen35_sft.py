#!/usr/bin/env python3
"""LoRA SFT for Qwen3.5 multimodal CaP-X trajectories.

This is an offline Transformers + PEFT trainer.  It loads the local Base
Model directly and does not need a vLLM server, LIBERO environment, or any
CaP-X collection/evaluation entrypoint at training time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor, Trainer, TrainingArguments

# The dedicated Qwen3.5 virtual environment intentionally contains only ML
# dependencies.  Make this repository importable without requiring an editable
# install or changing the application's normal CaP-X environments.
REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from capx.sft.model_package import save_final_model_package
from capx.sft.qwen3vl import load_jsonl, select_rows
from capx.sft.qwen35 import Qwen35CaPCollator


# Qwen3.5 alternates regular attention layers with GatedDeltaNet linear
# attention layers.  Adapting only q/k/v/o would leave the latter frozen, so
# both families' Linear projections are included.  ``model.visual`` remains
# excluded below.
QWEN35_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class CodeOnlyLogitsTrainer(Trainer):
    """Compute Qwen3.5 logits only at supervised code positions.

    Qwen3.5 otherwise materializes a float32 logits tensor for every context
    token during loss computation.  CaP-X has long (up to 16K) prompts but
    only code is supervised, so that allocation can dominate 24 GB GPUs.
    The model's native ``logits_to_keep`` interface lets us retain exactly the
    causal positions that predict non-masked Assistant code tokens.

    The current single-GPU recipe deliberately uses micro-batch size one;
    gradient accumulation supplies a larger effective batch if needed.
    """

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.pop("labels")
        if labels.shape[0] != 1:
            raise ValueError(
                "Qwen3.5 code-only loss requires per_device batch size 1; "
                "use gradient_accumulation_steps for a larger effective batch"
            )
        # For a causal LM, logits at position t predict labels at t + 1.
        target_positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()
        if target_positions.numel() == 0:
            raise ValueError("Batch has no Assistant code tokens to supervise")
        outputs = model(**inputs, logits_to_keep=target_positions)
        targets = labels[0, 1:][target_positions].to(outputs.logits.device)
        loss = functional.cross_entropy(outputs.logits[0].float(), targets, reduction="mean")
        return (loss, outputs) if return_outputs else loss


@dataclass
class TrainConfig:
    model_name_or_path: str = "/home/fankeqing/models/Qwen3.5-4B"
    dataset_dir: str = "outputs/sft_datasets/libero_v0"
    output_dir: str = "outputs/sft_runs/qwen35_4b_lora"
    max_length: int = 16384
    max_train_samples: int | None = None
    max_validation_samples: int | None = None
    num_train_epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2.0e-4
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    logging_steps: int = 1
    save_steps: int = 25
    eval_steps: int = 25
    warmup_ratio: float = 0.03
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True
    bf16: bool = True
    seed: int = 17
    resume_from_checkpoint: str | None = None
    wandb_project: str | None = None
    run_name: str | None = None
    save_total_limit: int = 2
    generate_preview: bool = True


def _load_config(path: Path) -> TrainConfig:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    valid = {field.name for field in fields(TrainConfig)}
    unknown = sorted(set(raw) - valid)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")
    return TrainConfig(**raw)


def _load_processor_and_check_model(config: TrainConfig) -> tuple[Any, Any]:
    model_path = Path(config.model_name_or_path).expanduser().resolve()
    model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if model_config.model_type != "qwen3_5":
        raise ValueError(
            f"Expected a Qwen3.5 model (model_type='qwen3_5'), got {model_config.model_type!r}"
        )
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if not getattr(processor, "chat_template", None):
        raise ValueError("Qwen3.5 Processor has no chat_template")
    return model_config, processor


def _preflight(config: TrainConfig) -> dict[str, Any]:
    dataset_dir = Path(config.dataset_dir).expanduser().resolve()
    model_config, processor = _load_processor_and_check_model(config)
    train_rows = select_rows(load_jsonl(dataset_dir / "train.jsonl"), config.max_train_samples)
    validation_rows = select_rows(
        load_jsonl(dataset_dir / "validation.jsonl"), config.max_validation_samples
    )
    collator = Qwen35CaPCollator(processor, dataset_dir, config.max_length)
    batch = collator([train_rows[0], validation_rows[0]])
    return {
        "model_type": model_config.model_type,
        "processor": type(processor).__name__,
        "chat_template": "processor.apply_chat_template(enable_thinking=False)",
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "batch_shapes": {name: list(value.shape) for name, value in batch.items()},
        "supervised_tokens": int((batch["labels"] != -100).sum().item()),
        "max_length": config.max_length,
    }


def _generate_preview(
    model: Any,
    processor: Any,
    collator: Qwen35CaPCollator,
    row: dict[str, Any],
    output_dir: Path,
) -> None:
    """Save one deterministic adapter generation for format inspection."""

    prompt_messages, images = collator._messages_and_images(row)
    prompt_text = collator._render_chat_template(prompt_messages, add_generation_prompt=True)
    prompt = processor(text=[prompt_text], images=[images], return_tensors="pt")
    prompt = {key: value.to(model.device) for key, value in prompt.items()}
    with torch.inference_mode():
        generated = model.generate(**prompt, max_new_tokens=512, do_sample=False)
    response = processor.batch_decode(
        generated[:, prompt["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]
    (output_dir / "smoke_generation.txt").write_text(response + "\n", encoding="utf-8")


def _warmup_steps(config: TrainConfig, train_rows: list[dict[str, Any]]) -> int:
    """Translate the portable warmup ratio into Transformers 5's API."""

    if not 0.0 <= config.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if config.max_steps > 0:
        total_steps = config.max_steps
    else:
        batches_per_epoch = math.ceil(len(train_rows) / config.per_device_train_batch_size)
        optimizer_steps_per_epoch = math.ceil(
            batches_per_epoch / config.gradient_accumulation_steps
        )
        total_steps = math.ceil(config.num_train_epochs * optimizer_steps_per_epoch)
    return math.ceil(config.warmup_ratio * total_steps)


def train(config: TrainConfig, *, preflight_only: bool = False) -> None:
    report = _preflight(config)
    print(json.dumps(report, indent=2))
    if preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3.5-4B training; use --preflight-only without a GPU")
    if config.bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16=true but this GPU does not support bf16; set bf16: false in the config")
    if config.per_device_train_batch_size != 1 or config.per_device_eval_batch_size != 1:
        raise ValueError(
            "Qwen3.5 code-only loss currently requires per_device train/eval batch size 1; "
            "increase gradient_accumulation_steps instead"
        )

    dataset_dir = Path(config.dataset_dir).expanduser().resolve()
    run_dir = Path(config.output_dir).expanduser().resolve()
    checkpoint_dir = run_dir / "checkpoints"
    final_model_dir = run_dir / "final_model"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(config)
    (run_dir / "training_config.yaml").write_text(
        yaml.safe_dump(config_dict, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    resolved_config = {
        **config_dict,
        "model_name_or_path": str(Path(config.model_name_or_path).expanduser().resolve()),
        "dataset_dir": str(dataset_dir),
        "output_dir": str(run_dir),
    }
    (run_dir / "resolved_training_config.json").write_text(
        json.dumps(resolved_config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _, processor = _load_processor_and_check_model(config)
    train_rows = select_rows(load_jsonl(dataset_dir / "train.jsonl"), config.max_train_samples)
    validation_rows = select_rows(
        load_jsonl(dataset_dir / "validation.jsonl"), config.max_validation_samples
    )
    collator = Qwen35CaPCollator(processor, dataset_dir, config.max_length)
    model = AutoModelForMultimodalLM.from_pretrained(
        config.model_name_or_path,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=QWEN35_LORA_TARGET_MODULES,
        # The small CaP-X corpus adapts code-generation policy, not the visual encoder.
        exclude_modules=["model.visual"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if config.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", config.wandb_project)
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        # Transformers 5 removed warmup_ratio; computing this explicitly keeps
        # YAML configs portable while preserving the intended schedule.
        warmup_steps=_warmup_steps(config, train_rows),
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
        report_to=["wandb"] if config.wandb_project else [],
        run_name=config.run_name,
        save_total_limit=config.save_total_limit,
        seed=config.seed,
        dataloader_num_workers=0,
    )
    trainer = CodeOnlyLogitsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_rows,
        eval_dataset=validation_rows,
        data_collator=collator,
    )
    train_result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    save_final_model_package(
        model=model,
        processor=processor,
        final_model_dir=final_model_dir,
        base_model_path=config.model_name_or_path,
        dataset_dir=dataset_dir,
        training_config=resolved_config,
        repo_dir=Path(__file__).resolve().parents[1],
        max_context_tokens=config.max_length,
    )
    metrics = {
        "train_result": train_result.metrics,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        "log_history": trainer.state.log_history,
    }
    (run_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if config.generate_preview:
        model.config.use_cache = True
        _generate_preview(model, processor, collator, validation_rows[0], run_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    train(_load_config(args.config), preflight_only=args.preflight_only)


if __name__ == "__main__":
    main()
