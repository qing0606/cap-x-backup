#!/usr/bin/env python3
"""LoRA SFT for exported CaP-X LIBERO trajectories using Transformers + PEFT.

This program is intentionally independent of CaP-X rollout and evaluation
entrypoints. It trains only an adapter and never changes the base model.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

from capx.sft.model_package import save_final_model_package
from capx.sft.qwen3vl import Qwen3VLCaPCollator, load_jsonl, select_rows


@dataclass
class TrainConfig:
    model_name_or_path: str = "/home/fankeqing/models/Qwen3-VL-8B-Instruct"
    dataset_dir: str = "outputs/sft_datasets/libero_v0"
    output_dir: str = "outputs/sft_runs/qwen3_vl_8b_lora"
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


def _preflight(config: TrainConfig) -> dict[str, Any]:
    dataset_dir = Path(config.dataset_dir).expanduser().resolve()
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, local_files_only=True)
    train_rows = select_rows(load_jsonl(dataset_dir / "train.jsonl"), config.max_train_samples)
    validation_rows = select_rows(
        load_jsonl(dataset_dir / "validation.jsonl"), config.max_validation_samples
    )
    collator = Qwen3VLCaPCollator(processor, dataset_dir, config.max_length)
    batch = collator([train_rows[0], validation_rows[0]])
    return {
        "processor": type(processor).__name__,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "batch_shapes": {name: list(value.shape) for name, value in batch.items()},
        "supervised_tokens": int((batch["labels"] != -100).sum().item()),
        "max_length": config.max_length,
    }


def _generate_preview(
    model: Any,
    processor: Any,
    collator: Qwen3VLCaPCollator,
    row: dict[str, Any],
    output_dir: Path,
) -> None:
    """Save one adapter generation for a smoke-run format inspection."""

    prompt_messages, images = collator._messages_and_images(row)
    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    prompt = processor(text=[prompt_text], images=[images], return_tensors="pt")
    prompt = {key: value.to(model.device) for key, value in prompt.items()}
    with torch.inference_mode():
        generated = model.generate(**prompt, max_new_tokens=512, do_sample=False)
    response = processor.batch_decode(
        generated[:, prompt["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]
    (output_dir / "smoke_generation.txt").write_text(response + "\n")


def train(config: TrainConfig, *, preflight_only: bool = False) -> None:
    report = _preflight(config)
    print(json.dumps(report, indent=2))
    if preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-VL-8B training; use --preflight-only without a GPU")
    if config.bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16=true but this GPU does not support bf16; set bf16: false in the config")

    dataset_dir = Path(config.dataset_dir).expanduser().resolve()
    run_dir = Path(config.output_dir).expanduser().resolve()
    checkpoint_dir = run_dir / "checkpoints"
    final_model_dir = run_dir / "final_model"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Keep both the human-authored YAML and a machine-readable resolved copy at
    # the run root.  Checkpoints themselves remain disposable resume artifacts.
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
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, local_files_only=True)
    train_rows = select_rows(load_jsonl(dataset_dir / "train.jsonl"), config.max_train_samples)
    validation_rows = select_rows(
        load_jsonl(dataset_dir / "validation.jsonl"), config.max_validation_samples
    )
    collator = Qwen3VLCaPCollator(processor, dataset_dir, config.max_length)
    model = AutoModelForImageTextToText.from_pretrained(
        config.model_name_or_path,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float16,
        local_files_only=True,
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
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        # Preserve the vision encoder: this small corpus is for CaP policy
        # adaptation, not visual-grounding retraining.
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
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
        report_to=["wandb"] if config.wandb_project else [],
        run_name=config.run_name,
        save_total_limit=config.save_total_limit,
        seed=config.seed,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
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
