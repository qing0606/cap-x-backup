# LIBERO SFT with Qwen3-VL-8B

This workflow is isolated from CaP-X collection, rollout, and evaluation. It
only reads immutable artifacts under `outputs/sft_collections/`.

## Export

Activate the existing RL environment and export the accepted records:

```bash
source .venv-rl/bin/activate
python scripts/export_libero_sft.py --overwrite
```

The exporter accepts only records where `accepted_for_sft` is exactly `true`.
It writes `train.jsonl`, `validation.jsonl`, content-addressed images, and a
`manifest.json` to `outputs/sft_datasets/libero_v0/`.

Each JSONL row retains teacher, task, seed, trajectory, turn, source-record and
execution-context metadata. The messages are recovered from
`all_responses.json`, rather than recreated from `feedback_prompt.txt`: this is
important because feedback requests already contain their complete historical
text and their original ordered images. Existing data has two images for an
initial request and four for a feedback request.

Splitting is grouped by `task + seed`. The exporter additionally joins groups
with identical text prompts (even when their images differ), so neither
duplicate prompts nor multiple turns/retries of the same initial state can
cross train/validation. It aborts on any resulting leakage or missing artifact.

## Preflight and smoke train

First run a CPU-safe preflight. It exercises the real Qwen3-VL chat template,
image expansion, 16K limit, padding, and assistant-only labels without loading
the 8B model:

```bash
source .venv-rl/bin/activate
python scripts/train_qwen3vl_sft.py \
  --config sft_configs/qwen3_vl_8b_lora_smoke.yaml --preflight-only
```

With a CUDA GPU visible, run the two-step/12-example adapter smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/smoke_libero_sft.sh
```

The smoke run has a portable final package and separate resumable checkpoints:

```text
outputs/sft_runs/qwen3_vl_8b_lora_smoke/
├── final_model/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── processor/                 # concrete processor.save_pretrained() files
│   └── model_manifest.json
├── checkpoints/checkpoint-*/
├── training_config.yaml
├── resolved_training_config.json
├── training_metrics.json
└── smoke_generation.txt
```

`final_model/` is the artifact for standalone loading or a later RL
initialization. `checkpoints/` additionally contain optimizer, scheduler and
Trainer state, and are the only artifacts suitable for resuming SFT. The final
manifest records base-model config/revision, the actual saved processor files,
available chat-template hash, dataset manifest hash, full LoRA config,
multimodal protocol, library versions and training Git provenance. It never
assumes the Processor uses a separate `chat_template.json` file.

Validate a migrated package without loading the 8B weights:

```bash
python scripts/verify_sft_adapter.py \
  --final-model-dir outputs/sft_runs/qwen3_vl_8b_lora_smoke/final_model \
  --base-model-path /path/to/Qwen3-VL-8B-Instruct
```

## Moving to another server

Copy the source collection directory or the exported dataset directory plus the
base model and `final_model/`. Update `model_name_or_path`, `dataset_dir`, and
`output_dir` in a copied YAML config. `resume_from_checkpoint` must point to a
directory under `checkpoints/`; `final_model/` is intentionally optimizer-free.
Set `wandb_project` to enable W&B. The trainer uses only Transformers and PEFT
and does not require DeepSpeed, TRL, or bitsandbytes.

The current configuration freezes the vision encoder and applies LoRA to the
language model's attention and MLP projections. It refuses silent sequence
truncation: a sample above 16K tokens must be addressed through data/prompt
design rather than losing context.
