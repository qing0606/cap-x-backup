#!/usr/bin/env bash
# Build a validated export and run the intentionally tiny Qwen3-VL LoRA smoke job.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
cd "$repo_dir"

python scripts/export_libero_sft.py --overwrite
python scripts/train_qwen3vl_sft.py \
  --config sft_configs/qwen3_vl_8b_lora_smoke.yaml
