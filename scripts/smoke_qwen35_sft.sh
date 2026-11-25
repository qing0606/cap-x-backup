#!/usr/bin/env bash
# Run the intentionally tiny local Qwen3.5-4B LoRA smoke job.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
cd "$repo_dir"

if [[ ! -f outputs/sft_datasets/libero_v0/manifest.json ]]; then
  echo "Missing exported SFT dataset. Run: python scripts/export_libero_sft.py --overwrite" >&2
  exit 1
fi

python scripts/train_qwen35_sft.py \
  --config sft_configs/qwen35_4b_lora_smoke.yaml
