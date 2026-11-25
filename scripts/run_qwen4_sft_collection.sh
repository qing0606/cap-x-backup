#!/usr/bin/env bash
# Stable local entry point for autonomous Qwen4-Max LIBERO SFT collection.
# All arguments are passed through to collect_libero_sft.sh.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

source .venv-libero/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CAPX_MODEL_REQUEST_TIMEOUT_SECONDS=1000
# Keep this collector separate from any shared default perception services.
export CAPX_API_PORT_OFFSET=10

exec bash scripts/collect_libero_sft.sh \
    --model Qwen4-Max \
    --server-url http://127.0.0.1:8012/chat/completions \
    --cuda-visible-devices 0 \
    --run-label qwen4max_sft_v0 \
    --max-tokens 8192 \
    --temperature 0.6 \
    "$@"
