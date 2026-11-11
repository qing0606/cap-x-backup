#!/usr/bin/env bash
# Evaluate frozen CaP-X LIBERO splits.  The optional CUDA selector is consumed
# here so it is set before Python imports CUDA-using libraries.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
cuda_devices=""
forward_args=()

while (($#)); do
  case "$1" in
    --cuda-visible-devices)
      cuda_devices="$2"
      shift 2
      ;;
    -h|--help)
      (cd "$repo_dir" && uv run --no-sync --active python scripts/evaluate_libero.py --help)
      exit 0
      ;;
    *)
      forward_args+=("$1")
      shift
      ;;
  esac
done

if [[ -n "$cuda_devices" ]]; then
  (cd "$repo_dir" && CUDA_VISIBLE_DEVICES="$cuda_devices" \
    uv run --no-sync --active python scripts/evaluate_libero.py "${forward_args[@]}")
else
  (cd "$repo_dir" && uv run --no-sync --active python scripts/evaluate_libero.py "${forward_args[@]}")
fi

