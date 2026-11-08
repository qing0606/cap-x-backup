#!/usr/bin/env bash
# Collect CaP-X LIBERO SFT trajectories across one or more task YAMLs.
# Each launcher invocation creates an independent, non-overwriting SFT run.

set -uo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/collect_libero_sft.sh --model MODEL --server-url URL [options] [-- EXTRA_LAUNCH_ARGS...]

Required:
  --model MODEL                  Policy/teacher model name.
  --server-url URL                Chat Completions endpoint for the teacher model.

Collection options:
  --tasks NAMES                  Comma-separated YAML stems; default: all SFT-v0 tasks.
                                Example: spatial_0,object_2,goal_1
  --seed START                   First LIBERO seed. Default: 0.
  --seeds-per-task COUNT         Consecutive seeds per task. Default: 1.
  --run-label LABEL              Readable prefix for each unique run directory. Default: sft_v0.
  --output-root DIR              Override the SFT collection root directory.
  --cuda-visible-devices DEVICES Set CUDA_VISIBLE_DEVICES for every task launch.
  --max-tokens COUNT             Default: 8192.
  --max-model-generations COUNT  Override the YAML multi-turn generation limit.
                                SFT-v0 defaults to 5.
  --reasoning-effort LEVEL       Default: medium.
  --temperature VALUE            Default: 1.0.
  --debug                        Pass --debug True to CaP-X.
  --fail-fast                    Stop at the first task-launch failure.
  -h, --help                     Show this help.

Arguments after `--` are forwarded unchanged to every capx/envs/launch.py call.
For example: -- --max-model-generations 2

Outputs are appended under:
  outputs/sft_collections/libero_v0/<suite>/task_<id>/seed_<seed>/run_<unique-id>/
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
config_dir="${repo_dir}/env_configs/libero/pilot_qwen/sft_v0"

model=""
server_url=""
task_names=""
seed=0
seeds_per_task=1
run_label="sft_v0"
output_root=""
cuda_devices=""
max_tokens=8192
max_model_generations=""
reasoning_effort="medium"
temperature=1.0
debug=false
fail_fast=false
forward_args=()

while (($#)); do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --server-url) server_url="$2"; shift 2 ;;
    --tasks) task_names="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --seeds-per-task) seeds_per_task="$2"; shift 2 ;;
    --run-label) run_label="$2"; shift 2 ;;
    --output-root) output_root="$2"; shift 2 ;;
    --cuda-visible-devices) cuda_devices="$2"; shift 2 ;;
    --max-tokens) max_tokens="$2"; shift 2 ;;
    --max-model-generations) max_model_generations="$2"; shift 2 ;;
    --reasoning-effort) reasoning_effort="$2"; shift 2 ;;
    --temperature) temperature="$2"; shift 2 ;;
    --debug) debug=true; shift ;;
    --fail-fast) fail_fast=true; shift ;;
    --)
      shift
      forward_args=("$@")
      break
      ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$model" || -z "$server_url" ]]; then
  echo "--model and --server-url are required." >&2
  usage >&2
  exit 2
fi
if ! [[ "$seed" =~ ^[0-9]+$ && "$seeds_per_task" =~ ^[1-9][0-9]*$ ]]; then
  echo "--seed must be non-negative and --seeds-per-task must be positive integers." >&2
  exit 2
fi
if [[ -n "$max_model_generations" && ! "$max_model_generations" =~ ^[1-9][0-9]*$ ]]; then
  echo "--max-model-generations must be a positive integer." >&2
  exit 2
fi

configs=()
if [[ -n "$task_names" ]]; then
  IFS=',' read -r -a selected_tasks <<< "$task_names"
  for task_name in "${selected_tasks[@]}"; do
    config_name="${task_name%.yaml}.yaml"
    config_path="${config_dir}/${config_name}"
    if [[ ! -f "$config_path" || "$config_name" == "base.yaml" ]]; then
      echo "Unknown SFT task config: $task_name" >&2
      exit 2
    fi
    configs+=("$config_path")
  done
else
  shopt -s nullglob
  for config_path in "${config_dir}"/*.yaml; do
    [[ "$(basename "$config_path")" == "base.yaml" ]] && continue
    configs+=("$config_path")
  done
  shopt -u nullglob
fi

if ((${#configs[@]} == 0)); then
  echo "No SFT task configs found in ${config_dir}" >&2
  exit 2
fi

echo "Collecting ${#configs[@]} task(s), ${seeds_per_task} seed(s) each, starting at seed ${seed}."
echo "Teacher: ${model} @ ${server_url}"

failed_configs=()
for config_path in "${configs[@]}"; do
  task_name="$(basename "${config_path%.yaml}")"
  echo
  echo "===== SFT task: ${task_name} ====="
  launch_cmd=(
    uv run --no-sync --active capx/envs/launch.py
    --config-path "$config_path"
    --model "$model"
    --server-url "$server_url"
    --temperature "$temperature"
    --reasoning-effort "$reasoning_effort"
    --max-tokens "$max_tokens"
    --seed "$seed"
    --total-trials "$seeds_per_task"
    --sft-run-label "$run_label"
  )
  if [[ -n "$max_model_generations" ]]; then
    launch_cmd+=(--max-model-generations "$max_model_generations")
  fi
  if [[ -n "$output_root" ]]; then
    launch_cmd+=(--output-dir "$output_root")
  fi
  if [[ "$debug" == true ]]; then
    launch_cmd+=(--debug True)
  fi
  launch_cmd+=("${forward_args[@]}")

  if [[ -n "$cuda_devices" ]]; then
    if ! (cd "$repo_dir" && CUDA_VISIBLE_DEVICES="$cuda_devices" "${launch_cmd[@]}"); then
      failed_configs+=("$task_name")
      [[ "$fail_fast" == true ]] && break
    fi
  elif ! (cd "$repo_dir" && "${launch_cmd[@]}"); then
    failed_configs+=("$task_name")
    [[ "$fail_fast" == true ]] && break
  fi
done

if ((${#failed_configs[@]})); then
  echo "SFT collection finished with failures: ${failed_configs[*]}" >&2
  exit 1
fi
echo "SFT collection completed successfully."
