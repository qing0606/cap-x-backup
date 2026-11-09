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
  --tasks NAMES                  Comma-separated YAML stems. Overrides --batch.
                                Example: spatial_0,object_2,goal_1
  --batch NUMBER                 SFT collection batch to run when --tasks is omitted.
                                Default: 1 (the ten simplest libero_object tasks).
  --seed START                   First LIBERO seed for consecutive collection. Default: 0.
  --seeds-per-task COUNT         Consecutive seeds per task. Default: 1.
  --seeds VALUES                 Explicit comma-separated LIBERO seeds, e.g. 0,10,20,30,40.
                                Cannot be combined with --seed or --seeds-per-task.
  --run-label LABEL              Readable prefix for each unique run directory. Default: sft_v0.
  --output-root DIR              Override the SFT collection root directory.
  --cuda-visible-devices DEVICES Set CUDA_VISIBLE_DEVICES for every task launch.
  --max-tokens COUNT             Default: 8192.
  --max-model-generations COUNT  Override the YAML multi-turn generation limit.
                                SFT-v0 defaults to 3.
  --reasoning-effort LEVEL       Default: medium.
  --temperature VALUE            Default: 1.0.
  --debug                        Pass --debug True to CaP-X.
  --fail-fast                    Stop at the first task-launch failure.
  -h, --help                     Show this help.

Arguments after `--` are forwarded unchanged to every capx/envs/launch.py call.
For example: -- --max-model-generations 2

Outputs are appended under:
  outputs/sft_collections/libero_v0/<suite>/task_<id>/seed_<seed>/run_<unique-id>/

At completion, the script prints trajectory-level and turn-level success rates.
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
config_dir="${repo_dir}/env_configs/libero/pilot_qwen/sft_v0"

model=""
server_url=""
task_names=""
batch=1
seed=0
seeds_per_task=1
seed_values=""
seed_was_set=false
seeds_per_task_was_set=false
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
    --batch) batch="$2"; shift 2 ;;
    --seed) seed="$2"; seed_was_set=true; shift 2 ;;
    --seeds-per-task) seeds_per_task="$2"; seeds_per_task_was_set=true; shift 2 ;;
    --seeds) seed_values="$2"; shift 2 ;;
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
if ! [[ "$seed" =~ ^[0-9]+$ && "$seeds_per_task" =~ ^[1-9][0-9]*$ && "$batch" =~ ^[1-9][0-9]*$ ]]; then
  echo "--seed must be non-negative; --batch and --seeds-per-task must be positive integers." >&2
  exit 2
fi
if [[ -n "$seed_values" && ( "$seed_was_set" == true || "$seeds_per_task_was_set" == true ) ]]; then
  echo "--seeds cannot be combined with --seed or --seeds-per-task." >&2
  exit 2
fi
launch_seeds=()
if [[ -n "$seed_values" ]]; then
  IFS=',' read -r -a launch_seeds <<< "$seed_values"
  if ((${#launch_seeds[@]} == 0)); then
    echo "--seeds must contain at least one non-negative integer." >&2
    exit 2
  fi
  declare -A seen_seeds=()
  for launch_seed in "${launch_seeds[@]}"; do
    if ! [[ "$launch_seed" =~ ^[0-9]+$ ]]; then
      echo "Invalid seed in --seeds: $launch_seed" >&2
      exit 2
    fi
    if [[ -n "${seen_seeds[$launch_seed]+x}" ]]; then
      echo "Duplicate seed in --seeds: $launch_seed" >&2
      exit 2
    fi
    seen_seeds["$launch_seed"]=1
  done
  trials_per_launch=1
  seed_description="explicit seeds: ${launch_seeds[*]}"
else
  launch_seeds=("$seed")
  trials_per_launch="$seeds_per_task"
  seed_description="${seeds_per_task} consecutive seed(s), starting at ${seed}"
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
    if grep -qx "  batch: ${batch}" "$config_path"; then
      configs+=("$config_path")
    fi
  done
  shopt -u nullglob
fi

if ((${#configs[@]} == 0)); then
  echo "No SFT task configs found for batch ${batch} in ${config_dir}" >&2
  exit 2
fi

if [[ -n "$output_root" ]]; then
  if [[ "$output_root" = /* ]]; then
    collection_root="$output_root"
  else
    collection_root="${repo_dir}/${output_root#./}"
  fi
else
  collection_root="${repo_dir}/outputs/sft_collections/libero_v0"
fi
batch_marker="$(mktemp)"
trap 'rm -f "$batch_marker"' EXIT

if [[ -n "$task_names" ]]; then
  echo "Collecting ${#configs[@]} explicitly selected task(s); ${seed_description}."
else
  echo "Collecting batch ${batch}: ${#configs[@]} task(s); ${seed_description}."
fi
echo "Teacher: ${model} @ ${server_url}"

failed_configs=()
for config_path in "${configs[@]}"; do
  task_name="$(basename "${config_path%.yaml}")"
  echo
  echo "===== SFT task: ${task_name} ====="
  for launch_seed in "${launch_seeds[@]}"; do
    echo "----- seed: ${launch_seed} -----"
    launch_cmd=(
      uv run --no-sync --active capx/envs/launch.py
      --config-path "$config_path"
      --model "$model"
      --server-url "$server_url"
      --temperature "$temperature"
      --reasoning-effort "$reasoning_effort"
      --max-tokens "$max_tokens"
      --seed "$launch_seed"
      --total-trials "$trials_per_launch"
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
        failed_configs+=("${task_name}:seed_${launch_seed}")
        [[ "$fail_fast" == true ]] && break 2
      fi
    elif ! (cd "$repo_dir" && "${launch_cmd[@]}"); then
      failed_configs+=("${task_name}:seed_${launch_seed}")
      [[ "$fail_fast" == true ]] && break 2
    fi
  done
done

uv run --no-sync --active python - "$collection_root" "$batch_marker" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
marker = Path(sys.argv[2]).stat().st_mtime_ns
metadata_paths = [
    path for path in root.rglob("metadata.json")
    if path.stat().st_mtime_ns > marker
]
accepted_turns = 0
total_turns = 0
execution_success_turns = 0
task_success_turns = 0
initial_turns = 0
initial_task_successes = 0
feedback_turns = 0
feedback_task_successes = 0
final_success_runs = set()
for path in root.rglob("sft_record.json"):
    if path.stat().st_mtime_ns <= marker:
        continue
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    if not isinstance(record, dict):
        continue

    total_turns += 1
    execution_success = bool(record.get("execution_success", False))
    task_success = bool(record.get("task_success", False))
    execution_success_turns += int(execution_success)
    task_success_turns += int(task_success)
    accepted_turns += int(bool(record.get("accepted_for_sft", False)))

    if record.get("sample_type") == "initial_generation":
        initial_turns += 1
        initial_task_successes += int(task_success)
    else:
        feedback_turns += 1
        feedback_task_successes += int(task_success)

    trial_result = record.get("trial_result")
    if (
        isinstance(trial_result, dict)
        and bool(trial_result.get("trajectory_final_success", False))
    ) or task_success:
        final_success_runs.add(path.parent.parent)

def rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator / denominator:.1%}"

print("Batch SFT summary:")
print(f"  New trajectories: {len(metadata_paths)}")
print(
    "  Final task success: "
    f"{len(final_success_runs)}/{len(metadata_paths)} "
    f"({rate(len(final_success_runs), len(metadata_paths))})"
)
print(
    "  Program execution success (turn): "
    f"{execution_success_turns}/{total_turns} "
    f"({rate(execution_success_turns, total_turns)})"
)
print(
    "  Task success (turn): "
    f"{task_success_turns}/{total_turns} "
    f"({rate(task_success_turns, total_turns)})"
)
print(
    "  Initial-generation task success: "
    f"{initial_task_successes}/{initial_turns} "
    f"({rate(initial_task_successes, initial_turns)})"
)
print(
    "  Feedback-regeneration task success: "
    f"{feedback_task_successes}/{feedback_turns} "
    f"({rate(feedback_task_successes, feedback_turns)})"
)
print(
    "  Accepted SFT turns: "
    f"{accepted_turns}/{total_turns} "
    f"({rate(accepted_turns, total_turns)})"
)
print(f"  Collection root: {root}")
PY
summary_rc=$?
if ((summary_rc != 0)); then
  echo "SFT collection finished, but batch summary generation failed." >&2
  exit "$summary_rc"
fi


if ((${#failed_configs[@]})); then
  echo "SFT collection finished with failures: ${failed_configs[*]}" >&2
  exit 1
fi
echo "SFT collection completed successfully."
