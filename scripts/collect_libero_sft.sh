#!/usr/bin/env bash
# Collect CaP-X LIBERO SFT trajectories across one or more task YAMLs.
# The normal path shares API services across the batch and one environment per task.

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
  --batch NUMBERS                Comma-separated SFT batch number(s) to run when
                                --tasks is omitted. Example: 2,3
                                Default: 1 (the ten simplest libero_object tasks).
  --seed START                   First LIBERO seed for consecutive collection. Default: 0.
  --seeds-per-task COUNT         Consecutive seeds per task. Default: 1.
  --seeds VALUES                 Explicit comma-separated LIBERO seeds, e.g. 0,10,20,30,40.
                                Cannot be combined with --seed or --seeds-per-task.
  --run-label LABEL              Readable prefix for each unique run directory. Default: sft_v0.
  --output-root DIR              Override the SFT collection root directory.
  --cuda-visible-devices DEVICES Set CUDA_VISIBLE_DEVICES for the shared batch runner.
  --max-tokens COUNT             Default: 8192.
  --max-model-generations COUNT  Override the YAML multi-turn generation limit.
                                SFT-v0 defaults to 3.
  --reasoning-effort LEVEL       Default: medium.
  --temperature VALUE            Default: 1.0.
  --debug                        Pass --debug True to CaP-X.
  --continue-on-launch-error     Continue after a launcher/model-service failure.
                                By default, stop immediately to avoid collecting
                                further invalid runs after an API error.
  --fail-fast                    Deprecated compatibility alias; this is the default.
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
# A non-zero launcher exit means an infrastructure/model-service failure, not
# an ordinary unsuccessful LIBERO trajectory.  Stop by default so a persistent
# error (for example HTTP 400) cannot consume the remaining batch.
fail_fast=true
forward_args=()

while (($#)); do
  case "$1" in
    --model|--server-url|--tasks|--batch|--seed|--seeds-per-task|--seeds|--run-label|--output-root|--cuda-visible-devices|--max-tokens|--max-model-generations|--reasoning-effort|--temperature)
      if (($# < 2)); then
        echo "Missing value for $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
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
    --continue-on-launch-error) fail_fast=false; shift ;;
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
  echo "--seed must be non-negative and --seeds-per-task must be a positive integer." >&2
  exit 2
fi
IFS=',' read -r -a selected_batches <<< "$batch"
if ((${#selected_batches[@]} == 0)); then
  echo "--batch must contain at least one positive integer." >&2
  exit 2
fi
declare -A seen_batches=()
for selected_batch in "${selected_batches[@]}"; do
  if ! [[ "$selected_batch" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid batch in --batch: ${selected_batch}" >&2
    exit 2
  fi
  if [[ -n "${seen_batches[$selected_batch]+x}" ]]; then
    echo "Duplicate batch in --batch: ${selected_batch}" >&2
    exit 2
  fi
  seen_batches["$selected_batch"]=1
done
batch_description="$(IFS=,; echo "${selected_batches[*]}")"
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
    for selected_batch in "${selected_batches[@]}"; do
      if grep -qx "  batch: ${selected_batch}" "$config_path"; then
        configs+=("$config_path")
        break
      fi
    done
  done
  shopt -u nullglob
fi

if ((${#configs[@]} == 0)); then
  echo "No SFT task configs found for batch(es) ${batch_description} in ${config_dir}" >&2
  exit 2
fi

# A seed must never be used for both SFT and evaluation of the same task.
# Only Seen Val/Test tasks can also appear in the SFT configuration directory.
eval_config_root="${repo_dir}/env_configs/libero/pilot_qwen/eval_v0"
for config_path in "${configs[@]}"; do
  task_name="$(basename "${config_path%.yaml}")"
  for eval_split in seen_val seen_test; do
    eval_config="${eval_config_root}/${eval_split}/${task_name}.yaml"
    [[ -f "$eval_config" ]] || continue
    reserved_seed_csv="$(sed -n 's/^  fixed_seeds: \[\(.*\)\]$/\1/p' "$eval_config")"
    reserved_seed_csv="${reserved_seed_csv// /}"
    if [[ -z "$reserved_seed_csv" ]]; then
      echo "Could not read evaluation seeds from ${eval_config}" >&2
      exit 2
    fi
    for launch_seed in "${launch_seeds[@]}"; do
      for ((seed_offset = 0; seed_offset < trials_per_launch; seed_offset++)); do
        effective_seed=$((launch_seed + seed_offset))
        if ((effective_seed < 0 || effective_seed > 49)); then
          echo "LIBERO seed must be in 0--49; got ${effective_seed}." >&2
          exit 2
        fi
        if [[ ",${reserved_seed_csv}," == *",${effective_seed},"* ]]; then
          echo "SFT seed ${effective_seed} for ${task_name} is reserved by ${eval_split}." >&2
          echo "Choose a different seed so the same task state is not used for training and evaluation." >&2
          exit 2
        fi
      done
    done
  done
done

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
handle_interrupt() {
  echo
  echo "SFT collection interrupted; stopping without launching further tasks." >&2
  exit 130
}
trap handle_interrupt INT TERM

if [[ -n "$task_names" ]]; then
  echo "Collecting ${#configs[@]} explicitly selected task(s); ${seed_description}."
else
  echo "Collecting batch(es) ${batch_description}: ${#configs[@]} task(s); ${seed_description}."
fi
echo "Teacher: ${model} @ ${server_url}"

failed_configs=()
if ((${#forward_args[@]})) || [[ "$fail_fast" == false ]]; then
  echo "Using the compatibility launcher path for forwarded arguments or --continue-on-launch-error." >&2
  for config_path in "${configs[@]}"; do
    task_name="$(basename "${config_path%.yaml}")"
    for launch_seed in "${launch_seeds[@]}"; do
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
else
  collection_seeds=()
  for launch_seed in "${launch_seeds[@]}"; do
    for ((seed_offset = 0; seed_offset < trials_per_launch; seed_offset++)); do
      collection_seeds+=("$((launch_seed + seed_offset))")
    done
  done
  seed_csv="$(IFS=,; echo "${collection_seeds[*]}")"
  collector_cmd=(
    uv run --no-sync --active python scripts/collect_libero_sft_batch.py
    --model "$model"
    --server-url "$server_url"
    --output-root "$collection_root"
    --run-label "$run_label"
    --seeds "$seed_csv"
    --temperature "$temperature"
    --reasoning-effort "$reasoning_effort"
    --max-tokens "$max_tokens"
  )
  for config_path in "${configs[@]}"; do
    collector_cmd+=(--config-path "$config_path")
  done
  if [[ -n "$max_model_generations" ]]; then
    collector_cmd+=(--max-model-generations "$max_model_generations")
  fi
  if [[ "$debug" == true ]]; then
    collector_cmd+=(--debug)
  fi
if [[ -n "$cuda_devices" ]]; then
    if ! (cd "$repo_dir" && CUDA_VISIBLE_DEVICES="$cuda_devices" "${collector_cmd[@]}"); then
      failed_configs+=("shared_batch")
    fi
  elif ! (cd "$repo_dir" && "${collector_cmd[@]}"); then
    failed_configs+=("shared_batch")
  fi
fi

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
