#!/usr/bin/env bash
# Evaluate a local Hugging Face model or a VeRL FSDP checkpoint end to end.
set -Eeuo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-${REPO_ROOT}/.venv-rl/bin/python}

MODEL_DIR=""
OUTPUT_TAG=""
SEED=10000
TRIALS=30
TEMPERATURE=0.2
MAX_TOKENS=1024
MAX_MODEL_LEN=3072
GPU=0
PORT=8000
GPU_MEMORY_UTILIZATION=0.60
NUM_WORKERS=1
RECORD_VIDEO=False
CONFIG_PATH=env_configs/cube_stack/franka_robosuite_cube_stack_privileged.yaml
OUTPUT_ROOT=outputs/caprl_eval
SERVER_START_TIMEOUT=180

usage() {
    cat <<'EOF'
Usage:
  bash scripts/eval_caprl_model.sh --model-dir PATH [options]

The model path may be:
  1. A normal Hugging Face model directory containing config.json and weights.
  2. A VeRL global_step_N directory containing actor/ shards.
  3. A VeRL actor directory containing model_world_size_*_rank_*.pt.
  4. A VeRL experiment root containing latest_checkpointed_iteration.txt.

Options:
  --model-dir PATH              Model/checkpoint directory (required)
  --output-tag NAME             Short result label (auto-derived by default)
  --seed N                      First environment seed (default: 10000)
  --trials N                    Number of consecutive seeds (default: 30)
  --temperature FLOAT           Sampling temperature (default: 0.2)
  --max-tokens N                Maximum generated tokens (default: 1024)
  --max-model-len N             vLLM context length (default: 3072)
  --gpu ID                      Physical GPU used by vLLM (default: 0)
  --gpu-memory-utilization F    vLLM memory fraction (default: 0.60)
  --port N                      Local vLLM port (default: 8000)
  --num-workers N               Simulation workers (default: 1)
  --record-video BOOL           True or False (default: False)
  --config PATH                 CaP-X task config
  --output-root PATH            Result root (default: outputs/caprl_eval)
  --server-start-timeout N      Seconds to wait for vLLM (default: 180)
  -h, --help                    Show this help

Examples:
  # Base model, seeds 10000..10029
  bash scripts/eval_caprl_model.sh \
    --model-dir /home/fankeqing/models/Qwen2.5-Coder-3B-Instruct \
    --output-tag base_3b --seed 10000 --trials 30

  # Step 24; FSDP shards are merged automatically when needed
  bash scripts/eval_caprl_model.sh \
    --model-dir /path/to/experiment/global_step_24 \
    --output-tag rl_step24 --seed 10000 --trials 30
EOF
}

while (($#)); do
    case "$1" in
        --model-dir) MODEL_DIR=${2:?"--model-dir requires a value"}; shift 2 ;;
        --output-tag) OUTPUT_TAG=${2:?"--output-tag requires a value"}; shift 2 ;;
        --seed) SEED=${2:?"--seed requires a value"}; shift 2 ;;
        --trials) TRIALS=${2:?"--trials requires a value"}; shift 2 ;;
        --temperature) TEMPERATURE=${2:?"--temperature requires a value"}; shift 2 ;;
        --max-tokens) MAX_TOKENS=${2:?"--max-tokens requires a value"}; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN=${2:?"--max-model-len requires a value"}; shift 2 ;;
        --gpu) GPU=${2:?"--gpu requires a value"}; shift 2 ;;
        --gpu-memory-utilization) GPU_MEMORY_UTILIZATION=${2:?"--gpu-memory-utilization requires a value"}; shift 2 ;;
        --port) PORT=${2:?"--port requires a value"}; shift 2 ;;
        --num-workers) NUM_WORKERS=${2:?"--num-workers requires a value"}; shift 2 ;;
        --record-video) RECORD_VIDEO=${2:?"--record-video requires a value"}; shift 2 ;;
        --config) CONFIG_PATH=${2:?"--config requires a value"}; shift 2 ;;
        --output-root) OUTPUT_ROOT=${2:?"--output-root requires a value"}; shift 2 ;;
        --server-start-timeout) SERVER_START_TIMEOUT=${2:?"--server-start-timeout requires a value"}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${MODEL_DIR}" ]]; then
    echo "--model-dir is required." >&2
    usage >&2
    exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python environment not found: ${PYTHON_BIN}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ || ! "${TRIALS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "--seed must be a non-negative integer and --trials must be positive." >&2
    exit 2
fi
if [[ ! "${MAX_TOKENS}" =~ ^[1-9][0-9]*$ || ! "${MAX_MODEL_LEN}" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-tokens and --max-model-len must be positive integers." >&2
    exit 2
fi
if ((MAX_MODEL_LEN <= MAX_TOKENS)); then
    echo "--max-model-len must exceed --max-tokens to leave room for the prompt." >&2
    exit 2
fi

case "${RECORD_VIDEO,,}" in
    true|1|yes) RECORD_VIDEO=True ;;
    false|0|no) RECORD_VIDEO=False ;;
    *) echo "--record-video must be True or False." >&2; exit 2 ;;
esac

cd "${REPO_ROOT}"
MODEL_INPUT=$(realpath "${MODEL_DIR}")
if [[ ! -d "${MODEL_INPUT}" ]]; then
    echo "Model directory does not exist: ${MODEL_INPUT}" >&2
    exit 2
fi
if [[ "${CONFIG_PATH}" != /* ]]; then
    CONFIG_PATH=${REPO_ROOT}/${CONFIG_PATH}
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Task config does not exist: ${CONFIG_PATH}" >&2
    exit 2
fi

has_hf_weights() {
    local directory=$1
    compgen -G "${directory}/*.safetensors" >/dev/null || \
        compgen -G "${directory}/pytorch_model*.bin" >/dev/null
}

is_hf_model() {
    local directory=$1
    [[ -f "${directory}/config.json" ]] && has_hf_weights "${directory}"
}

MODEL_PATH=""
STEP_DIR=""
ACTOR_DIR=""

if is_hf_model "${MODEL_INPUT}"; then
    MODEL_PATH=${MODEL_INPUT}
elif [[ -f "${MODEL_INPUT}/latest_checkpointed_iteration.txt" ]]; then
    LATEST_STEP=$(tr -d '[:space:]' < "${MODEL_INPUT}/latest_checkpointed_iteration.txt")
    if [[ ! "${LATEST_STEP}" =~ ^[0-9]+$ ]]; then
        echo "Invalid checkpoint tracker in ${MODEL_INPUT}." >&2
        exit 2
    fi
    STEP_DIR=${MODEL_INPUT}/global_step_${LATEST_STEP}
    ACTOR_DIR=${STEP_DIR}/actor
elif compgen -G "${MODEL_INPUT}/model_world_size_*_rank_*.pt" >/dev/null; then
    ACTOR_DIR=${MODEL_INPUT}
    STEP_DIR=$(dirname "${ACTOR_DIR}")
elif compgen -G "${MODEL_INPUT}/actor/model_world_size_*_rank_*.pt" >/dev/null; then
    STEP_DIR=${MODEL_INPUT}
    ACTOR_DIR=${STEP_DIR}/actor
else
    echo "Could not recognize model format in: ${MODEL_INPUT}" >&2
    echo "Expected Hugging Face weights, a global_step_N directory, an actor directory, or an experiment root." >&2
    exit 2
fi

if [[ -n "${ACTOR_DIR}" ]]; then
    if ! compgen -G "${ACTOR_DIR}/model_world_size_*_rank_*.pt" >/dev/null; then
        echo "FSDP model shards are missing from: ${ACTOR_DIR}" >&2
        exit 2
    fi
    MERGED_DIR=${STEP_DIR}/hf_checkpoint
    if is_hf_model "${MERGED_DIR}"; then
        echo "Reusing merged checkpoint: ${MERGED_DIR}"
    else
        echo "Merging FSDP checkpoint: ${ACTOR_DIR}"
        echo "Merged Hugging Face model: ${MERGED_DIR}"
        "${PYTHON_BIN}" -m verl.model_merger merge \
            --backend fsdp \
            --local_dir "${ACTOR_DIR}" \
            --target_dir "${MERGED_DIR}" \
            --use_cpu_initialization
    fi
    MODEL_PATH=${MERGED_DIR}
fi

if ! is_hf_model "${MODEL_PATH}"; then
    echo "Resolved model is not a complete Hugging Face checkpoint: ${MODEL_PATH}" >&2
    exit 2
fi

if [[ -z "${OUTPUT_TAG}" ]]; then
    if [[ -n "${STEP_DIR}" ]]; then
        OUTPUT_TAG=$(basename "${STEP_DIR}")
        OUTPUT_TAG=${OUTPUT_TAG/global_step_/step}
    else
        OUTPUT_TAG=$(basename "${MODEL_PATH}")
    fi
fi
OUTPUT_TAG=${OUTPUT_TAG//[^[:alnum:]._-]/_}
RUN_TAG=${OUTPUT_TAG}_seed${SEED}_n${TRIALS}
RESULT_DIR=${OUTPUT_ROOT%/}/${RUN_TAG}

mkdir -p "${REPO_ROOT}/logs" "${OUTPUT_ROOT}"
SERVER_LOG=${REPO_ROOT}/logs/vllm_eval_${RUN_TAG}_port${PORT}.log

if "${PYTHON_BIN}" -c 'import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "${PORT}"; then
    echo "Port ${PORT} is already in use. Stop the existing server or choose --port." >&2
    exit 2
fi

# vLLM's CuMem allocator is incompatible with expandable_segments.
unset PYTORCH_CUDA_ALLOC_CONF
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${GPU}

SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting vLLM on physical GPU ${GPU}; log: ${SERVER_LOG}"
"${PYTHON_BIN}" -m capx.serving.vllm_server \
    --model "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

SERVER_READY=0
for ((second = 0; second < SERVER_START_TIMEOUT; second += 2)); do
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        SERVER_READY=1
        break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "vLLM exited during startup. Last log lines:" >&2
        tail -80 "${SERVER_LOG}" >&2 || true
        exit 1
    fi
    sleep 2
done
if [[ "${SERVER_READY}" -ne 1 ]]; then
    echo "vLLM was not ready after ${SERVER_START_TIMEOUT}s. Last log lines:" >&2
    tail -80 "${SERVER_LOG}" >&2 || true
    exit 1
fi

echo "Model:       ${MODEL_PATH}"
echo "Task config: ${CONFIG_PATH}"
echo "Seeds:       ${SEED}..$((SEED + TRIALS - 1))"
echo "Output:      ${RESULT_DIR}"

"${PYTHON_BIN}" -u capx/envs/launch.py \
    --config-path "${CONFIG_PATH}" \
    --server-url "http://127.0.0.1:${PORT}/v1/chat/completions" \
    --model "${MODEL_PATH}" \
    --temperature "${TEMPERATURE}" \
    --max-tokens "${MAX_TOKENS}" \
    --seed "${SEED}" \
    --total-trials "${TRIALS}" \
    --num-workers "${NUM_WORKERS}" \
    --record-video "${RECORD_VIDEO}" \
    --output-dir "${OUTPUT_ROOT}" \
    --output-tag "${RUN_TAG}"

echo "Evaluation complete: ${RESULT_DIR}"
find "${RESULT_DIR}" -name summary.txt -print

