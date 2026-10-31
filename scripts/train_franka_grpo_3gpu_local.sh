#!/usr/bin/env bash
# Local low-memory profile for three 24 GB GPUs.
# This keeps the upstream training script unchanged and does not use GPU 2.
set -euo pipefail

DATE=$(date +%m%d)
# Use a dedicated variable so an old CUDA_VISIBLE_DEVICES=0 from CaP-X inference
# cannot accidentally turn this into a one-GPU training run.
export CUDA_VISIBLE_DEVICES=${CAPRL_CUDA_VISIBLE_DEVICES:-0,1,3}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
# Xet/CAS is unreliable through the current local proxy. The regular HTTPS
# downloader supports resuming its sequential .incomplete files.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-600}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-60}
# Each Robosuite reward subprocess uses roughly 0.6 GB of host RAM.  Keep the
# pool small because three FSDP2 workers with CPU offload already use ~200 GB.
export CAPX_REWARD_NUM_PROCESSES=${CAPX_REWARD_NUM_PROCESSES:-4}

DATA_SOURCE=${DATA_SOURCE:-franka_robosuite_pick_place_code_env}
ALGO=${ALGO:-grpo}
ACTOR_STRATEGY=${ACTOR_STRATEGY:-fsdp2}
FSDP2_OFFLOAD_POLICY=${FSDP2_OFFLOAD_POLICY:-True}
GROUP_SIZE=${GROUP_SIZE:-6}
TRAIN_DATASET_SIZE=${TRAIN_DATASET_SIZE:-96}
VAL_DATASET_SIZE=${VAL_DATASET_SIZE:-96}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-96}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-96}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}
MODEL_TAG=${MODEL_PATH##*/}
DATA_ROOT=${DATA_ROOT:-/home/fankeqing/data/capx/franka_robosuite_3gpu}
TRAIN_TEMPERATURE=${TRAIN_TEMPERATURE:-1.0}
N_GPUS=${N_GPUS:-3}
PYROKI_PORT=${PYROKI_PORT:-8116}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-20}
# Optional smoke-test cap. Use an integer such as 1, or leave as null to train
# for TOTAL_EPOCHS.
MAX_TRAINING_STEPS=${MAX_TRAINING_STEPS:-null}
SAVE_FREQ=${SAVE_FREQ:-5}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS:-12}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.70}
# Pin the vLLM KV cache instead of deriving it from gpu_memory_utilization.
# On 24 GB cards, automatic sizing has no safe ratio: a low ratio creates no
# cache, while a high ratio leaves too little room for the temporary FSDP
# state-dict shard used when synchronizing actor weights into vLLM.
ROLLOUT_KV_CACHE_MEMORY_BYTES=${ROLLOUT_KV_CACHE_MEMORY_BYTES:-536870912}
HF_DOWNLOAD_WORKERS=${HF_DOWNLOAD_WORKERS:-2}

if [[ "${N_GPUS}" -ne 3 ]]; then
  echo "This profile expects N_GPUS=3; got ${N_GPUS}." >&2
  exit 2
fi

# Download and verify every weight shard in the driver process. A bare
# `hf download REPO` may fall back to an incomplete cached snapshot when the
# metadata request fails, so the index and every shard are requested by name.
# Re-running resumes regular HTTP .incomplete files.
if [[ ! -d "${MODEL_PATH}" ]]; then
  MODEL_REPO=${MODEL_PATH}
  echo "Downloading and verifying model weights (Xet disabled)..."
  INDEX_PATH=$(hf download "${MODEL_REPO}" model.safetensors.index.json --max-workers 1)
  mapfile -t WEIGHT_FILES < <(
    python -c 'import json, sys; data=json.load(open(sys.argv[1])); print("\n".join(sorted(set(data["weight_map"].values()))))' "${INDEX_PATH}"
  )
  if [[ "${#WEIGHT_FILES[@]}" -eq 0 ]]; then
    echo "No weight shards found in ${INDEX_PATH}." >&2
    exit 3
  fi
  hf download "${MODEL_REPO}" \
    config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt \
    "${WEIGHT_FILES[@]}" --max-workers "${HF_DOWNLOAD_WORKERS}"

  MODEL_PATH=$(dirname "${INDEX_PATH}")
  for weight_file in "${WEIGHT_FILES[@]}"; do
    if [[ ! -s "${MODEL_PATH}/${weight_file}" ]]; then
      echo "Missing model shard after download: ${MODEL_PATH}/${weight_file}" >&2
      exit 4
    fi
  done
  echo "Verified ${#WEIGHT_FILES[@]} weight shards in ${MODEL_PATH}."
fi

# MODEL_PATH is now a local directory, so Ray workers never need a network HEAD.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Start the CPU-based IK service only when it is not already running.
if ! python -c "import socket; s=socket.create_connection(('127.0.0.1', ${PYROKI_PORT}), timeout=1); s.close()" 2>/dev/null; then
  echo "Starting PyRoKi IK server on port ${PYROKI_PORT}..."
  CUDA_VISIBLE_DEVICES="" python -m capx.serving.launch_pyroki_server \
    --port "${PYROKI_PORT}" --host 127.0.0.1 &
  PYROKI_PID=$!
  for _ in $(seq 1 60); do
    if python -c "import socket; s=socket.create_connection(('127.0.0.1', ${PYROKI_PORT}), timeout=1); s.close()" 2>/dev/null; then
      echo "PyRoKi IK server ready (PID ${PYROKI_PID})"
      break
    fi
    sleep 1
  done
  trap 'kill "${PYROKI_PID}" 2>/dev/null || true' EXIT
fi

mkdir -p "${DATA_ROOT}"
if [[ ! -f "${DATA_ROOT}/train.parquet" || ! -f "${DATA_ROOT}/test.parquet" ]]; then
  echo "Preparing ${TRAIN_DATASET_SIZE}/${VAL_DATASET_SIZE} train/validation examples..."
  python -m capx.cli.prepare_verl_dataset \
    --output-dir "${DATA_ROOT}" \
    --train-size "${TRAIN_DATASET_SIZE}" \
    --val-size "${VAL_DATASET_SIZE}" \
    --data-source "${DATA_SOURCE}"
fi

USE_KL_LOSS=false
if [[ "${ALGO}" == "grpo" ]]; then
  USE_KL_LOSS=true
fi

echo "Using physical GPUs ${CUDA_VISIBLE_DEVICES}; VeRL sees ${N_GPUS} logical GPUs."
echo "Model=${MODEL_PATH}, actor_strategy=${ACTOR_STRATEGY}, fsdp2_offload=${FSDP2_OFFLOAD_POLICY}, group=${GROUP_SIZE}, batch=${TRAIN_BATCH_SIZE}, epochs=${TOTAL_EPOCHS}, max_steps=${MAX_TRAINING_STEPS}, save_freq=${SAVE_FREQ}"
echo "vLLM KV cache=${ROLLOUT_KV_CACHE_MEMORY_BYTES} bytes per GPU (explicit; utilization ratio is ignored by vLLM)"
echo "Robosuite reward processes=${CAPX_REWARD_NUM_PROCESSES} (CPU/OSMesa)"

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=${ALGO} \
  data.train_files=${DATA_ROOT}/train.parquet \
  data.val_files=${DATA_ROOT}/test.parquet \
  data.train_batch_size=${TRAIN_BATCH_SIZE} \
  data.val_batch_size=${VAL_BATCH_SIZE} \
  data.max_prompt_length=1024 \
  data.max_response_length=1024 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path=${MODEL_PATH} \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.enable_activation_offload=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.strategy=${ACTOR_STRATEGY} \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
  actor_rollout_ref.actor.kl_loss_coef=0.02 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.fsdp_config.offload_policy=${FSDP2_OFFLOAD_POLICY} \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=${TRAIN_TEMPERATURE} \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.n=${GROUP_SIZE} \
  actor_rollout_ref.rollout.agent.num_workers=${AGENT_NUM_WORKERS} \
  actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=${ROLLOUT_KV_CACHE_MEMORY_BYTES} \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.2 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  algorithm.use_kl_in_reward=False \
  custom_reward_function.path=verl_agent_reward/capx_franka_reward.py \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger=[wandb] \
  trainer.project_name=capx \
  trainer.experiment_name=${ALGO}_${MODEL_TAG}_${DATA_SOURCE}_${DATE}_3gpu_offload_group_${GROUP_SIZE} \
  trainer.n_gpus_per_node=${N_GPUS} \
  trainer.nnodes=1 \
  trainer.save_freq=${SAVE_FREQ} \
  trainer.default_local_dir=${DATA_ROOT}/checkpoints/\${trainer.project_name}/\${trainer.experiment_name} \
  trainer.test_freq=-1 \
  trainer.total_epochs=${TOTAL_EPOCHS} \
  trainer.total_training_steps=${MAX_TRAINING_STEPS} \
  trainer.val_before_train=False \
  reward_model.launch_reward_fn_async=True \
  reward_model.reward_manager=prime
