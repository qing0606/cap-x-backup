nvidia-smi
cd /home/fankeqing/projects/cap-x
source /home/fankeqing/projects/cap-x/.venv/bin/activate

# ==================== Qwen 3.8 Max + LIBERO ====================
#  主进程会按配置自动启动 SAM3 (:8114)、Contact-GraspNet (:8115)、PyRoki (:8116)。
# ---- 终端 1：启动本地 OpenAI 兼容代理（保持该终端运行）----
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/secrets.env
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$QWEN_API_KEY" \
    --base-url "https://dashscope.aliyuncs.com/compatible-mode/v1" \
    --host 127.0.0.1 --port 8110

# ---- 终端 2：运行 1 个 LIBERO Spatial trial（无 Web UI）----
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CAPX_MODEL_REQUEST_TIMEOUT_SECONDS=1000

uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/franka_libero_spatial_0_reduced_qwen.yaml \
    --model qwen3.8-max \
    --server-url http://127.0.0.1:8110/chat/completions \
    --temperature 0.2 \
    --max-tokens 8192 \

# 输出会写入 outputs/franka_libero_spatial_0_reduced_qwen/。
# 批量实验时，可覆盖 --total-trials、--num-workers、--seed 和 --output-dir。

# ---- 终端 2：运行 3 类交互 Qwen Pilot（顺序执行，共 6 个 episode）----
# 基础抓取放置、开抽屉、开炉灶；每个任务固定 2 个 seed（trial 0、1），
# 每个 episode 最多 3 次模型生成。
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CAPX_MODEL_REQUEST_TIMEOUT_SECONDS=1000
for config in \
    env_configs/libero/pilot_qwen/spatial_0.yaml \
    env_configs/libero/pilot_qwen/drawer_goal_0.yaml \
    env_configs/libero/pilot_qwen/stove_goal_7.yaml
do
    uv run --no-sync --active capx/envs/launch.py \
        --config-path "$config" \
        --model qwen3.8-max \
        --server-url http://127.0.0.1:8110/chat/completions \
        --temperature 0.2 \
        --max-tokens 8192 \
        --total-trials 1 \
        --seed 0 \
        --debug True
done


.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/spatial_0/trial_00/turn_00/input_initial_agentview.png \
    --task "Place the black bowl that is between the plate and the ramekin on the plate."

.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/drawer_goal_0/trial_00/turn_00/input_initial_agentview.png \
    --task "Open the middle drawer of the cabinet."

.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/stove_goal_7/trial_00/turn_00/input_initial_agentview.png \
    --task "Turn on the stove."


# ==================== CaP-RL====================
nvidia-smi

# CaP-RL / Robosuite GRPO 三卡低显存配置。
cd /home/fankeqing/projects/cap-x
source .venv-rl/bin/activate
ray stop --force
export CAPRL_CUDA_VISIBLE_DEVICES=0,1,3
export MUJOCO_GL=egl
export DATA_SOURCE=franka_robosuite_pick_place_code_env
export DATA_ROOT=/home/fankeqing/data/capx/franka_robosuite_3gpu
export MODEL_PATH=/home/fankeqing/models/Qwen2.5-Coder-3B-Instruct
export N_GPUS=3
export ACTOR_STRATEGY=fsdp2
export FSDP2_OFFLOAD_POLICY=True
export ROLLOUT_KV_CACHE_MEMORY_BYTES=536870912
export GROUP_SIZE=4
export TRAIN_BATCH_SIZE=12
export VAL_BATCH_SIZE=12
export AGENT_NUM_WORKERS=6
export CAPX_REWARD_NUM_PROCESSES=4
export MAX_TRAINING_STEPS=8
export TOTAL_EPOCHS=1
export SAVE_FREQ=2
bash scripts/train_franka_grpo_3gpu_local.sh


# 查看所有参数。脚本会自动识别 HF 模型 / global_step / actor 分片 / checkpoint 根目录，
# 需要时自动合并 FSDP，并自动启动和关闭 vLLM。
bash scripts/eval_caprl_model.sh --help

# 测试最初的 3B 基础模型。
# 测试 seed 10000..10029，输出到 outputs/caprl_eval/base_3b_seed10000_n30。
bash scripts/eval_caprl_model.sh \
    --model-dir /home/fankeqing/models/Qwen2.5-Coder-3B-Instruct \
    --output-tag base_3b \
    --seed 10000 \
    --trials 30 \
    --temperature 0.2 \
    --max-model-len 3072

# 测试 RL step 24。可直接给 global_step_24；如果还是 FSDP 分片，脚本会自动合并。
# 两组的 seed / trials / temperature 必须一致，才是公平对比。
bash scripts/eval_caprl_model.sh \
    --model-dir /home/fankeqing/data/capx/franka_robosuite_3gpu/checkpoints/capx/grpo_Qwen2.5-Coder-3B-Instruct_franka_robosuite_pick_place_code_env_1021_3gpu_offload_group_4/global_step_24 \
    --output-tag rl_step24 \
    --seed 10000 \
    --trials 30 \
    --temperature 0.2 \
    --max-model-len 3072

# 常用可选参数：
# --max-tokens 1024  --gpu 0  --gpu-memory-utilization 0.60  --port 8000
# --num-workers 1  --record-video False  --output-root outputs/caprl_eval
