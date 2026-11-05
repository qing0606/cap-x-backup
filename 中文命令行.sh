# robosuite运行环境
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

# ---- 终端 2：运行 3 类交互 Qwen Pilot----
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
        --total-trials 2 --seed 0 --max-model-generations 5 \
        --debug True
done

#  测试选点
.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/spatial_0/trial_00/turn_00/input_initial_agentview.png \
    --task "Place the black bowl that is between the plate and the ramekin on the plate."

.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/drawer_goal_0/trial_00/turn_00/input_initial_agentview.png \
    --task "Open the middle drawer of the cabinet."

.venv-libero/bin/python scripts/probe_qwen_point_prompt_variants.py \
    --image outputs/qwen3.8-max/stove_goal_7/trial_00/turn_00/input_initial_agentview.png \
    --task "Turn on the stove."

# ---- 终端 1：启动本地 Qwen3-VL-4B 服务（保持该终端运行）----
# 使用物理 GPU 0；模型服务仅监听本机的 8000 端口。
cd /home/fankeqing/projects/cap-x
source .venv-qwen3vl/bin/activate
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
# FlashInfer 会即时编译 CUDA kernel；不要使用系统里过旧的 /usr/bin/nvcc (CUDA 10.1)。
export CUDA_HOME="/home/fankeqing/projects/cap-x/.venv-qwen3vl/lib/python3.12/site-packages/nvidia/cu13"
export CUDA_PATH="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# 当前 FlashInfer 的 CUDA 13.4 编译器与 Torch 随包的 CUDA 13.0 头文件不匹配。
# 对单请求 CaP-X，使用原生 sampler 的性能损失很小，并可避免该 JIT 编译路径。
export VLLM_USE_FLASHINFER_SAMPLER=0
CUDA_VISIBLE_DEVICES=0 vllm serve \
    /home/fankeqing/models/Qwen3-VL-4B-Instruct \
    --served-model-name qwen3-vl-4b-local \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 32768 \
    --max-num-seqs 1 \
    --limit-mm-per-prompt '{"image": 4}'

# ---- 终端 2：运行三个任务（每任务 2 个 seed，最多 5 次生成）----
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
    CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
        --config-path "$config" \
        --model qwen3-vl-4b-local \
        --server-url http://127.0.0.1:8000/v1/chat/completions \
        --temperature 0.2 \
        --max-tokens 8192 \
        --total-trials 2 --seed 0 --max-model-generations 5 \
        --debug True
done

# ---- 终端 1：启动本地 Qwen3-VL-8B 服务（保持该终端运行）----
cd /home/fankeqing/projects/cap-x
source .venv-qwen3vl/bin/activate
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
# 避开这台机器上 FlashInfer 的 CUDA JIT 兼容问题
export VLLM_USE_FLASHINFER_SAMPLER=0
CUDA_VISIBLE_DEVICES=0 vllm serve \
    /home/fankeqing/models/Qwen3-VL-8B-Instruct \
    --served-model-name qwen3-vl-8b-local \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --max-num-seqs 1 \
    --limit-mm-per-prompt '{"image": 4}'

# ---- 终端 2：运行三个任务（每任务 2 个 seed，最多 5 次生成）----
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
    CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
        --config-path "$config" \
        --model qwen3-vl-8b-local \
        --server-url http://127.0.0.1:8000/v1/chat/completions \
        --temperature 0.2 \
        --max-tokens 8192 \
        --total-trials 2 --seed 0 --max-model-generations 5 \
        --debug True
done