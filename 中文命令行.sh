# CaP-X 常用命令
# 任务启动器会按 YAML 自动启动 SAM3 (:8114)、Contact-GraspNet (:8115) 与 PyRoki (:8116)。

# ============================================================================
# 0. 基础检查
cd /home/fankeqing/projects/cap-x
nvidia-smi
tmux new -s visual
tmux attach -t visual
tmux attach -t local-4b
tmux attach -t qwen3-8
tmux attach -t gpt
tmux attach -t run
tmux attach -t run2

# ============================================================================
# 1. 模型服务端
# 1.1 Qwen 3.8 Max：代码规划代理（端口 8110）
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/secrets.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$QWEN_API_KEY" \
    --base-url "https://dashscope.aliyuncs.com/compatible-mode/v1" \
    --host 127.0.0.1 --port 8110

# 1.2 GPT-6.1 Sol：ChatAnywhere 本地代理（端口 8111）
# 独立于 Qwen 3.8 Max 的 8110；密钥只保存在项目外的私有环境文件中。
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/chatanywhere.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$CHATANYWHERE_API_KEY" \
    --base-url "https://api.chatanywhere.tech/v1" \
    --host 127.0.0.1 --port 8111

# 1.3 Qwen3.6-Plus：Moark 本地代理（端口 8112）
# 密钥存放在项目外的私有文件 /home/fankeqing/.config/cap-x/moark.env：
#   MOARK_API_KEY=...
# 首次配置时请手动创建该文件，并执行：
#   chmod 600 /home/fankeqing/.config/cap-x/moark.env
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/moark.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$MOARK_API_KEY" \
    --base-url "https://api.moark.com/v1" \
    --host 127.0.0.1 --port 8112

# 1.4 本地 Qwen3-VL-8B：visual 感知服务或本地 CaP 模型（端口 8000）
# 推荐：GPU 0 用于该模型，GPU 3 用于 LIBERO / SAM3 / GraspNet。
cd /home/fankeqing/projects/cap-x
source .venv-qwen3vl/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export VLLM_USE_FLASHINFER_SAMPLER=0
CUDA_VISIBLE_DEVICES=2 vllm serve \
    /home/fankeqing/models/Qwen3-VL-8B-Instruct \
    --served-model-name qwen3-vl-8b-local \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --max-num-seqs 1 \
    --limit-mm-per-prompt '{"image": 4}'

# 1.5 本地 Qwen3-VL-4B：（端口 8001）
cd /home/fankeqing/projects/cap-x
source .venv-qwen3vl/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export VLLM_USE_FLASHINFER_SAMPLER=0
CUDA_VISIBLE_DEVICES=0 vllm serve \
    /home/fankeqing/models/Qwen3-VL-4B-Instruct \
    --served-model-name qwen3-vl-4b-local \
    --host 127.0.0.1 --port 8001 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 32768 \
    --max-num-seqs 1 \
    --limit-mm-per-prompt '{"image": 4}'

# 1.6 可选：单独启动 SAM3 服务（端口 8114）
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/serving/launch_sam3_server.py \
    --checkpoint-path /home/fankeqing/models/sam3/sam3.pt \
    --device cuda \
    --host 127.0.0.1 --port 8114

# ============================================================================
# 2. LIBERO 任务运行
# ============================================================================

# 每个运行任务的终端先执行一次。
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CAPX_MODEL_REQUEST_TIMEOUT_SECONDS=1000

# ----------------------------------------------------------------------------
# 2.1 推荐主实验：Qwen 3.8 Max 规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.1 的 8110 与 1.2 的 8000 均在运行。
# 3 个任务 × 每任务 2 trials × 最多 5 次完整程序生成。
# 不传 --output-dir 时，输出按模型与任务自动归档到 outputs/ 下。
# ----------------------------------------------------------------------------
for config in \
    env_configs/libero/pilot_qwen/spatial_0.yaml \
    env_configs/libero/pilot_qwen/drawer_goal_0.yaml \
    env_configs/libero/pilot_qwen/stove_goal_7.yaml
do
    CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
        --config-path "$config" \
        --model qwen3.8-max \
        --server-url http://127.0.0.1:8110/chat/completions \
        --temperature 0.2 \
        --max-tokens 8192 \
        --total-trials 2 --seed 0 --max-model-generations 5 \
        --debug True
done

# ----------------------------------------------------------------------------
# 2.2 GPT-6.1 Sol 规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.2 的 ChatAnywhere 代理（8111）与 1.4 的本地 Qwen3-VL（8000）均在运行。
# GPT-6.1 Sol 会接收 agentview/wrist 图与完整多轮反馈。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/spatial_0.yaml \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8111/chat/completions \
    --reasoning-effort medium \
    --max-tokens 8192 \
    --total-trials 1 --seed 0 --max-model-generations 2 \
    --output-dir ./outputs/smoke_spatial --debug True

# ----------------------------------------------------------------------------
# 2.2b Qwen3.6-Plus：Moark 代理规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.3 的 Moark 代理（8112）与 1.4 的本地 Qwen3-VL（8000）均在运行。
# 模型名使用 Moark 提供的原始标识；该模型会接收 agentview/wrist 图像。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/spatial_0.yaml \
    --model Qwen3.6-Plus \
    --server-url http://127.0.0.1:8112/chat/completions \
    --temperature 0.6 \
    --max-tokens 8192 \
    --total-trials 1 --seed 0 --max-model-generations 2 \
    --output-dir ./outputs/qwen36plus_smoke_spatial --debug True


# ----------------------------------------------------------------------------
# 2.3 单任务冒烟测试：确认语义感知接口与端到端流程可运行
# 前提同 2.1。max-model-generations=1，不会进入反馈修改轮。
# 将 config 替换为 drawer_goal_0.yaml / stove_goal_7.yaml 可测其他任务。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=2 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/drawer_goal_0.yaml \
    --model qwen3.8-max \
    --server-url http://127.0.0.1:8110/chat/completions \
    --temperature 0.2 \
    --max-tokens 8192 \
    --total-trials 1 --seed 0 --max-model-generations 2 \
    --output-dir ./outputs/semantic_smoke_drawer  --debug True

# ----------------------------------------------------------------------------
# 2.4 本地 Qwen3-VL-8B 作为 CaP 规划模型
# 前提：仅需 1.3 的 8000 服务；它同时承担 visual 感知与代码规划请求。
# ----------------------------------------------------------------------------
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

# ----------------------------------------------------------------------------
# 2.5 批量采集 LIBERO SFT 数据：GPT-6.1 Sol 作为教师模型
# 前提：1.2 的 ChatAnywhere 代理（8111）与 1.3 的本地 Qwen3-VL（8000）均在运行。
# 默认运行 batch 1 的 10 个任务；下例以连续 seed 0、1 各采集一条轨迹。
# 若要均匀指定初始状态，可将 --seed / --seeds-per-task 替换为
# --seeds 0,10,20,30,40。
# 每次重跑自动追加新的 run，不会覆盖；输出为
# outputs/sft_collections/libero_v0/<suite>/task_<id>/seed_<seed>/run_<id>/。
# ----------------------------------------------------------------------------
bash scripts/collect_libero_sft.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8111/chat/completions \
    --batch 3 \
    --seeds 0,1,10,20,30 \
    --max-model-generations 3 \
    --cuda-visible-devices 3 \
    --run-label gpt61_sft_v0 \
    --max-tokens 8192 \
    --reasoning-effort medium

# ----------------------------------------------------------------------------
# 3. LIBERO 冻结验证 / 测试
# 验证集用于比较 Base、SFT 和 RL checkpoint；默认按 YAML 中冻结的 task / seed
# 运行。结果集中保存于 outputs/evaluations/libero_v0/run_<id>/，不会写入 SFT
# collection 目录。artifact-mode: none（日常快速）、failure（保留失败证据）、
# full（正式 Baseline / 论文分析）。评估 seed 固定在 YAML 中，不支持命令行覆盖。
# ----------------------------------------------------------------------------
bash scripts/evaluate_libero.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8111/chat/completions \
    --splits seen_val,unseen_val \
    --artifact-mode failure \
    --cuda-visible-devices 3 \
    --run-label gpt61_val \
    --max-tokens 8192 \
    --reasoning-effort medium \
    --max-model-generations 3

# 最终测试：只在模型、checkpoint、prompt 与训练设置冻结后运行。
bash scripts/evaluate_libero.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8111/chat/completions \
    --splits seen_test,unseen_test \
    --max-seeds-per-task 5 \
    --artifact-mode full \
    --cuda-visible-devices 3 \
    --run-label gpt61_test \
    --max-tokens 8192 \
    --reasoning-effort medium \
    --max-model-generations 3

bash scripts/evaluate_libero.sh \
    --model qwen3-vl-8b-local \
    --server-url http://127.0.0.1:8000/v1/chat/completions \
    --splits seen_test,unseen_test \
    --max-seeds-per-task 5 \
    --artifact-mode none \
    --cuda-visible-devices 3 \
    --run-label qwen8b_test \
    --max-tokens 8192 \
    --reasoning-effort medium \
    --max-model-generations 3

bash scripts/evaluate_libero.sh \
    --model qwen3-vl-4b-local \
    --server-url http://127.0.0.1:8001/v1/chat/completions \
    --splits seen_test,unseen_test \
    --max-seeds-per-task 5 \
    --artifact-mode none \
    --cuda-visible-devices 3 \
    --run-label qwen4b_test \
    --max-tokens 8192 \
    --reasoning-effort medium \
    --max-model-generations 3
