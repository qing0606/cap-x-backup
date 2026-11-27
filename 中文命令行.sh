# CaP-X 常用命令
# 任务启动器会按 YAML 自动启动 SAM3 (:8114)、Contact-GraspNet (:8115) 与 PyRoki (:8116)。
# 共享机器若默认端口被占用，在运行前执行 export CAPX_API_PORT_OFFSET=10，
# 三个服务会一致地改用 :8124、:8125、:8126；未设置时保持默认端口。

# ============================================================================
# 0. 基础检查
cd /home/fankeqing/projects/cap-x
nvidia-smi
tmux new -s visual
tmux attach -t visual
tmux attach -t local-4b
tmux attach -t qwen35
tmux attach -t qwen3-8
tmux attach -t qwen4
tmux attach -t gpt
tmux attach -t run
tmux attach -t rl
# ============================================================================
# 1. 模型服务端
# 1.1 Qwen 3.8 Max：代码规划代理（端口 8010）
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/secrets.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$QWEN_API_KEY" \
    --base-url "https://dashscope.aliyuncs.com/compatible-mode/v1" \
    --host 127.0.0.1 --port 8010

# 1.2 GPT-6.1 Sol：ChatAnywhere 本地代理（端口 8011）
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/chatanywhere.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$CHATANYWHERE_API_KEY" \
    --base-url "https://api.chatanywhere.tech/v1" \
    --host 127.0.0.1 --port 8011

# 1.3 Qwen4-Max：Moark 本地代理（端口 8012）
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/moark.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$MOARK_API_KEY" \
    --base-url "https://api.moark.com/v1" \
    --host 127.0.0.1 --port 8012

# 1.4 qwen3.8-max：Moark 本地代理（端口 8013）
# 与 1.3 共用 /home/fankeqing/.config/cap-x/moark.env 中的密钥。
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
source /home/fankeqing/.config/cap-x/moark.env
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
uv run --no-sync --active capx/serving/openrouter_server.py \
    --api-key "$MOARK_API_KEY" \
    --base-url "https://api.moark.com/v1" \
    --host 127.0.0.1 --port 8013

# 1.5 本地 Qwen3-VL-8B：visual 感知服务或本地 CaP 模型（端口 8000）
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

# 1.6 本地 Qwen3-VL-4B：（端口 8001）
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

# 1.7 本地 Qwen3.5-4B：一个 8004 服务同时提供感知与 SFT policy
# qwen3.5-4b-local = 训练前基础模型，供 ground_point() 语义定位使用。
# qwen3.5-4b-sft-v1 = 基础模型 + SFT LoRA，供代码决策使用。
# 先关闭原 8000 的 Qwen3-VL-8B 感知服务，再复用其释放出的 GPU 2。
# 4B 在一张空闲 3090 上运行即可，不需要 tensor parallel。
# 启动此服务并使用下方 2.4b 后，不需要启动 8000 的 Qwen3-VL-8B 感知服务。
cd /home/fankeqing/projects/cap-x
source .venv-qwen35/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
CUDA_VISIBLE_DEVICES=2 python -m vllm.entrypoints.openai.api_server \
    --model /home/fankeqing/models/Qwen3.5-4B \
    --served-model-name qwen3.5-4b-local \
    --enable-lora \
    --lora-modules qwen3.5-4b-sft-v1=/home/fankeqing/projects/cap-x/outputs/sft_runs/qwen35_4b_lora_v1/final_model \
    --host 127.0.0.1 --port 8004 \
    --dtype bfloat16 \
    --reasoning-parser qwen3 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 16384 \
    --limit-mm-per-prompt '{"image": 4}'


# ============================================================================
# 2. LIBERO 任务运行
# ============================================================================

# 每个运行任务的终端先执行一次。
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CAPX_MODEL_REQUEST_TIMEOUT_SECONDS=1000
# 仅当共享机器的 8114/8115/8116 被其他服务占用时取消下一行注释：
export CAPX_API_PORT_OFFSET=10

# ----------------------------------------------------------------------------
# 2.1 推荐主实验：Qwen 3.8 Max 规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.1 的 8010 与 1.2 的 8000 均在运行。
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
        --server-url http://127.0.0.1:8010/chat/completions \
        --temperature 0.2 \
        --max-tokens 8192 \
        --total-trials 2 --seed 0 --max-model-generations 5 \
        --debug True
done

# ----------------------------------------------------------------------------
# 2.2 GPT-6.1 Sol 规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.2 的 ChatAnywhere 代理（8011）与 1.4 的本地 Qwen3-VL（8000）均在运行。
# GPT-6.1 Sol 会接收 agentview/wrist 图与完整多轮反馈。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/spatial_0.yaml \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8011/chat/completions \
    --reasoning-effort medium \
    --max-tokens 8192 \
    --total-trials 1 --seed 0 --max-model-generations 2 \
    --output-dir ./outputs/smoke_spatial --debug True

# ----------------------------------------------------------------------------
# 2.2b Qwen4-Max：Moark 代理规划 + 本地 Qwen3-VL-8B visual 感知
# 前提：1.3 的 Moark 代理（8012）与 1.4 的本地 Qwen3-VL（8000）均在运行。
# 模型名使用 Moark 提供的原始标识；该模型会接收 agentview/wrist 图像。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=3 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/spatial_0.yaml \
    --model Qwen4-Max \
    --server-url http://127.0.0.1:8012/chat/completions \
    --temperature 0.6 \
    --max-tokens 8192 \
    --total-trials 1 --seed 0 --max-model-generations 2 \
    --output-dir ./outputs/qwen4max_smoke_spatial --debug True


# ----------------------------------------------------------------------------
# 2.3 单任务冒烟测试：确认语义感知接口与端到端流程可运行
# 前提同 2.1。max-model-generations=1，不会进入反馈修改轮。
# 将 config 替换为 drawer_goal_0.yaml / stove_goal_7.yaml 可测其他任务。
# ----------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=2 uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/pilot_qwen/drawer_goal_0.yaml \
    --model qwen3.8-max \
    --server-url http://127.0.0.1:8010/chat/completions \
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
# 2.4b 本地 Qwen3.5-4B LoRA 的 Seen smoke test（8004 同时承担感知和 policy）
# 前提：仅需启动 1.7。该 split 的专用 base 配置会将 ground_point() 请求发送至
# 8004 的 qwen3.5-4b-local；下方 policy 请求 qwen3.5-4b-sft-v1。
# 该集合含 10 个已有 >=10 条成功 SFT 轨迹的 seen 任务；下例每任务只跑第一个
# 固定评估 seed（共 10 条 episode），用于快速检查。删去 --max-seeds-per-task 1
# 即可运行全部 5 个固定 seed（共 50 条 episode）。
# 将 --cuda-visible-devices 0 替换为实际可用于 LIBERO/SAM3/GraspNet 的 GPU。
# ----------------------------------------------------------------------------
CAPX_API_PORT_OFFSET=20 bash scripts/evaluate_libero.sh \
    --model qwen3.5-4b-sft-v1 \
    --server-url http://127.0.0.1:8004/v1/chat/completions \
    --splits seen_smoke \
    --max-seeds-per-task 1 \
    --artifact-mode failure \
    --cuda-visible-devices 0 \
    --run-label qwen35_4b_sft_v1_seen_smoke \
    --max-tokens 8192 \
    --temperature 0.2 \
    --max-model-generations 3

--model qwen3.5-4b-local \

# ----------------------------------------------------------------------------
# 2.5 批量采集 LIBERO SFT 数据：GPT-6.1 Sol 作为教师模型
# 前提：1.2 的 ChatAnywhere 代理（8011）与 1.3 的本地 Qwen3-VL（8000）均在运行。
# 默认运行 batch 1 的 10 个任务；下例以连续 seed 0、1 各采集一条轨迹。
# 若要均匀指定初始状态，可将 --seed / --seeds-per-task 替换为
# --seeds 0,10,20,30,40。
# 每次重跑自动追加新的 run，不会覆盖；输出为
# outputs/sft_collections/libero_v0/<suite>/task_<id>/seed_<seed>/run_<id>/。
# ----------------------------------------------------------------------------
bash scripts/collect_libero_sft.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8011/chat/completions \
    --batch 4 \
    --seeds 0,1,10,20,30 \
    --max-model-generations 3 \
    --cuda-visible-devices 3 \
    --run-label gpt61_sft_v0 \
    --max-tokens 8192 \
    --reasoning-effort medium

bash scripts/collect_libero_sft.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8011/chat/completions \
    --tasks object_9,libero_90_13,spatial_0,spatial_1 \
    --seeds 0,1,10,20,30 \
    --max-model-generations 3 \
    --cuda-visible-devices 1 \
    --run-label gpt61_sft_v0 \
    --max-tokens 8192 \
    --reasoning-effort medium

bash scripts/collect_libero_sft.sh \
      --model Qwen4-Max \
      --server-url http://127.0.0.1:8012/chat/completions \
      --batch 4 \
      --seeds 0,1,10,20,30 \
      --max-model-generations 3 \
      --cuda-visible-devices 3 \
      --run-label qwen4max_sft_v0 \
      --max-tokens 8192 \
      --temperature 0.6

bash scripts/collect_libero_sft.sh \
    --model Qwen4-Max \
    --server-url http://127.0.0.1:8012/chat/completions \
    --tasks object_2 \
    --seeds 0,1,10,20,30 \
    --max-model-generations 3 \
    --cuda-visible-devices 3 \
    --run-label qwen4max_sft_v0 \
    --max-tokens 8192 \
    --temperature 0.6

bash scripts/collect_libero_sft.sh \
    --model qwen3.8-max \
    --server-url http://127.0.0.1:8013/chat/completions \
    --batch 1 \
    --seeds 0,1,10,20,30 \
    --max-model-generations 3 \
    --cuda-visible-devices 0 \
    --run-label qwen38max_sft_v0 \
    --max-tokens 8192 \
    --temperature 0.6
    
cd /home/fankeqing/projects/cap-x
source .venv-libero/bin/activate
python scripts/summarize_sft_collection.py
python scripts/summarize_sft_collection.py --teacher-model Qwen4-Max

# ----------------------------------------------------------------------------
# 3. LIBERO 冻结验证 / 测试
# 验证集用于比较 Base、SFT 和 RL checkpoint；默认按 YAML 中冻结的 task / seed
# 运行。结果集中保存于 outputs/evaluations/libero_v0/run_<id>/
# artifact-mode: none（日常快速）、failure（保留失败证据）、
# full（正式 Baseline / 论文分析）。评估 seed 固定在 YAML 中，不支持命令行覆盖。
# ----------------------------------------------------------------------------
bash scripts/evaluate_libero.sh \
    --model gpt-6.1-sol \
    --server-url http://127.0.0.1:8011/chat/completions \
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
    --server-url http://127.0.0.1:8011/chat/completions \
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


# codex会话失败
SESSION=~/.codex/sessions/2026/11/06/rollout-2026-11-06T18-23-37-01a1b062-a4c3-7fd1-a922-f806c5678071.jsonl
lsof "$SESSION"
ps -p 1164915 -o pid,ppid,user,tty,stat,cmd
kill 2062800
