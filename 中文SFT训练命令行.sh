# CaP-X SFT 常用命令

# ============================================================================
# 1. 导出当前 accepted_for_sft: true 的 SFT 数据集
# ============================================================================
# 只读取 outputs/sft_collections/ 中 accepted_for_sft: true 的样本；
# 导出器保留 teacher/task/seed/trajectory/turn 元数据，并按 task + seed 切分。
cd /home/fankeqing/projects/cap-x
source .venv-rl/bin/activate
python scripts/export_libero_sft.py --overwrite
cat outputs/sft_datasets/libero_v0/manifest.json

# ============================================================================
# 3. Qwen3.5-4B LoRA：预检、Smoke Train 与正式首轮训练
# ============================================================================
cd /home/fankeqing/projects/cap-x
source .venv-qwen35/bin/activate

# 正式训练前只检查模型、数据和多模态 batch，不占用 GPU。
python scripts/train_qwen35_sft.py \
    --config sft_configs/qwen35_4b_lora_v1.yaml \
    --preflight-only

# 正式首轮：5 epoch，约 230 个 optimizer steps；每 25 步验证、保存。
# 训练使用本地 Qwen3.5-4B，不需要启动 vLLM、LIBERO 或 CaP-X 推理服务。
CUDA_VISIBLE_DEVICES=2 python scripts/train_qwen35_sft.py \
    --config sft_configs/qwen35_4b_lora_v1.yaml

# 若训练意外中断，从最近的训练 checkpoint 继续（示例）。
# 在 YAML 中填写：
# resume_from_checkpoint: outputs/sft_runs/qwen35_4b_lora_v1/checkpoints/checkpoint-150

# 已验证的最小链路；不要与正式训练共用同一 output_dir。
CUDA_VISIBLE_DEVICES=2 bash scripts/smoke_qwen35_sft.sh

# 校验最终 LoRA Adapter 包及其 Base Model / Processor / Chat Template manifest。
python scripts/verify_sft_adapter.py \
    --final-model-dir outputs/sft_runs/qwen35_4b_lora_smoke/final_model \
    --base-model-path /home/fankeqing/models/Qwen3.5-4B
