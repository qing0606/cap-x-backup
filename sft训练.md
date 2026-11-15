# CaP-X LIBERO SFT 训练说明

本文说明如何使用当前收集的 LIBERO 成功轨迹，对
`Qwen3-VL-8B-Instruct` 进行 LoRA SFT。该流程与现有 CaP-X 的数据采集、
推理和评估逻辑相互独立，不会修改原始轨迹。

## 训练目标

模型输入是 CaP-X 在真实运行时使用的多模态 prompt：

- system 指令；
- 任务描述和 API 文档；
- 初始轮的双视角图片，或反馈轮的完整历史文本与四张图片；
- assistant 目标为成功执行的 Python 代码。

训练时仅计算 assistant 代码的 loss；system、user、图像 token 和 padding
都不会参与 loss。

## 数据来源与筛选

原始数据目录：

```text
outputs/sft_collections/libero_v0/
```

导出器只接收 `sft_record.json` 中：

```json
"accepted_for_sft": true
```

的样本。每条导出样本保留 teacher、task、seed、trajectory、turn、generation
等元数据。

多轮反馈样本以轨迹中的 `all_responses.json` 为准。它已保存实际调用模型时的
完整上下文，包括历史代码、环境反馈和图片顺序；导出过程不会再次拼接这些内容。

## 1. 导出数据集

先进入项目并激活训练环境：

```bash
cd /home/fankeqing/projects/cap-x
source .venv-rl/bin/activate
```

导出当前成功轨迹：

```bash
python scripts/export_libero_sft.py --overwrite
```

输出目录：

```text
outputs/sft_datasets/libero_v0/
├── train.jsonl
├── validation.jsonl
├── images/
└── manifest.json
```

`--overwrite` 只会覆盖上述导出数据集，不会修改
`outputs/sft_collections/` 中的原始采集数据。

导出器会按 `task + seed` 分组切分 train/validation；同一初始状态的多轮轨迹、
以及重复的文本 prompt 都不会跨集合。具体数量和泄漏检查结果见：

```bash
cat outputs/sft_datasets/libero_v0/manifest.json
```

如果采集还在继续，建议在正式训练前重新导出一次，得到一个固定快照。

## 2. 预检

预检不会加载 8B 模型，也不会训练。它会使用真实的 Qwen3-VL chat template
和 processor 验证：图片顺序、16K 长度限制、padding、图像 token 以及
assistant-only loss mask。

```bash
python scripts/train_qwen3vl_sft.py \
  --config sft_configs/qwen3_vl_8b_lora_smoke.yaml \
  --preflight-only
```

预检成功后会输出 batch shape、监督 token 数量和数据集样本数。

## 3. Smoke Train

Smoke 配置使用 12 条训练样本、4 条验证样本和 2 个 step，只用于检查 loss、
checkpoint、adapter 保存和生成格式，不代表正式实验结果。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/smoke_libero_sft.sh
```

输出目录默认是：

```text
outputs/sft_runs/qwen3_vl_8b_lora_smoke/
```

训练完成后，运行目录固定为以下结构。`final_model/` 是可迁移、可供推理或未来
RL 初始化的模型包；`checkpoints/` 仅用于中断后继续 SFT。

```text
outputs/sft_runs/qwen3_vl_8b_lora_smoke/
├── final_model/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── processor/                  # 实际 processor.save_pretrained() 输出
│   └── model_manifest.json
├── checkpoints/
│   ├── checkpoint-1/
│   └── checkpoint-2/
├── training_config.yaml
├── resolved_training_config.json
├── training_metrics.json
└── smoke_generation.txt
```

Processor 的具体文件名由 `save_pretrained()` 决定；训练框架不会假定一定存在独立的
`chat_template.json`。`final_model/model_manifest.json` 记录：

- `model_package_version`；
- Base Model 来源、revision（如果本地模型没有可用 revision 则为 `null`）和
  `config.json` 哈希；
- 实际保存的 processor 文件哈希、汇总 `processor_hash` 和可获得的
  `chat_template_hash`；
- 数据集 `manifest.json` 哈希；
- Git commit、工作区是否有未提交修改、Torch/Transformers/PEFT 版本；
- 完整 LoRA 配置，以及 16K 上下文、最多四张图、消息顺序等多模态协议。

这确保模型包可脱离 LIBERO 环境加载：权威产物始终是“原始 Base Model + 原始 PEFT
Adapter + processor/ + model_manifest.json”。不要只保留未来可能生成的 merged 模型。

## 4. 配置说明

Smoke 配置位于：

```text
sft_configs/qwen3_vl_8b_lora_smoke.yaml
```

常用参数：

| 参数 | 含义 |
| --- | --- |
| `model_name_or_path` | Qwen3-VL-8B-Instruct 本地模型路径 |
| `dataset_dir` | 导出的 SFT 数据目录 |
| `output_dir` | 一个训练运行目录；其下自动创建 `final_model/` 和 `checkpoints/` |
| `max_length` | 最大上下文长度，当前为 16384 |
| `max_train_samples` | smoke 时使用的训练样本数 |
| `max_steps` | 最大训练 step 数 |
| `learning_rate` | LoRA 学习率 |
| `lora_r` / `lora_alpha` | LoRA 容量参数 |
| `resume_from_checkpoint` | Trainer checkpoint 恢复路径 |
| `wandb_project` | 设置后启用 W&B 记录 |

正式训练前，请复制 smoke YAML 为新配置文件，调整输出路径、训练样本数、训练
epoch/step 和 batch size；保留 `max_length: 16384`。训练器遇到超过 16K 的样本会
直接报错，不会静默截断 CaP 上下文。

## 5. 恢复训练和迁移服务器

恢复训练时，在 YAML 中设置：

```yaml
resume_from_checkpoint: /path/to/run/checkpoints/checkpoint-xxx
```

注意 `final_model/` 不能用于 SFT 续训，因为它不保存 optimizer、scheduler 与随机数状态；
它用于独立加载 adapter 或作为未来 RL 的初始化模型。训练 checkpoint 才用于续训。

训练结束或迁移服务器后，可先进行不加载 8B 权重的模型包完整性检查：

```bash
python scripts/verify_sft_adapter.py \
  --final-model-dir outputs/sft_runs/qwen3_vl_8b_lora_smoke/final_model \
  --base-model-path /path/to/Qwen3-VL-8B-Instruct
```

该检查校验 adapter 权重存在、Base Model `config.json`、以及实际保存的 processor 文件
是否与 manifest 一致。它不启动训练，也不依赖 LIBERO。

迁移到另一台服务器时，需要复制或重新导出数据集，并修改 YAML 中的：

```yaml
model_name_or_path: /path/to/Qwen3-VL-8B-Instruct
dataset_dir: /path/to/libero_v0
output_dir: /path/to/sft_output
```

该训练框架只依赖 Transformers 与 PEFT；当前不需要 DeepSpeed、TRL 或
bitsandbytes。

## 注意事项

- 当前数据量较小，建议先完成 Smoke Train，再逐步扩大数据和训练步数。
- 当前默认冻结视觉编码器，只用 LoRA 调整语言模型的 attention 和 MLP 投影，
  以降低小数据过拟合风险。
- 训练完成后应使用既有冻结 LIBERO split 做 Base 与 SFT 对比；不要在训练 seed
  上报告最终泛化结果。
- 如果运行环境没有可用 CUDA，预检可以运行，但 8B LoRA 训练不会启动。
