# 个人模块 README

**负责人**：陈家琪（学号 20235781）  
**模块**：A4 DPO 对齐训练（含 RL 进阶）+ A5 推理增强拓展（Best-of-N / Self-Consistency / Reflexion）  
**仓库**：<https://github.com/Cjia7/a4-5>  
**说明**：本仓库**仅含代码与脚本**，不含模型权重、训练数据与实验结果；所需资源见下文链接。

---

## 1. 模块概述

A4 在 SFT 模型上使用偏好数据做 DPO 及变体（SimPO / ORPO / KTO），并进阶实现 PPO / PPOv2 / GRPO。A5 通过 Best-of-N、Self-Consistency、Reflexion 提升 MBPP 表现。

```text
输入：SFT 模型 + 偏好数据 / MBPP（需自行下载）
处理：偏好训练或 RL；或推理阶段多策略选优
输出：对齐 checkpoint + MBPP metrics（本地 outputs/，不入库）
```

---

## 2. 环境、模型与数据依赖

> **重要**：模型、数据、实验结果均不在 git 中，请按对应文件夹中readme的链接获取。

### 2.1 运行环境

| 项目 | 要求 |
|---|---|
| Python | 3.11+ |
| 依赖 | PyTorch、transformers、datasets、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、peft |
| GPU | 训练 / 全量评测需要 |

### 2.2 模型

| 模型 | 获取链接 | 本地路径 |
|---|---|---|
| SFT 起点（默认） | [A2 仓库](https://github.com/chenggh-tangerian/assignmentA_cgh) | `models/qwen15_sft_with_signature` |
| Qwen1.5-0.5B-Chat | [Hugging Face](https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat) | `models/Qwen1.5-0.5B-Chat` |

```bash
huggingface-cli download Qwen/Qwen1.5-0.5B-Chat --local-dir models/Qwen1.5-0.5B-Chat
ln -s ../sft/outputs_cgh/qwen15_sft_with_signature models/qwen15_sft_with_signature

export MODEL_PATH=./models/qwen15_sft_with_signature
export LLAMA_FACTORY_DIR=/path/to/LlamaFactory
export MBPP_DIR=/path/to/mbpp
```

详见 [`models/README.md`](models/README.md)。

### 2.3 数据集

| 数据 | 获取链接 | 本地路径 |
|---|---|---|
| 偏好训练数据 | [A3 仓库](https://github.com/kadabai1018/shixun_01) | `dpo/data/code_dpo_train.json` |
| KTO 数据 | `python dpo/scripts/prepare_kto_data.py` | `dpo/data/code_kto_train.json` |
| RL 数据 | `python rl/scripts/prepare_rl_data.py` | `rl/data/code_rl_*.json` |
| MBPP | [google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp) | `$MBPP_DIR` |

详见 [`dpo/data/README.md`](dpo/data/README.md)、[`rl/data/README.md`](rl/data/README.md)。

### 2.4 安装

```bash
cd CJQ
conda create -n cjq python=3.11 -y && conda activate cjq
git clone https://github.com/hiyouga/LLaMA-Factory.git
pip install -e ./LlamaFactory
pip install torch transformers datasets accelerate peft bitsandbytes pyyaml
```

---

## 3. 文件结构

```text
CJQ/
├── models/          # 权重占位（见 models/README.md）
├── dpo/             # configs + scripts + data/dataset_info.json
├── rl/              # configs + reward + scripts
├── a5/              # BoN / SC / Reflexion
└── comp/            # Dashboard 前端 + analyze 脚本
```

**运行时生成（gitignore）**：`*/outputs/`、`comp/**/*.json`、`docs/figures/`。

---

## 4. 快速开始

```bash
# DPO
CONFIG=dpo/configs/train_lora_orpo.yaml GPU_ID=0 bash dpo/scripts/train.sh
DPO_MODEL_PATH=./dpo/outputs/train_lora_orpo GPU_ID=0 bash dpo/scripts/eval.sh

# RL
METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/train_and_eval.sh

# A5
bash a5/scripts/eval_bon.sh
bash a5/scripts/eval_sc.sh

# Dashboard（需先完成训练并运行 analyze 脚本）
python comp/all/all/analyze_all_models.py
cd comp && python -m http.server 8082
```

---

## 5. 团队集成

| 上游 | 链接 |
|---|---|
| A2 SFT | <https://github.com/chenggh-tangerian/assignmentA_cgh> |
| A3 偏好 | <https://github.com/kadabai1018/shixun_01> |
| MBPP | <https://github.com/google-research/google-research/tree/master/mbpp> |

---

## 6. 环境变量

| 变量 | 默认 |
|------|------|
| `MODEL_PATH` | `./models/qwen15_sft_with_signature` |
| `MBPP_DIR` | `./mbpp` |
| `LLAMA_FACTORY_DIR` | `./LlamaFactory` |
| `GPU_ID` | `0` |
| `METHOD` | `ppo_v2` / `grpo` |
| `CONFIG` | 见 `dpo/configs/` |
