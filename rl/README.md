# Qwen1.5 Python Code RL (PPO / GRPO)

在 SFT 之后，使用 **PPO / GRPO + 可执行代码 Reward** 做强化学习对齐。Reward 由独立 HTTP 服务提供。

整体流程：

```
SFT checkpoint
    -> 准备 MBPP 训练 prompt + 测试元数据
    -> 启动 code reward server
    -> PPO / GRPO（按 configs/*.yaml）
    -> 按 save_steps 存 checkpoint
    -> 全部 checkpoint MBPP 评测
```

## 目录

| 路径 | 说明 |
|------|------|
| `configs/` | 训练 YAML（`ppo_full` / `ppo_v2` / `grpo`） |
| `scripts/prepare_rl_data.py` | 数据准备 |
| `scripts/train.sh` | 按 `METHOD` 调用对应 config 训练 |
| `scripts/train_and_eval.sh` | 训练 + 全部 checkpoint 评测 |
| `scripts/eval.sh` | 单模型 MBPP 评测 |
| `scripts/eval_all_checkpoints.sh` | 评测训练目录下全部 checkpoint |
| `scripts/start_reward_server.sh` | 启动 reward HTTP 服务 |
| `scripts/train_ppo.py` / `train_grpo.py` | 训练后端（由 config 驱动） |
| `reward/` | Reward 计算核心 |
| `archive/` | 旧版手写参数脚本与参考配置 |

## Methods

| METHOD | Config | 特点 |
|--------|--------|------|
| `ppo_full` | `configs/train_lora_ppo_full.yaml` | 10 epoch，lr=5e-6，kl=0.05，每 163 step 存盘 |
| `ppo_v2` | `configs/train_lora_ppo_v2.yaml` | 3 epoch，更强 KL / 低温采样，每 50 step 存盘 |
| `grpo` | `configs/train_lora_grpo_full.yaml` | 10 epoch，组内相对 advantage，每 163 step 存盘 |

## 快速开始

**推荐（正式训练 + 全量评测）：**

```bash
cd assignment_A
METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/train_and_eval.sh
METHOD=ppo_full GPU_ID=0 bash rl/scripts/train_and_eval.sh
METHOD=grpo GPU_ID=0 bash rl/scripts/train_and_eval.sh
```

**分步：**

```bash
# 1. 数据准备
python3 rl/scripts/prepare_rl_data.py

# 2. 训练（自动启 reward server，按 config 的 save_steps 存 checkpoint）
METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/train.sh

# 3. 评测全部 checkpoint
METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
```

仅评测（已有训练结果）：

```bash
METHOD=grpo SKIP_TRAIN=1 GPU_ID=0 bash rl/scripts/train_and_eval.sh
```

断点续训：

```bash
METHOD=ppo_v2 RESUME_FROM=rl/outputs/train_lora_ppo_v2/checkpoint-489 GPU_ID=0 bash rl/scripts/train.sh
```

直接用 config 调后端：

```bash
python3 rl/scripts/train_ppo.py --config rl/configs/train_lora_ppo_v2.yaml
python3 rl/scripts/train_grpo.py --config rl/configs/train_lora_grpo_full.yaml
```

## Reward 设计

总分范围 `[0, 1]`，默认权重：format / syntax / func_name / tests。`task_id` 存放在数据字段中，发给 reward server 时再注入标记（不进入模型可见 prompt）。

## 输出

- 训练数据：`rl/data/code_rl_train.json`
- PPO full：`rl/outputs/train_lora_ppo_full` → `rl/outputs/eval_lora_ppo_full`
- PPO v2：`rl/outputs/train_lora_ppo_v2` → `rl/outputs/eval_lora_ppo_v2`
- GRPO：`rl/outputs/train_lora_grpo_full` → `rl/outputs/eval_lora_grpo_full`
- 评测汇总：各 `eval_*/all_checkpoints_summary.jsonl`
