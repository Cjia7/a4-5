# rl/ — A4 进阶（PPO / GRPO）

完整说明见 [README.md](../README.md)。

```bash
cd CJQ
export MODEL_PATH=./models/qwen15_sft_with_signature
export MBPP_DIR=/path/to/mbpp

METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/train_and_eval.sh
METHOD=grpo   GPU_ID=0 bash rl/scripts/train_and_eval.sh
```

RL 数据由 `prepare_rl_data.py` 从 MBPP 生成（见 [data/README.md](data/README.md)）。产物在 `rl/outputs/`（不入库）。
