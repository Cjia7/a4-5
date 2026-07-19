# a5/ — A5 拓展（Best-of-N / Self-Consistency / Reflexion）

完整说明见 [README.md](../README.md)。

```bash
cd CJQ
export MODEL_PATH=./models/qwen15_sft_with_signature
export MBPP_DIR=/path/to/mbpp

bash a5/scripts/eval_bon.sh
bash a5/scripts/eval_sc.sh
bash a5/scripts/eval_reflexion.sh
```

指标写入 `a5/outputs/eval_*`（不入库）。BoN 复用 `rl.reward.code_reward`。
