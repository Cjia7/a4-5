# dpo/ — A4 偏好对齐

完整说明见 [README.md](../README.md)。

## 快速开始

```bash
cd CJQ
export MODEL_PATH=./models/qwen15_sft_with_signature
export LLAMA_FACTORY_DIR=/path/to/LlamaFactory

# 先准备 dpo/data/code_dpo_train.json（见 data/README.md）
CONFIG=dpo/configs/train_lora_orpo.yaml GPU_ID=0 bash dpo/scripts/train.sh
DPO_MODEL_PATH=./dpo/outputs/train_lora_orpo OUTPUT_DIR=./dpo/outputs/eval_demo \
  GPU_ID=0 bash dpo/scripts/eval.sh
```

训练产物写入 `dpo/outputs/`（不入库）。
