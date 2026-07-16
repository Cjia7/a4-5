# Archived DPO scripts

专项/一次性流水线入口（指定步数、顺序连跑、SimPO 专用 wrapper 等）。

当前主入口在上一层 `dpo/scripts/`：

- 训练 / 评测：`train.sh`、`eval.sh`、`train_method_full.sh`、`eval.sh`
- 全 checkpoint：`eval_all_checkpoints_method_full.sh`、`train_and_eval_method_full.sh`
- 评测裁剪：`eval_and_prune_checkpoints.sh`、`train_and_eval_method_prune.sh`

本目录脚本仍可用，例如：

```bash
GPU_ID=0 bash dpo/scripts/archive/run_dpo_full_400.sh
```
