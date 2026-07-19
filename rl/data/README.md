# RL 训练数据

本目录**不包含** `code_rl_train.json` 等运行时数据。`dataset_info.json`（LLaMA-Factory 注册）已入库。

## 自动生成（推荐）

在已设置 `MBPP_DIR` 的前提下，`rl/scripts/train.sh` 会在缺少数据时自动调用：

```bash
export MBPP_DIR=/path/to/mbpp   # 见根 README「MBPP 数据集」
python rl/scripts/prepare_rl_data.py
```

生成文件：

| 文件 | 说明 |
|------|------|
| `code_rl_train.json` | PPO / GRPO 训练 prompt |
| `code_rl_meta.json` | task_id → 测试用例元数据（Reward Server 依赖） |
| `code_rl_statistics.json` | 可选统计 |

## MBPP 来源

见仓库根 [README.md](../../README.md) 第 2.3 节。
