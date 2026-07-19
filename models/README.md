# 模型放置说明

本目录**不纳入 git**（见根目录 `.gitignore`）。训练 / 评测前请将权重下载或软链到此处。

## 必需模型

| 模型 | 本地路径 | 用途 |
|------|----------|------|
| SFT 起点（默认） | `models/qwen15_sft_with_signature` | DPO / RL / A5 的 `--model_path` |
| Qwen1.5-0.5B-Chat（可选） | `models/Qwen1.5-0.5B-Chat` | 从零加载基座时使用 |

## 下载 / 获取链接

### SFT 模型（团队 A2 产物，推荐）

- **组员仓库**：<https://github.com/chenggh-tangerian/assignmentA_cgh>
- **相对路径**：将 A2 产出的 `qwen15_sft_with_signature` 目录复制或软链到 `models/qwen15_sft_with_signature`
- 若在团队大仓旁：
  ```bash
  ln -s ../sft/outputs_cgh/qwen15_sft_with_signature models/qwen15_sft_with_signature
  ```

### 基座模型（Hugging Face）

- **Qwen1.5-0.5B-Chat**：<https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat>
  ```bash
  huggingface-cli download Qwen/Qwen1.5-0.5B-Chat --local-dir models/Qwen1.5-0.5B-Chat
  ```

## 环境变量

```bash
export MODEL_PATH=./models/qwen15_sft_with_signature
export MBPP_DIR=/path/to/mbpp
export LLAMA_FACTORY_DIR=/path/to/LlamaFactory
```

## 训练产物（对齐 checkpoint）

DPO / RL 训练输出默认写入 `dpo/outputs/`、`rl/outputs/`（已 gitignore）。评测或 A5 推理时将 `MODEL_PATH` 指向对应 checkpoint 目录即可。
