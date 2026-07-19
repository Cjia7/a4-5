# DPO 训练数据

本目录**不包含实际训练 JSON**（体积过大，不入库）。请按下列方式准备后再运行 `dpo/scripts/train.sh`。

## 必需文件

| 文件 | 说明 |
|------|------|
| `code_dpo_train.json` | 偏好对（instruction / input / chosen / rejected） |
| `code_dpo_test.json` | 可选，验证集 |
| `code_kto_train.json` | KTO 训练（运行 `prepare_kto_data.py` 生成） |
| `dataset_info.json` | LLaMA-Factory 数据集注册（**已入库**） |

## 获取方式

### 1. 团队 A3 偏好数据（推荐）

从组员 A3 仓库获取 `code_dpo_train.json`：

- 仓库：<https://github.com/Cjia7/a1.git>
- 将产物复制到本目录，文件名保持 `code_dpo_train.json`

若你在团队大仓旁开发，也可软链：

```bash
ln -s ../../A3_20235827_YangYufan/outputs/acceptance_taskbook_200_v3/code_dpo_train.json dpo/data/code_dpo_train.json
```

### 2. KTO 数据

在已有 `code_dpo_train.json` 后：

```bash
python dpo/scripts/prepare_kto_data.py \
  --dpo_input dpo/data/code_dpo_train.json \
  --output dpo/data/code_kto_train.json
```

### 3. 格式说明

与 LLaMA-Factory ranking 格式一致，字段映射见 `dataset_info.json`。
