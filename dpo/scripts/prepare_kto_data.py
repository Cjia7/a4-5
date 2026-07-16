#!/usr/bin/env python3
"""将成对 DPO 数据转换为 LLaMA-Factory 所需的非成对 KTO 格式。

KTO（Kahneman-Tversky Optimization）与 DPO 的核心差异：
  - DPO：每条样本是 (prompt, chosen, rejected) 三元组，成对对比。
  - KTO：每条样本是 (prompt, completion, label)，无成对关系；
         label=True 表示「期望」回复，label=False 表示「不期望」回复。

转换规则：DPO 的一行 (instruction, chosen, rejected) 拆成两行 KTO：
  - chosen   -> output=chosen,   label=True  （desirable）
  - rejected -> output=rejected, label=False （undesirable）

用法示例：

  # 从已有 DPO JSON 转换（最常用）
  python dpo/scripts/prepare_kto_data.py \\
    --dpo_input dpo/data/code_dpo_train.json \\
    --output_dir dpo/data

  # 直接从 parquet 构建（过滤逻辑与 prepare_dpo_data_enhanced.py 一致）
  python dpo/scripts/prepare_kto_data.py \\
    --source_dir py-dpo-v0.1 \\
    --output_dir dpo/data
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 路径与文件名常量
# ---------------------------------------------------------------------------
# 本脚本位于 dpo/scripts/，向上两级到仓库根目录 assignment_A/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DPO_INPUT = PROJECT_ROOT / "dpo" / "data" / "code_dpo_train.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dpo" / "data"
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "py-dpo-v0.1"

# LLaMA-Factory 中注册的数据集文件名 / 数据集键名（须与 dataset_info.json 一致）
KTO_TRAIN_FILE = "code_kto_train.json"
KTO_DATASET_NAME = "code_kto_train"


def save_json(path: Path, data: Any) -> None:
    """将 data 以 UTF-8、缩进 2 的 JSON 写入 path；必要时创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_json(path: Path) -> Any:
    """从 path 读取并解析 JSON。"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(value: Any) -> str:
    """将任意字段值规范为 strip 后的字符串；None 视为空串。"""
    if value is None:
        return ""
    return str(value).strip()


def dpo_row_to_kto_rows(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    """把一条 DPO 样本拆成两条 KTO 样本。

    期望 DPO 行字段：instruction / input / chosen / rejected。
    - instruction、chosen、rejected 任一为空则返回 None（调用方计入 skipped）。
    - input 允许为空（多数 code 任务会把完整题干放在 instruction 里）。

    返回两条均为 LLaMA-Factory KTO 列结构：
      instruction, input, output, label(bool)
    """
    instruction = clean_text(row.get("instruction"))
    input_text = clean_text(row.get("input"))
    chosen = clean_text(row.get("chosen"))
    rejected = clean_text(row.get("rejected"))

    # 缺关键字段无法构造有效 KTO 行
    if not instruction or not chosen or not rejected:
        return None

    # 两条 KTO 共享同一 prompt（instruction + input），仅 output / label 不同
    base = {"instruction": instruction, "input": input_text}
    return [
        {**base, "output": chosen, "label": True},
        {**base, "output": rejected, "label": False},
    ]


def convert_dpo_rows(dpo_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """批量将 DPO 列表转为 KTO 列表。

    Returns:
        kto_rows: 展开后的 KTO 行（理想情况下约为 2 * 有效 DPO 行数）。
        skipped: 因缺字段而跳过的 DPO 行数（每跳过 1 行，少生成 2 条 KTO）。
    """
    kto_rows: list[dict[str, Any]] = []
    skipped = 0
    for row in dpo_rows:
        converted = dpo_row_to_kto_rows(row)
        if converted is None:
            skipped += 1
            continue
        kto_rows.extend(converted)
    return kto_rows, skipped


def deduplicate_kto_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 (instruction, input, output, label) 去重，保留首次出现。

    说明：同一 prompt 下 chosen 与 rejected 是两条独立记录，key 含 label，
    因此不会把 desirable / undesirable 互相合并掉。
    """
    seen: set[tuple[str, str, str, bool]] = set()
    unique_rows: list[dict[str, Any]] = []
    for row in rows:
        key = (
            clean_text(row.get("instruction")),
            clean_text(row.get("input")),
            clean_text(row.get("output")),
            bool(row.get("label")),
        )
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(row)
    return unique_rows


def build_kto_dataset_info() -> dict[str, Any]:
    """构造 LLaMA-Factory dataset_info.json 中单个数据集条目。

    columns 把本地 JSON 字段名映射到框架内部的 KTO 语义列：
      prompt   <- instruction
      query    <- input
      response <- output
      kto_tag  <- label   （True/False，期望 / 不期望）
    """
    return {
        "file_name": KTO_TRAIN_FILE,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
            "kto_tag": "label",
        },
    }


def merge_dataset_info(output_dir: Path) -> None:
    """把 KTO 数据集注册信息合并进 output_dir/dataset_info.json。

    若文件已存在则只更新/覆盖键 KTO_DATASET_NAME，保留其他数据集条目
    （例如同目录下的 DPO / ORPO 注册项）。
    """
    registry_path = output_dir / "dataset_info.json"
    registry: dict[str, Any] = {}
    if registry_path.exists():
        registry = load_json(registry_path)

    registry[KTO_DATASET_NAME] = build_kto_dataset_info()
    save_json(registry_path, registry)


def build_statistics(
    dpo_rows: int,
    kto_rows: list[dict[str, Any]],
    skipped_dpo_rows: int,
    dedup_removed: int,
    source: str,
) -> dict[str, Any]:
    """汇总转换过程指标，便于排查数据泄漏、过滤过严、正负比例失衡等问题。

    expansion_ratio ≈ kto 行数 / 原始 DPO 行数；理想约 2.0，
    小于 2 说明有跳过或去重。
    """
    desirable = sum(1 for row in kto_rows if row.get("label") is True)
    undesirable = len(kto_rows) - desirable
    avg_output_len = (
        sum(len(clean_text(row.get("output"))) for row in kto_rows) / len(kto_rows)
        if kto_rows
        else 0.0
    )
    return {
        "source": source,
        "dpo_rows_input": dpo_rows,
        "dpo_rows_skipped": skipped_dpo_rows,
        "kto_rows_output": len(kto_rows),
        "kto_desirable_rows": desirable,
        "kto_undesirable_rows": undesirable,
        "dedup_removed_rows": dedup_removed,
        "expansion_ratio": round(len(kto_rows) / dpo_rows, 4) if dpo_rows else 0.0,
        "avg_output_len": round(avg_output_len, 2),
    }


def convert_from_dpo_json(dpo_input: Path) -> tuple[list[dict[str, Any]], int, str]:
    """从已有 DPO JSON（list[dict]）直接展开为 KTO。

    Returns:
        (kto_rows, skipped_dpo_count, source_path_str)
    """
    if not dpo_input.exists():
        raise FileNotFoundError(f"DPO input not found: {dpo_input}")
    dpo_rows = load_json(dpo_input)
    if not isinstance(dpo_rows, list):
        raise ValueError(f"Expected a JSON list in {dpo_input}")
    kto_rows, skipped = convert_dpo_rows(dpo_rows)
    return kto_rows, skipped, str(dpo_input)


def convert_from_parquet(
    source_dir: Path,
    test_size: int,
    train_ratio: float,
    seed: int,
    max_train_samples: int,
    func_name_mode: str,
) -> tuple[list[dict[str, Any]], int, str]:
    """复用 prepare_dpo_data_enhanced 的 parquet → DPO 流水线，再展开为 KTO。

    流程概要：
      1. 扫描 source_dir 下 parquet，读入原始行；
      2. 打乱后按 train_ratio 或 test_size 切出训练集；
      3. 可选限制 max_train_samples；
      4. 按 func_name_mode 选择不同的 DPO 行转换 + 过滤策略；
      5. DPO 去重后再调用 convert_dpo_rows 得到 KTO。

    func_name_mode 与 DPO 增强脚本对齐：
      - add_signature : 增强模板，在 prompt 中补充函数签名信息；
      - strict_filter : 默认模板 + 语法/重复/失败过滤，并严格过滤函数名不一致样本；
      - none / prefer_match 等：走默认 convert_train_row（带基础质量过滤）。
    """
    # 把同目录脚本加入 path，以便 import prepare_dpo_data_enhanced
    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))

    try:
        import prepare_dpo_data_enhanced as dpo_prep
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import prepare_dpo_data_enhanced.py for parquet conversion."
        ) from exc

    # ---- 读取全部 parquet ----
    parquet_files = dpo_prep.find_parquet_files(source_dir)
    raw_rows: list[dict[str, Any]] = []
    for parquet_file in parquet_files:
        raw_rows.extend(dpo_prep.read_parquet(parquet_file))

    # ---- 划分训练子集（与 DPO 准备脚本同一语义）----
    rng = random.Random(seed)
    shuffled_rows = raw_rows[:]
    rng.shuffle(shuffled_rows)

    if train_ratio > 0:
        # 按比例切分：前 train_ratio 作为训练
        if not 0 < train_ratio < 1:
            raise ValueError("--train_ratio must be between 0 and 1")
        train_size = int(len(shuffled_rows) * train_ratio)
        raw_train_rows = shuffled_rows[:train_size]
    else:
        # 默认：丢掉前 test_size 条当作 hold-out，其余作训练
        raw_train_rows = shuffled_rows[test_size:]

    if max_train_samples > 0:
        raw_train_rows = raw_train_rows[:max_train_samples]

    # ---- 选择 DPO 行级转换函数 ----
    if func_name_mode == "add_signature":
        convert_fn = lambda row: dpo_prep.convert_with_function_name_enhancement(
            row, dpo_prep.ENHANCED_PROMPT_TEMPLATE, enhance_mode=func_name_mode
        )
    elif func_name_mode == "strict_filter":

        def convert_fn(row):
            # 先做标准质量过滤，再按函数名一致性硬过滤
            base_result = dpo_prep.convert_train_row(
                row,
                dpo_prep.DEFAULT_PROMPT_TEMPLATE,
                apply_syntax_filter=True,
                apply_repetition_filter=True,
                apply_failure_filter=True,
            )
            if base_result is None:
                return None
            # function_name_consistency_filter 返回 True 表示「不一致应丢弃」
            if dpo_prep.function_name_consistency_filter(
                base_result["instruction"],
                base_result["chosen"],
                base_result["rejected"],
                mode="strict",
            ):
                return None
            return base_result

    else:
        # none / prefer_match：走默认转换（prefer_match 在 enhanced 路径中才有不同语义）
        convert_fn = lambda row: dpo_prep.convert_train_row(
            row,
            dpo_prep.DEFAULT_PROMPT_TEMPLATE,
            apply_syntax_filter=True,
            apply_repetition_filter=True,
            apply_failure_filter=True,
        )

    # 过滤掉转换失败（None）的行，再对 DPO 三元组去重
    dpo_rows = dpo_prep.deduplicate(
        [row for row in (convert_fn(raw) for raw in raw_train_rows) if row is not None]
    )
    if not dpo_rows:
        raise RuntimeError("No valid DPO rows were converted from parquet.")

    kto_rows, skipped = convert_dpo_rows(dpo_rows)
    return kto_rows, skipped, f"parquet:{source_dir}"


def main() -> None:
    """CLI 入口：解析参数 → 转换 → 去重 → 写 JSON / 注册表 / 统计与预览。"""
    parser = argparse.ArgumentParser(description="Convert DPO pairwise data to KTO unpaired data")
    parser.add_argument(
        "--dpo_input",
        type=Path,
        default=DEFAULT_DPO_INPUT,
        help="Path to code_dpo_train.json (default: dpo/data/code_dpo_train.json)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write code_kto_train.json and update dataset_info.json",
    )
    parser.add_argument(
        "--from_parquet",
        action="store_true",
        help="Convert directly from parquet instead of existing DPO JSON",
    )
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--test_size", type=int, default=500)
    parser.add_argument("--train_ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument(
        "--func_name_mode",
        type=str,
        default="add_signature",
        choices=["none", "strict_filter", "prefer_match", "add_signature"],
        help="Only used with --from_parquet; passed to DPO conversion pipeline",
    )
    parser.add_argument(
        "--no_deduplicate",
        action="store_true",
        help="Skip deduplication of KTO rows",
    )
    args = parser.parse_args()

    # ---- 数据源分支 ----
    if args.from_parquet:
        kto_rows, skipped, source = convert_from_parquet(
            args.source_dir,
            args.test_size,
            args.train_ratio,
            args.seed,
            args.max_train_samples,
            args.func_name_mode,
        )
        # parquet 路径下没有单独持有原始 DPO 列表长度；
        # 用「(KTO 行 + 跳过所对应的两条)/2」反推输入 DPO 行数，供统计展示。
        dpo_count = (len(kto_rows) + skipped * 2) // 2 if kto_rows else 0
    else:
        # 先读一遍拿到原始 DPO 条数（含后续会被 skip 的行），再正式转换
        dpo_rows_raw = load_json(args.dpo_input)
        dpo_count = len(dpo_rows_raw) if isinstance(dpo_rows_raw, list) else 0
        kto_rows, skipped, source = convert_from_dpo_json(args.dpo_input)

    # ---- 可选去重 ----
    before_dedup = len(kto_rows)
    if not args.no_deduplicate:
        kto_rows = deduplicate_kto_rows(kto_rows)
    dedup_removed = before_dedup - len(kto_rows)

    if not kto_rows:
        raise RuntimeError("No valid KTO rows were produced.")

    # ---- 落盘：训练集、dataset_info、统计、样例预览 ----
    output_path = args.output_dir / KTO_TRAIN_FILE
    save_json(output_path, kto_rows)
    merge_dataset_info(args.output_dir)

    statistics = build_statistics(dpo_count, kto_rows, skipped, dedup_removed, source)
    save_json(args.output_dir / "kto_data_statistics.json", statistics)
    # 各抽 5 条正 / 负例，便于人工抽查格式是否正确
    save_json(
        args.output_dir / "kto_sample_preview.json",
        {
            "desirable_preview": [row for row in kto_rows if row["label"]][:5],
            "undesirable_preview": [row for row in kto_rows if not row["label"]][:5],
        },
    )

    print(f"Source           : {source}")
    print(f"DPO rows input   : {statistics['dpo_rows_input']}")
    print(f"DPO rows skipped : {statistics['dpo_rows_skipped']}")
    print(f"KTO rows output  : {statistics['kto_rows_output']}")
    print(f"  desirable      : {statistics['kto_desirable_rows']}")
    print(f"  undesirable    : {statistics['kto_undesirable_rows']}")
    print(f"Dedup removed    : {statistics['dedup_removed_rows']}")
    print(f"Wrote train data -> {output_path}")
    print(f"Updated registry -> {args.output_dir / 'dataset_info.json'}")
    print(f"Wrote statistics -> {args.output_dir / 'kto_data_statistics.json'}")
    print(f"Wrote preview    -> {args.output_dir / 'kto_sample_preview.json'}")


if __name__ == "__main__":
    main()
