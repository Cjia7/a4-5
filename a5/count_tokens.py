#!/usr/bin/env python3
"""从已保存的多样本 samples 离线统计 SC / Best-of-N 推理 Token 用量。

典型用法：评测脚本已写出 ``mbpp_samples.jsonl`` 后，再跑本脚本回填
``token_cost.json`` 与 ``mbpp_token_cost_per_task.jsonl``，无需重新生成。

流程：
  1. 读取 samples（按任务聚合的或扁平的都可以）
  2. 用指定模型的 tokenizer（及 chat template）补齐各样本 token 字段
  3. 可选：读 greedy 样本、BoN 选中 cases，估算相对成本与浪费
  4. 调用 ``token_stats.summarize_token_cost`` 写出汇总
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from token_stats import (
    attach_token_stats_to_task_records,
    build_per_task_token_records,
    summarize_token_cost,
)


A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
# 复用 dpo 评测脚本里的 jsonl/json IO 与 chat template
sys.path.insert(0, str(ASSIGNMENT_ROOT / "dpo" / "scripts"))

from mbpp_eval_dpo import apply_chat_template, read_jsonl, save_json, save_jsonl  # noqa: E402


DEFAULT_SC_SAMPLES_PATH = A5_ROOT / "outputs" / "eval_sc" / "mbpp_samples.jsonl"
DEFAULT_BON_SAMPLES_PATH = A5_ROOT / "outputs" / "eval_bon" / "mbpp_samples.jsonl"
DEFAULT_SC_OUTPUT_PATH = A5_ROOT / "outputs" / "eval_sc" / "token_cost.json"
DEFAULT_BON_OUTPUT_PATH = A5_ROOT / "outputs" / "eval_bon" / "token_cost.json"


def parse_args() -> argparse.Namespace:
    """解析命令行：方法、路径、条数、单价等。"""
    parser = argparse.ArgumentParser(description="Count inference token usage")
    parser.add_argument(
        "--method",
        choices=("sc", "bon", "self_consistency", "best_of_n"),
        default="sc",
        help="Inference method; affects output labels and optional selected-cost stats.",
    )
    parser.add_argument("--samples_path", type=Path, default=None)
    parser.add_argument("--model_path", type=Path, required=True, help="Tokenizer source model path.")
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--num_samples", type=int, default=0, help="0 means infer from file.")
    parser.add_argument("--greedy_samples_path", type=Path, default=None)
    parser.add_argument(
        "--selected_cases_path",
        type=Path,
        default=None,
        help="Optional selected-answer cases JSONL (e.g. mbpp_cases_bon.jsonl).",
    )
    parser.add_argument("--input_price_per_1m", type=float, default=0.0)
    parser.add_argument("--output_price_per_1m", type=float, default=0.0)
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    return parser.parse_args()


def resolve_model_path(model_path: Path) -> Path:
    """相对路径按 assignment 根目录解析；绝对路径原样 resolve。"""
    if model_path.is_absolute():
        return model_path.resolve()
    return (ASSIGNMENT_ROOT / model_path).resolve()


def load_tokenizer(model_path: Path, trust_remote_code: bool):
    """从模型目录加载 AutoTokenizer。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)


def read_task_samples(path: Path) -> list[dict]:
    """读取 samples 文件并统一成「每任务一条、内含 samples 列表」的结构。

    若首行已有 ``samples`` 字段则直接返回；否则按 task_id 把扁平行聚合成任务记录。
    """
    rows = read_jsonl(path)
    if rows and "samples" in rows[0]:
        return rows

    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["task_id"]), []).append(row)

    return [
        {
            "task_id": task_id,
            "prompt": samples[0].get("prompt", ""),
            "reference_code": samples[0].get("reference_code", ""),
            "num_samples": len(samples),
            "samples": sorted(samples, key=lambda item: item.get("sample_id", 0)),
        }
        for task_id, samples in sorted(grouped.items())
    ]


def default_paths(method: str) -> tuple[Path, Path]:
    """按方法返回默认 samples 输入路径与 token_cost 输出路径。"""
    if method in {"bon", "best_of_n"}:
        return DEFAULT_BON_SAMPLES_PATH, DEFAULT_BON_OUTPUT_PATH
    return DEFAULT_SC_SAMPLES_PATH, DEFAULT_SC_OUTPUT_PATH


def main() -> None:
    """入口：回填 token、汇总成本并落盘。"""
    args = parse_args()
    method = "bon" if args.method in {"bon", "best_of_n"} else "sc"
    default_samples_path, default_output_path = default_paths(method)

    model_path = resolve_model_path(args.model_path)
    samples_path = args.samples_path or default_samples_path
    output_path = args.output_path or default_output_path
    tokenizer = load_tokenizer(model_path, args.trust_remote_code)

    task_records = read_task_samples(samples_path)
    attach_token_stats_to_task_records(
        task_records,
        tokenizer,
        apply_chat_template_fn=apply_chat_template,
    )

    num_samples = args.num_samples or (
        int(task_records[0]["num_samples"]) if task_records else 0
    )

    # 可选：同批 greedy 单样本，用于 multi_sample / greedy 倍率
    greedy_records = None
    if args.greedy_samples_path is not None:
        greedy_records = read_task_samples(args.greedy_samples_path)
        attach_token_stats_to_task_records(
            greedy_records,
            tokenizer,
            apply_chat_template_fn=apply_chat_template,
        )

    # BoN：优先用显式路径，否则同目录下的 mbpp_cases_bon.jsonl
    selected_cases = None
    if args.selected_cases_path is not None:
        selected_cases = read_jsonl(args.selected_cases_path)
    elif method == "bon":
        default_selected = samples_path.parent / "mbpp_cases_bon.jsonl"
        if default_selected.exists():
            selected_cases = read_jsonl(default_selected)

    token_cost = summarize_token_cost(
        task_records,
        num_samples=num_samples,
        greedy_task_records=greedy_records,
        method=method,
        selected_cases=selected_cases,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
    )
    token_cost["model_path"] = str(model_path)
    token_cost["samples_path"] = str(samples_path)
    if selected_cases is not None:
        token_cost["selected_cases_path"] = str(
            args.selected_cases_path or (samples_path.parent / "mbpp_cases_bon.jsonl")
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(output_path, token_cost)
    per_task_path = output_path.parent / "mbpp_token_cost_per_task.jsonl"
    save_jsonl(per_task_path, build_per_task_token_records(task_records, selected_cases))
    print(json.dumps(token_cost, ensure_ascii=False, indent=2))
    print(f"Wrote token cost to {output_path}")
    print(f"Wrote per-task token cost to {per_task_path}")


if __name__ == "__main__":
    main()
