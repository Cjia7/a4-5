#!/usr/bin/env python3
"""从已保存的 Reflexion records 离线统计推理 Token 用量。

输入通常是 ``mbpp_reflexion_records.jsonl``（每题含 generations：initial /
reflection / retry 等阶段）。本脚本用 tokenizer 回填各阶段 token，再调用
``reflexion.summarize_reflexion_token_cost`` 写出 ``token_cost.json``
与 ``mbpp_token_cost_per_task.jsonl``。

可不重新跑推理；可选 greedy records、最终 cases 用于对比与浪费估算。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from reflexion import (
    attach_token_stats_from_text,
    build_per_task_reflexion_records,
    summarize_reflexion_token_cost,
    summarize_task_generations,
)


A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
sys.path.insert(0, str(ASSIGNMENT_ROOT / "dpo" / "scripts"))

from mbpp_eval_dpo import apply_chat_template, read_jsonl, save_json, save_jsonl  # noqa: E402
from mbpp_eval_sc import load_tokenizer, resolve_model_path  # noqa: E402


DEFAULT_RECORDS_PATH = A5_ROOT / "outputs" / "eval_reflexion" / "mbpp_reflexion_records.jsonl"
DEFAULT_OUTPUT_PATH = A5_ROOT / "outputs" / "eval_reflexion" / "token_cost.json"


def parse_args() -> argparse.Namespace:
    """解析命令行：records 路径、模型、重试轮数、单价等。"""
    parser = argparse.ArgumentParser(description="Count Reflexion token usage")
    parser.add_argument("--records_path", type=Path, default=DEFAULT_RECORDS_PATH)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--greedy_records_path", type=Path, default=None)
    parser.add_argument("--final_cases_path", type=Path, default=None)
    parser.add_argument("--input_price_per_1m", type=float, default=0.0)
    parser.add_argument("--output_price_per_1m", type=float, default=0.0)
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    return parser.parse_args()


def attach_stats(task_records: list[dict], tokenizer, apply_chat_template_fn) -> None:
    """对每题的 generations 做文本侧 token 回填，并写入题目级 token_stats。"""
    for record in task_records:
        attach_token_stats_from_text(
            record.get("generations", []),
            tokenizer,
            apply_chat_template_fn=apply_chat_template_fn,
        )
        record["token_stats"] = summarize_task_generations(record.get("generations", []))


def main() -> None:
    """入口：回填 Reflexion token、汇总并落盘。"""
    args = parse_args()
    model_path = resolve_model_path(args.model_path)
    tokenizer = load_tokenizer(model_path, args.trust_remote_code)

    task_records = read_jsonl(args.records_path)
    attach_stats(task_records, tokenizer, apply_chat_template)

    greedy_records = None
    if args.greedy_records_path is not None:
        greedy_records = read_jsonl(args.greedy_records_path)
        attach_stats(greedy_records, tokenizer, apply_chat_template)

    # 最终提交 cases：用于 selected / wasted；默认与 records 同目录
    final_cases = None
    final_cases_path = args.final_cases_path or (args.records_path.parent / "mbpp_cases_reflexion.jsonl")
    if final_cases_path.exists():
        final_cases = read_jsonl(final_cases_path)

    token_cost = summarize_reflexion_token_cost(
        task_records,
        final_cases=final_cases,
        greedy_task_records=greedy_records,
        max_retries=args.max_retries,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
    )
    token_cost["model_path"] = str(model_path)
    token_cost["records_path"] = str(args.records_path)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output_path, token_cost)
    per_task_path = args.output_path.parent / "mbpp_token_cost_per_task.jsonl"
    save_jsonl(per_task_path, build_per_task_reflexion_records(task_records))
    print(json.dumps(token_cost, ensure_ascii=False, indent=2))
    print(f"Wrote token cost to {args.output_path}")
    print(f"Wrote per-task token cost to {per_task_path}")


if __name__ == "__main__":
    main()
