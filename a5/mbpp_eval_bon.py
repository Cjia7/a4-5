#!/usr/bin/env python3
"""MBPP Best-of-N（BoN）评测入口脚本。

完整流程：
  1. 对每个 MBPP 任务采样 N 条 completion（或从已有 samples 文件跳过生成）
  2. 用与 RL reward server 相同的 CodeRewardEvaluator 对每条候选打分
     （格式 / 语法 / 函数名 / 单元测试）
  3. 按指定重排策略（lexicographic / verifier / tests_first）选出最优一条
  4. 汇总 pass@1_bon、pass@n、语法/格式通过率、token 成本与推理耗时等指标

本脚本负责编排数据加载、采样、打分、指标写出；具体打分与重排逻辑在
``best_of_n.py``；MBPP 数据与 prompt 工具复用 ``dpo/scripts/mbpp_eval_dpo``；
批量采样复用 ``mbpp_eval_sc``。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Best-of-N 核心：题目 meta、候选打分、重排、pass@n / 重排统计
from best_of_n import (
    build_task_meta,
    make_evaluator,
    pass_at_n,
    score_candidate,
    select_best_sample,
    summarize_rerank,
)
# 推理耗时汇总与人类可读打印
from timing_stats import format_timing_summary, summarize_timing
# Token 用量：回填统计、按任务明细、成本估算
from token_stats import (
    attach_token_stats_to_task_records,
    build_per_task_token_records,
    summarize_token_cost,
)

# a5/ 为本作业目录；其父目录为 assignment 根，便于定位 dpo/sft 等产物
A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
# 复用 DPO 评测里的 MBPP 加载与 prompt 工具，故把 dpo/scripts 加入 path
sys.path.insert(0, str(ASSIGNMENT_ROOT / "dpo" / "scripts"))

from mbpp_eval_dpo import (  # noqa: E402
    DEFAULT_MBPP_DIR,
    apply_chat_template,
    build_prompt,
    build_prompt_prefix,
    load_model,
    load_split,
    read_jsonl,
    row_prompt,
    row_setup,
    row_tests,
    save_json,
    save_jsonl,
)
# Self-consistency 评测里的批量采样与 tokenizer 工具，BoN 与 SC 共享同一采样路径
from mbpp_eval_sc import (  
    generate_task_samples,
    load_tokenizer,
    read_task_samples,
    resolve_model_path,
)


# 默认评测 SFT 全量微调后的 Qwen1.5 代码模型；输出写到 a5/outputs/eval_bon
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(ASSIGNMENT_ROOT / "models" / "qwen15_sft_with_signature"),
    )
)
DEFAULT_OUTPUT_DIR = A5_ROOT / "outputs" / "eval_bon"


def parse_args() -> argparse.Namespace:
    """解析命令行参数：数据路径、采样超参、重排策略、verifier 权重与成本估算等。"""
    parser = argparse.ArgumentParser(description="MBPP Best-of-N evaluation")
    # ---------- 数据与模型路径 ----------
    parser.add_argument("--mbpp_dir", type=Path, default=DEFAULT_MBPP_DIR)
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    # sanitized：清洗后标准测试；full：含更多字段/测试的完整配置
    parser.add_argument("--config", choices=("sanitized", "full"), default="sanitized")
    parser.add_argument("--split", default="test")
    # few-shot 示例来自 prompt split；可选 0/1/3-shot
    parser.add_argument(
        "--prompt_mode",
        choices=("zero_shot", "one_shot", "three_shot"),
        default="zero_shot",
    )
    # few-shot 所用示例题的 task_id 列表（逗号分隔）
    parser.add_argument("--prompt_task_ids", default="2,3,4")
    parser.add_argument("--limit", type=int, default=0, help="0 means evaluate all rows.")
    parser.add_argument("--start_index", type=int, default=0)
    # ---------- 生成与沙箱执行 ----------
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--test_timeout", type=float, default=5.0)
    parser.add_argument("--memory_mb", type=int, default=1024)
    parser.add_argument("--include_challenge_tests", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    # ---------- Best-of-N 采样 ----------
    parser.add_argument("--num_samples", type=int, default=8, help="Candidates sampled per task.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    # 重排策略见 best_of_n.select_best_sample：
    #   lexicographic — 先比是否过测，再比 verifier 分等
    #   verifier      — 纯按 verifier 加权分
    #   tests_first   — 优先测试通过数，再 verifier
    parser.add_argument(
        "--rerank_strategy",
        choices=("lexicographic", "verifier", "tests_first"),
        default="lexicographic",
        help="How to pick the best candidate among N samples.",
    )
    # 与 RL CodeRewardConfig 对齐的四项权重（通常和为 1.0）
    parser.add_argument("--weight_format", type=float, default=0.10)
    parser.add_argument("--weight_syntax", type=float, default=0.15)
    parser.add_argument("--weight_func_name", type=float, default=0.15)
    parser.add_argument("--weight_tests", type=float, default=0.60)
    parser.add_argument(
        "--require_fenced_or_begin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verifier format check requires fenced code or [BEGIN]/[DONE].",
    )
    # 额外跑一遍 greedy decode，用于对比 pass@1_greedy vs pass@1_bon
    parser.add_argument(
        "--run_greedy_baseline",
        action="store_true",
        help="Also run one greedy decode per task for pass@1_greedy comparison.",
    )
    # 跳过生成，直接读取已有 mbpp_samples.jsonl（便于只改重排策略重跑）
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--samples_path", type=Path, default=None)
    # 可选：按每百万 token 单价估算美元成本（默认 0 表示仅统计 token 数）
    parser.add_argument(
        "--input_price_per_1m",
        type=float,
        default=0.0,
        help="Optional input-token price in USD per 1M tokens for cost estimation.",
    )
    parser.add_argument(
        "--output_price_per_1m",
        type=float,
        default=0.0,
        help="Optional output-token price in USD per 1M tokens for cost estimation.",
    )
    return parser.parse_args()


def score_task_samples(
    task_records: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    config: str,
    include_challenge: bool,
    evaluator,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """对每个任务的全部候选 completion 做沙箱打分。

    输入 ``task_records`` 来自采样阶段（每任务含 N 条 samples）；
    输出在保留 prompt / reference 的同时，为每条样本挂上 ``sample_evals``
    （含 passed、syntax_ok、verifier_score 等，见 ``score_candidate``）。

    Args:
        task_records: 每条目含 task_id、prompt、samples（及可选 reference_code）。
        eval_rows: 与 samples 对应的 MBPP 原始行，用于取测试与 setup。
        config: 数据集配置名（sanitized / full）。
        include_challenge: 是否纳入 challenge 测试用例。
        evaluator: ``make_evaluator`` 构建的 CodeRewardEvaluator。

    Returns:
        (evaluated_tasks, timing)，timing 含 execution_seconds（全部候选执行耗时）。
    """
    # 按 task_id 索引原始行，避免对每个 sample 线性扫描 eval_rows
    row_by_id = {int(row["task_id"]): row for row in eval_rows}
    evaluated = []
    execution_start = time.perf_counter()
    for record in task_records:
        task_id = int(record["task_id"])
        row = row_by_id[task_id]
        # 将 MBPP 行转为 verifier 所需的 meta（测试列表、setup、期望函数名等）
        meta = build_task_meta(
            row,
            config,
            include_challenge,
            row_prompt_fn=row_prompt,
            row_setup_fn=row_setup,
            row_tests_fn=row_tests,
        )
        # 对该任务每条采样结果分别打分（内部会抽取代码并跑单元测试）
        sample_evals = [
            score_candidate(sample, meta, evaluator)
            for sample in record["samples"]
        ]
        evaluated.append(
            {
                "task_id": task_id,
                "prompt": record["prompt"],
                "reference_code": record.get("reference_code", ""),
                "num_samples": record["num_samples"],
                "sample_evals": sample_evals,
            }
        )
    timing = {"execution_seconds": time.perf_counter() - execution_start}
    return evaluated, timing


def aggregate_bon_results(
    evaluated_tasks: list[dict[str, Any]],
    strategy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """按重排策略为每个任务选出最优候选，并记录选择元信息。

    Args:
        evaluated_tasks: ``score_task_samples`` 的输出，每任务含 sample_evals。
        strategy: 重排策略名，传给 ``select_best_sample``。

    Returns:
        - cases: 每任务一条「最终答案」记录（最优 sample_eval + selection 字段）
        - selection_meta: 每任务的选择统计（候选数、有多少条过测等），供 summarize_rerank
        - 聚合阶段耗时（秒）
    """
    cases = []
    selection_meta = []
    agg_start = time.perf_counter()
    for task in evaluated_tasks:
        selected, meta = select_best_sample(task["sample_evals"], strategy)
        # 把选出的候选摊平到顶层，并附加 selection 说明便于后续分析
        cases.append(
            {
                **selected,
                "selection": {
                    "strategy": strategy,
                    "sample_id": selected.get("sample_id"),
                    "verifier_score": selected.get("verifier_score"),
                    "num_candidates": meta.get("num_candidates"),
                    "num_passed_candidates": meta.get("num_passed_candidates"),
                    "input_tokens": selected.get("input_tokens"),
                    "output_tokens": selected.get("output_tokens"),
                    "total_tokens": selected.get("total_tokens"),
                },
            }
        )
        selection_meta.append(meta)
    return cases, selection_meta, time.perf_counter() - agg_start


def build_metrics(
    *,
    args: argparse.Namespace,
    bon_cases: list[dict[str, Any]],
    evaluated_tasks: list[dict[str, Any]],
    selection_meta: list[dict[str, Any]],
    greedy_cases: list[dict[str, Any]] | None,
    greedy_task_records: list[dict[str, Any]] | None,
    task_records: list[dict[str, Any]],
    samples_path: Path,
    timing: dict[str, Any],
) -> dict[str, Any]:
    """汇总 Best-of-N 评测指标字典，写出到 mbpp_metrics_bon.json。

    核心指标：
      - pass_at_1_bon: 重排后的最终答案通过全部测试的任务比例
      - pass_at_n: N 条候选中至少有一条过测的任务比例（BoN 上界参考）
      - syntax / format / avg_test_pass_rate / avg_verifier_score
      - rerank: 重排效果统计（如有多少任务依赖非首条样本中选等）
      - token_cost / inference_timing

    若启用 greedy baseline，额外写入 pass_at_1_greedy 与 bon_gain_over_greedy。
    """
    total = len(bon_cases)
    # BoN 选出答案后的通过任务数、语法/格式通过数、测试通过计数
    bon_passed = sum(1 for case in bon_cases if case.get("passed"))
    bon_syntax = sum(1 for case in bon_cases if case.get("syntax_ok"))
    bon_format = sum(1 for case in bon_cases if case.get("format_ok"))
    bon_total_tests = sum(case.get("total_tests", 0) for case in bon_cases)
    bon_passed_tests = sum(case.get("passed_tests", 0) for case in bon_cases)
    # pass@n：只要 N 个样本里有一个过测即计通过（无需重排成功）
    pass_n_count = sum(1 for task in evaluated_tasks if pass_at_n(task["sample_evals"]))

    metrics: dict[str, Any] = {
        "benchmark": "MBPP",
        "method": "best_of_n",
        "config": args.config,
        "split": args.split,
        "model_path": str(resolve_model_path(args.model_path)),
        "samples_path": str(samples_path),
        "num_tasks": total,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "rerank_strategy": args.rerank_strategy,
        "verifier_weights": {
            "format": args.weight_format,
            "syntax": args.weight_syntax,
            "func_name": args.weight_func_name,
            "tests": args.weight_tests,
        },
        # 重排后 pass@1；pass@n 为 oracle 上界（N 条里任意一条过测即可）
        "pass_at_1_bon": bon_passed / total if total else 0.0,
        "pass_at_n": pass_n_count / total if total else 0.0,
        "syntax_pass_rate_bon": bon_syntax / total if total else 0.0,
        "format_pass_rate_bon": bon_format / total if total else 0.0,
        "avg_test_pass_rate_bon": bon_passed_tests / bon_total_tests if bon_total_tests else 0.0,
        "avg_verifier_score_bon": (
            sum(float(case.get("verifier_score", 0.0)) for case in bon_cases) / total
            if total
            else 0.0
        ),
        "passed_tasks_bon": bon_passed,
        "passed_tasks_at_n": pass_n_count,
        "total_tests": bon_total_tests,
        "passed_tests_bon": bon_passed_tests,
        "rerank": summarize_rerank(selection_meta, args.num_samples),
        "prompt": {
            "mode": args.prompt_mode,
            "example_task_ids": [
                int(item)
                for item in args.prompt_task_ids.split(",")
                if item.strip()
            ],
        },
        "execution_note": (
            "Best-of-N samples multiple completions per task, scores each candidate "
            "with syntax / tests / format / verifier reward, then reranks to one answer."
        ),
        "token_cost": summarize_token_cost(
            task_records,
            num_samples=args.num_samples,
            greedy_task_records=greedy_task_records,
            method="bon",
            selected_cases=bon_cases,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
        ),
        "inference_timing": timing,
    }

    # 可选：与 greedy@1 对比，量化 BoN 相对增益
    if greedy_cases is not None:
        greedy_passed = sum(1 for case in greedy_cases if case.get("passed"))
        greedy_syntax = sum(1 for case in greedy_cases if case.get("syntax_ok"))
        greedy_total_tests = sum(case.get("total_tests", 0) for case in greedy_cases)
        greedy_passed_tests = sum(case.get("passed_tests", 0) for case in greedy_cases)
        greedy_rate = greedy_passed / total if total else 0.0
        bon_rate = metrics["pass_at_1_bon"]
        metrics.update(
            {
                "pass_at_1_greedy": greedy_rate,
                "syntax_pass_rate_greedy": greedy_syntax / total if total else 0.0,
                "avg_test_pass_rate_greedy": (
                    greedy_passed_tests / greedy_total_tests if greedy_total_tests else 0.0
                ),
                "passed_tasks_greedy": greedy_passed,
                "passed_tests_greedy": greedy_passed_tests,
                "bon_gain_over_greedy": bon_rate - greedy_rate,
            }
        )

    return metrics


def main() -> None:
    """BoN 评测主流程：建目录 →（可选）采样 → 打分 → 重排 → 写指标与成本。"""
    args = parse_args()
    run_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_model_path(args.model_path)
    # 未指定则默认写到输出目录下的 mbpp_samples.jsonl
    samples_path = args.samples_path or (args.output_dir / "mbpp_samples.jsonl")

    # 分段计时累加器：主 BoN 路径 + 可选 greedy 基线
    model_load_seconds = 0.0
    generation_seconds = 0.0
    num_generations = 0
    tokenizer_attach_seconds = 0.0
    greedy_model_load_seconds = 0.0
    greedy_generation_seconds = 0.0
    greedy_num_generations = 0
    greedy_sample_execution_seconds = 0.0
    sample_execution_seconds = 0.0
    aggregation_seconds = 0.0

    # 与 RL reward server 共用同一套加权 verifier
    evaluator = make_evaluator(
        test_timeout=args.test_timeout,
        memory_mb=args.memory_mb,
        weight_format=args.weight_format,
        weight_syntax=args.weight_syntax,
        weight_func_name=args.weight_func_name,
        weight_tests=args.weight_tests,
        require_fenced_or_begin=args.require_fenced_or_begin,
    )

    # 加载 few-shot 示例与评测 split，并按 start_index / limit 切片
    prompt_ids = [int(item) for item in args.prompt_task_ids.split(",") if item.strip()]
    prompt_rows = load_split(args.mbpp_dir, args.config, "prompt")
    eval_rows = load_split(args.mbpp_dir, args.config, args.split)
    eval_rows = eval_rows[args.start_index :]
    if args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    # 构造每题完整 prompt（prefix 含 few-shot，suffix 含当前题描述）
    prefix = build_prompt_prefix(prompt_rows, args.config, args.prompt_mode, prompt_ids)
    prompts = [
        build_prompt(prefix, row, args.config, args.include_challenge_tests)
        for row in eval_rows
    ]

    if args.skip_generation:
        # 离线模式：读已有采样结果，并用 tokenizer 回填 token 统计字段
        task_records = read_task_samples(samples_path)
        attach_start = time.perf_counter()
        tokenizer = load_tokenizer(model_path, args.trust_remote_code)
        attach_token_stats_to_task_records(
            task_records,
            tokenizer,
            apply_chat_template_fn=apply_chat_template,
        )
        tokenizer_attach_seconds = time.perf_counter() - attach_start
    else:
        # 在线采样：temperature 采样 N 条（greedy=False）
        task_records, gen_timing = generate_task_samples(
            eval_rows,
            prompts,
            model_path,
            args.batch_size,
            args.max_new_tokens,
            args.trust_remote_code,
            samples_per_task=args.num_samples,
            sampling_temperature=args.temperature,
            sampling_top_p=args.top_p,
            greedy=False,
            config=args.config,
        )
        model_load_seconds = gen_timing["model_load_seconds"]
        generation_seconds = gen_timing["generation_seconds"]
        num_generations = int(gen_timing["num_generations"])
        save_jsonl(samples_path, task_records)

    # 对全部 N×num_tasks 条候选跑测试与 verifier 打分
    evaluated_tasks, eval_timing = score_task_samples(
        task_records,
        eval_rows,
        args.config,
        args.include_challenge_tests,
        evaluator,
    )
    sample_execution_seconds += eval_timing["execution_seconds"]
    num_scored_candidates = sum(len(record.get("samples", [])) for record in task_records)
    save_jsonl(args.output_dir / "mbpp_sample_evals.jsonl", evaluated_tasks)

    # 按策略选出每题最优一条 → mbpp_cases_bon.jsonl
    bon_cases, selection_meta, aggregation_seconds = aggregate_bon_results(
        evaluated_tasks,
        args.rerank_strategy,
    )
    save_jsonl(args.output_dir / "mbpp_cases_bon.jsonl", bon_cases)

    # 可选 greedy@1 基线（skip_generation 时跳过，因通常无对应 greedy 采样缓存）
    greedy_cases = None
    greedy_task_records = None
    if args.run_greedy_baseline and not args.skip_generation:
        greedy_task_records, greedy_gen_timing = generate_task_samples(
            eval_rows,
            prompts,
            model_path,
            args.batch_size,
            args.max_new_tokens,
            args.trust_remote_code,
            samples_per_task=1,
            sampling_temperature=args.temperature,
            sampling_top_p=args.top_p,
            greedy=True,  # do_sample=False，取确定性解码
            config=args.config,
        )
        greedy_model_load_seconds = greedy_gen_timing["model_load_seconds"]
        greedy_generation_seconds = greedy_gen_timing["generation_seconds"]
        greedy_num_generations = int(greedy_gen_timing["num_generations"])
        greedy_evaluated, greedy_eval_timing = score_task_samples(
            greedy_task_records,
            eval_rows,
            args.config,
            args.include_challenge_tests,
            evaluator,
        )
        greedy_sample_execution_seconds = greedy_eval_timing["execution_seconds"]
        # 每任务只有 1 条样本，直接取 sample_evals[0]
        greedy_cases = [task["sample_evals"][0] for task in greedy_evaluated]
        save_jsonl(args.output_dir / "mbpp_cases_greedy.jsonl", greedy_cases)

    # 汇总加载 / 生成 / 执行 / 聚合各阶段耗时
    timing = summarize_timing(
        method="best_of_n",
        num_tasks=len(eval_rows),
        num_samples=args.num_samples,
        total_seconds=time.perf_counter() - run_start,
        model_load_seconds=model_load_seconds,
        generation_seconds=generation_seconds,
        num_generations=num_generations,
        sample_execution_seconds=sample_execution_seconds,
        num_scored_candidates=num_scored_candidates,
        aggregation_seconds=aggregation_seconds,
        tokenizer_attach_seconds=tokenizer_attach_seconds,
        greedy_model_load_seconds=greedy_model_load_seconds,
        greedy_generation_seconds=greedy_generation_seconds,
        greedy_num_generations=greedy_num_generations,
        greedy_sample_execution_seconds=greedy_sample_execution_seconds,
        skipped_generation=args.skip_generation,
    )

    metrics = build_metrics(
        args=args,
        bon_cases=bon_cases,
        evaluated_tasks=evaluated_tasks,
        selection_meta=selection_meta,
        greedy_cases=greedy_cases,
        greedy_task_records=greedy_task_records,
        task_records=task_records,
        samples_path=samples_path,
        timing=timing,
    )
    # 主指标 + 独立成本/计时文件，便于后续画图或对比实验复用
    save_json(args.output_dir / "mbpp_metrics_bon.json", metrics)
    token_cost = metrics["token_cost"]
    save_json(args.output_dir / "token_cost.json", token_cost)
    save_json(args.output_dir / "inference_timing.json", metrics["inference_timing"])
    save_jsonl(
        args.output_dir / "mbpp_token_cost_per_task.jsonl",
        build_per_task_token_records(task_records, bon_cases),
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote samples to {samples_path}")
    print(f"Wrote metrics to {args.output_dir / 'mbpp_metrics_bon.json'}")
    print(f"Wrote token cost to {args.output_dir / 'token_cost.json'}")
    print(f"Wrote inference timing to {args.output_dir / 'inference_timing.json'}")
    print(f"Wrote per-task token cost to {args.output_dir / 'mbpp_token_cost_per_task.jsonl'}")
    _print_token_cost_summary(token_cost)
    print(format_timing_summary(metrics["inference_timing"]))


def _print_token_cost_summary(token_cost: dict[str, Any]) -> None:
    """向 stdout 打印简短的 token 用量摘要：总生成量、入选量、浪费量，及可选美元成本。

    generation: N 条采样的全部 token；
    selected: 重排后最终入选答案对应的 token；
    wasted: generation - selected，即未被选中的候选开销。
    """
    generation = token_cost.get("generation", {})
    selected = token_cost.get("selected") or {}
    wasted = token_cost.get("wasted") or {}
    print(
        "Token cost summary: "
        f"generation={generation.get('total_tokens', 0)} "
        f"(in={generation.get('input_tokens', 0)}, out={generation.get('output_tokens', 0)}); "
        f"selected={selected.get('total_tokens', 0)}; "
        f"wasted={wasted.get('total_tokens', 0)}"
    )
    estimated = token_cost.get("estimated_cost_usd")
    if estimated and estimated.get("generation"):
        gen_cost = estimated["generation"]
        print(
            "Estimated USD (generation): "
            f"${gen_cost.get('total_cost_usd', 0.0):.4f}"
        )


if __name__ == "__main__":
    main()
