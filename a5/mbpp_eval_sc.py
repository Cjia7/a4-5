#!/usr/bin/env python3
"""MBPP Self-Consistency（SC）评测入口脚本。

完整流程：
  1. 对每个 MBPP 任务采样 N 条 completion（temperature/top_p 采样）
     或通过 --skip_generation 从已有 samples 文件跳过生成
  2. 对每条候选在沙箱中跑单元测试，得到 pass / 语法 / 测例位图等结果
  3. 按一致性策略（code_text / execution_signature / hybrid）聚类并多数票选样
  4. 汇总 pass@1_sc、pass@k，以及可选的 greedy pass@1 基线对比
  5. 写出样本、评测明细、指标、token 成本与推理耗时

本脚本负责编排数据加载、多样采样、执行评测与指标写出；
一致性聚合逻辑在 ``self_consistency.py``；
MBPP 数据、prompt 与单条执行评测复用 ``dpo/scripts/mbpp_eval_dpo``。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# Self-Consistency 核心：pass@k、聚类选样、一致性统计
from self_consistency import pass_at_k, select_sample, summarize_consistency
# 推理耗时汇总与人类可读打印
from timing_stats import format_timing_summary, summarize_timing
# Token 用量：回填统计、成本估算
from token_stats import (
    attach_token_stats_to_task_records,
    count_sample_generation_tokens,
    summarize_token_cost,
)


# a5/ 为本作业目录；其父目录为 assignment 根，便于定位 dpo/sft 等产物
A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
# 复用 DPO 评测里的 MBPP 加载、prompt 与执行评测工具
sys.path.insert(0, str(ASSIGNMENT_ROOT / "dpo" / "scripts"))

from mbpp_eval_dpo import (  # noqa: E402
    DEFAULT_MBPP_DIR,
    apply_chat_template,
    build_prompt,
    build_prompt_prefix,
    evaluate_generation,
    extract_candidate_code,
    load_model,
    load_split,
    read_jsonl,
    row_prompt,
    row_tests,
    save_json,
    save_jsonl,
)


# 默认评测 SFT 全量微调后的 Qwen1.5 代码模型；输出写到 a5/outputs/eval_sc
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(ASSIGNMENT_ROOT / "models" / "qwen15_sft_with_signature"),
    )
)
DEFAULT_OUTPUT_DIR = A5_ROOT / "outputs" / "eval_sc"


def parse_args() -> argparse.Namespace:
    """解析命令行参数：数据路径、采样超参、SC 策略与可选 greedy 基线等。"""
    parser = argparse.ArgumentParser(description="MBPP Self-Consistency evaluation")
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
    # ---------- Self-Consistency 采样 ----------
    parser.add_argument("--num_samples", type=int, default=10, help="Paths sampled per task.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    # 一致性策略：文本归一化 / 执行行为指纹 / 混合（优先执行，簇过碎回退文本）
    parser.add_argument(
        "--sc_strategy",
        choices=("code_text", "execution_signature", "hybrid"),
        default="execution_signature",
    )
    # 额外跑一遍 temperature=0 的 greedy decode，便于对比 pass@1_sc vs pass@1_greedy
    parser.add_argument(
        "--run_greedy_baseline",
        action="store_true",
        help="Also run one greedy decode per task for pass@1_greedy comparison.",
    )
    # 跳过生成，直接读已有 samples；可用于只改策略重跑聚合
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--samples_path", type=Path, default=None)
    return parser.parse_args()


def resolve_model_path(model_path: Path) -> Path:
    """相对路径按 assignment 根目录解析，保证从任意 cwd 启动都能找到模型。"""
    if model_path.is_absolute():
        return model_path.resolve()
    return (ASSIGNMENT_ROOT / model_path).resolve()


def load_tokenizer(model_path: Path, trust_remote_code: bool):
    """仅加载 tokenizer（skip_generation 时用于回填 token 统计，无需加载整模）。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)


def generate_task_samples(
    rows: list[dict[str, Any]],
    prompts: list[str],
    model_path: Path,
    batch_size: int,
    max_new_tokens: int,
    trust_remote_code: bool,
    *,
    samples_per_task: int,
    sampling_temperature: float,
    sampling_top_p: float,
    greedy: bool,
    config: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """批量生成每个任务的候选 completion，并按 task_id 聚合成 task_records。

    greedy=True 时每题只生成 1 条（do_sample=False），用于 greedy 基线；
    否则将每道题复制 samples_per_task 次再按 batch 推理。

    返回：
      - task_records: 每题含 samples 列表与逐题 token 汇总
      - timing: 模型加载耗时、纯生成耗时、总生成条数
    """
    load_start = time.perf_counter()
    tokenizer, model, torch = load_model(model_path, trust_remote_code)
    model_load_seconds = time.perf_counter() - load_start
    # task_id -> 该题的所有 sample 记录（含 sample_id，便于事后排序）
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    generation_seconds = 0.0

    if greedy:
        # 基线：每题一条，不展开
        expanded_rows = rows
        expanded_prompts = prompts
        sample_ids = [0] * len(rows)
    else:
        # SC：把同一题的 N 条采样展平到一条长队列，再按 batch_size 切批
        expanded_rows = []
        expanded_prompts = []
        sample_ids = []
        for row, prompt in zip(rows, prompts):
            for sample_id in range(samples_per_task):
                expanded_rows.append(row)
                expanded_prompts.append(prompt)
                sample_ids.append(sample_id)

    total = len(expanded_rows)
    for start in range(0, total, batch_size):
        batch_rows = expanded_rows[start : start + batch_size]
        batch_prompts = expanded_prompts[start : start + batch_size]
        batch_sample_ids = sample_ids[start : start + batch_size]
        # chat template 渲染后再 tokenize；padding 对齐后整 batch 一次 generate
        rendered = [apply_chat_template(tokenizer, prompt) for prompt in batch_prompts]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        # 左侧为 prompt，解码时从 prompt_width 之后切片得到纯 completion
        prompt_width = inputs["input_ids"].shape[1]

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": not greedy,
            "num_beams": 1,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if not greedy:
            generation_kwargs["temperature"] = sampling_temperature
            generation_kwargs["top_p"] = sampling_top_p

        gen_start = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(**inputs, **generation_kwargs)
        generation_seconds += time.perf_counter() - gen_start

        attention_mask = inputs.get("attention_mask")
        for offset, output in enumerate(output_ids):
            completion = tokenizer.decode(output[prompt_width:], skip_special_tokens=True)
            row = batch_rows[offset]
            # 从模型原文中抽出可执行代码片段（去 markdown fence 等）
            code = extract_candidate_code(completion)
            task_id = int(row["task_id"])
            token_stats = count_sample_generation_tokens(
                attention_mask_row=attention_mask[offset],
                output_ids_row=output,
                prompt_width=prompt_width,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            grouped[task_id].append(
                {
                    "task_id": task_id,
                    "sample_id": batch_sample_ids[offset],
                    "prompt": row_prompt(row, config),
                    "completion": completion,
                    "code": code,
                    "reference_code": row.get("code", ""),
                    # 采样阶段只挂标准测例列表；是否含 challenge 在 evaluate 时再定
                    "tests": row_tests(row, include_challenge=False),
                    **token_stats,
                }
            )

        print(
            f"Generated {min(start + batch_size, total)} / {total} "
            f"({'greedy' if greedy else f'{samples_per_task}-sample'})",
            flush=True,
        )

    # 按原始 eval_rows 顺序组装，保证下游指标与 case 文件顺序稳定
    task_records = []
    for row in rows:
        task_id = int(row["task_id"])
        samples = sorted(grouped[task_id], key=lambda item: item["sample_id"])
        task_input = sum(int(sample["input_tokens"]) for sample in samples)
        task_output = sum(int(sample["output_tokens"]) for sample in samples)
        task_total = sum(int(sample["total_tokens"]) for sample in samples)
        task_records.append(
            {
                "task_id": task_id,
                "prompt": row_prompt(row, config),
                "reference_code": row.get("code", ""),
                "num_samples": len(samples),
                "samples": samples,
                "token_stats": {
                    "num_samples": len(samples),
                    "input_tokens": task_input,
                    "output_tokens": task_output,
                    "total_tokens": task_total,
                    "avg_input_tokens_per_sample": task_input / len(samples) if samples else 0.0,
                    "avg_output_tokens_per_sample": task_output / len(samples) if samples else 0.0,
                    "avg_total_tokens_per_sample": task_total / len(samples) if samples else 0.0,
                },
            }
        )
    timing = {
        "model_load_seconds": model_load_seconds,
        "generation_seconds": generation_seconds,
        "num_generations": total,
    }
    return task_records, timing


def evaluate_task_samples(
    task_records: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    config: str,
    include_challenge: bool,
    timeout: float,
    memory_mb: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """对每个任务的全部样本跑沙箱单元测试，写出 per-sample 评测结果。

    SC 需要先评完 N 条再聚类，因此这里评测规模约为 num_tasks × num_samples。
    """
    row_by_id = {int(row["task_id"]): row for row in eval_rows}
    evaluated = []
    execution_start = time.perf_counter()
    for record in task_records:
        task_id = int(record["task_id"])
        row = row_by_id[task_id]
        sample_evals = []
        for sample in record["samples"]:
            # evaluate_generation 负责语法检查 + 带超时/内存限制的测例执行
            sample_evals.append(
                evaluate_generation(
                    sample,
                    row,
                    config,
                    include_challenge,
                    timeout,
                    memory_mb,
                )
            )
        evaluated.append(
            {
                "task_id": task_id,
                "prompt": record["prompt"],
                "reference_code": record.get("reference_code", ""),
                "num_samples": record["num_samples"],
                "sample_evals": sample_evals,
            }
        )
    elapsed = time.perf_counter() - execution_start
    timing = {
        "scoring_seconds": elapsed,
        "execution_seconds": elapsed,
        "num_scored_candidates": sum(len(record.get("samples", [])) for record in task_records),
    }
    return evaluated, timing


def aggregate_sc_results(
    evaluated_tasks: list[dict[str, Any]],
    strategy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """按策略对每题的 sample_evals 聚类投票，选出最终提交的那一条。

    返回：
      - cases: 被选中的样本（附 selection 元信息），用于算 pass@1_sc
      - selection_meta: 每题的聚类元数据，用于 summarize_consistency
      - 聚合阶段耗时（秒）
    """
    cases = []
    selection_meta = []
    agg_start = time.perf_counter()
    for task in evaluated_tasks:
        selected, meta = select_sample(task["sample_evals"], strategy)
        cases.append(
            {
                **selected,
                "selection": {
                    "strategy": strategy,
                    "sample_id": selected.get("sample_id"),
                    "cluster_size": meta.get("cluster_size"),
                    "num_clusters": meta.get("num_clusters"),
                    "fallback": meta.get("fallback"),
                },
            }
        )
        selection_meta.append(meta)
    return cases, selection_meta, time.perf_counter() - agg_start


def build_metrics(
    *,
    args: argparse.Namespace,
    sc_cases: list[dict[str, Any]],
    evaluated_tasks: list[dict[str, Any]],
    selection_meta: list[dict[str, Any]],
    greedy_cases: list[dict[str, Any]] | None,
    greedy_task_records: list[dict[str, Any]] | None,
    task_records: list[dict[str, Any]],
    samples_path: Path,
    timing: dict[str, Any],
) -> dict[str, Any]:
    """汇总主指标：pass@1_sc、pass@k、一致性统计、token/耗时；可选 greedy 对比。"""
    total = len(sc_cases)
    # pass@1_sc：多数票选出的那一条是否通过全部测例
    sc_passed = sum(1 for case in sc_cases if case.get("passed"))
    sc_syntax = sum(1 for case in sc_cases if case.get("syntax_ok"))
    sc_total_tests = sum(case.get("total_tests", 0) for case in sc_cases)
    sc_passed_tests = sum(case.get("passed_tests", 0) for case in sc_cases)
    # pass@k：N 条里是否至少有一条全过（无投票，上界参考）
    pass_k_count = sum(1 for task in evaluated_tasks if pass_at_k(task["sample_evals"]))

    metrics: dict[str, Any] = {
        "benchmark": "MBPP",
        "method": "self_consistency",
        "config": args.config,
        "split": args.split,
        "model_path": str(resolve_model_path(args.model_path)),
        "samples_path": str(samples_path),
        "num_tasks": total,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "sc_strategy": args.sc_strategy,
        "pass_at_1_sc": sc_passed / total if total else 0.0,
        "pass_at_k": pass_k_count / total if total else 0.0,
        "syntax_pass_rate_sc": sc_syntax / total if total else 0.0,
        "avg_test_pass_rate_sc": sc_passed_tests / sc_total_tests if sc_total_tests else 0.0,
        "passed_tasks_sc": sc_passed,
        "passed_tasks_at_k": pass_k_count,
        "total_tests": sc_total_tests,
        "passed_tests_sc": sc_passed_tests,
        "consistency": summarize_consistency(selection_meta, args.num_samples),
        "prompt": {
            "mode": args.prompt_mode,
            "example_task_ids": [
                int(item)
                for item in args.prompt_task_ids.split(",")
                if item.strip()
            ],
        },
        "execution_note": (
            "Self-Consistency samples multiple completions per task, aggregates them, "
            "then executes only the selected answer for pass@1_sc."
        ),
        "token_cost": summarize_token_cost(
            task_records,
            num_samples=args.num_samples,
            greedy_task_records=greedy_task_records,
            method="sc",
        ),
        "inference_timing": timing,
    }

    # 可选附上 greedy 基线及其相对 SC 的增益
    if greedy_cases is not None:
        greedy_passed = sum(1 for case in greedy_cases if case.get("passed"))
        greedy_syntax = sum(1 for case in greedy_cases if case.get("syntax_ok"))
        greedy_total_tests = sum(case.get("total_tests", 0) for case in greedy_cases)
        greedy_passed_tests = sum(case.get("passed_tests", 0) for case in greedy_cases)
        greedy_rate = greedy_passed / total if total else 0.0
        sc_rate = metrics["pass_at_1_sc"]
        metrics.update(
            {
                "pass_at_1_greedy": greedy_rate,
                "syntax_pass_rate_greedy": greedy_syntax / total if total else 0.0,
                "avg_test_pass_rate_greedy": (
                    greedy_passed_tests / greedy_total_tests if greedy_total_tests else 0.0
                ),
                "passed_tasks_greedy": greedy_passed,
                "passed_tests_greedy": greedy_passed_tests,
                "sc_gain_over_greedy": sc_rate - greedy_rate,
            }
        )

    return metrics


def read_task_samples(path: Path) -> list[dict[str, Any]]:
    """读取 samples jsonl：兼容「按任务聚合」与「扁平 per-sample」两种格式。

    本脚本写出的是带 samples 字段的任务级记录；若外部提供扁平行，
    则按 task_id 重新分组并排序 sample_id。
    """
    rows = read_jsonl(path)
    if rows and "samples" in rows[0]:
        return rows
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["task_id"])].append(row)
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


def main() -> None:
    """端到端：加载数据 → 采样/读缓存 → 执行评测 → SC 聚合 →（可选）greedy → 写指标。"""
    args = parse_args()
    run_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_model_path(args.model_path)
    samples_path = args.samples_path or (args.output_dir / "mbpp_samples.jsonl")

    # ---------- 分段耗时累加器（最后交给 summarize_timing） ----------
    model_load_seconds = 0.0
    generation_seconds = 0.0
    num_generations = 0
    tokenizer_attach_seconds = 0.0
    greedy_model_load_seconds = 0.0
    greedy_generation_seconds = 0.0
    greedy_num_generations = 0
    greedy_sample_execution_seconds = 0.0
    sample_execution_seconds = 0.0
    num_scored_candidates = 0
    aggregation_seconds = 0.0

    # ---------- 数据与 prompt ----------
    prompt_ids = [int(item) for item in args.prompt_task_ids.split(",") if item.strip()]
    prompt_rows = load_split(args.mbpp_dir, args.config, "prompt")
    eval_rows = load_split(args.mbpp_dir, args.config, args.split)
    eval_rows = eval_rows[args.start_index :]
    if args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    prefix = build_prompt_prefix(prompt_rows, args.config, args.prompt_mode, prompt_ids)
    prompts = [
        build_prompt(prefix, row, args.config, args.include_challenge_tests)
        for row in eval_rows
    ]

    # ---------- 生成或从磁盘恢复 samples ----------
    if args.skip_generation:
        task_records = read_task_samples(samples_path)
        # 旧 samples 可能缺 token 字段：用 tokenizer 重新统计以便算成本
        attach_start = time.perf_counter()
        tokenizer = load_tokenizer(model_path, args.trust_remote_code)
        attach_token_stats_to_task_records(
            task_records,
            tokenizer,
            apply_chat_template_fn=apply_chat_template,
        )
        tokenizer_attach_seconds = time.perf_counter() - attach_start
    else:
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

    # ---------- 对全部 N 条候选执行测例 ----------
    evaluated_tasks, eval_timing = evaluate_task_samples(
        task_records,
        eval_rows,
        args.config,
        args.include_challenge_tests,
        args.test_timeout,
        args.memory_mb,
    )
    sample_execution_seconds += eval_timing["execution_seconds"]
    num_scored_candidates = int(eval_timing.get("num_scored_candidates", 0))
    save_jsonl(args.output_dir / "mbpp_sample_evals.jsonl", evaluated_tasks)

    # ---------- Self-Consistency 聚合选样 ----------
    sc_cases, selection_meta, aggregation_seconds = aggregate_sc_results(
        evaluated_tasks,
        args.sc_strategy,
    )
    save_jsonl(args.output_dir / "mbpp_cases_sc.jsonl", sc_cases)

    # ---------- 可选 greedy 基线（独立再加载模型生成并评测） ----------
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
            greedy=True,
            config=args.config,
        )
        greedy_model_load_seconds = greedy_gen_timing["model_load_seconds"]
        greedy_generation_seconds = greedy_gen_timing["generation_seconds"]
        greedy_num_generations = int(greedy_gen_timing["num_generations"])
        greedy_evaluated, greedy_eval_timing = evaluate_task_samples(
            greedy_task_records,
            eval_rows,
            args.config,
            args.include_challenge_tests,
            args.test_timeout,
            args.memory_mb,
        )
        greedy_sample_execution_seconds = greedy_eval_timing["execution_seconds"]
        # greedy 每题只有一条 sample，直接取出来当作 case
        greedy_cases = [task["sample_evals"][0] for task in greedy_evaluated]
        save_jsonl(args.output_dir / "mbpp_cases_greedy.jsonl", greedy_cases)

    timing = summarize_timing(
        method="self_consistency",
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
        sc_cases=sc_cases,
        evaluated_tasks=evaluated_tasks,
        selection_meta=selection_meta,
        greedy_cases=greedy_cases,
        greedy_task_records=greedy_task_records,
        task_records=task_records,
        samples_path=samples_path,
        timing=timing,
    )
    save_json(args.output_dir / "mbpp_metrics_sc.json", metrics)
    save_json(args.output_dir / "token_cost.json", metrics["token_cost"])
    save_json(args.output_dir / "inference_timing.json", metrics["inference_timing"])
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote samples to {samples_path}")
    print(f"Wrote metrics to {args.output_dir / 'mbpp_metrics_sc.json'}")
    print(f"Wrote token cost to {args.output_dir / 'token_cost.json'}")
    print(f"Wrote inference timing to {args.output_dir / 'inference_timing.json'}")
    print(format_timing_summary(metrics["inference_timing"]))


if __name__ == "__main__":
    main()
