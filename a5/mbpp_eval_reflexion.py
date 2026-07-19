#!/usr/bin/env python3
"""MBPP Reflexion 端到端评测脚本。

对每道题的流水线：
  1. 生成初始代码（initial）
  2. 执行测例 / 语法检查
  3. 失败时格式化执行反馈；让模型写口头反思（reflection）
  4. 带着反思重写代码（retry）
  5. 重复至多 --max_retries 轮，直到通过或用尽重试

具体反馈格式、prompt 构造、batch_generate、token/耗时汇总等 helper 在
reflexion.py；本文件负责加载数据/模型、编排循环、落盘 metrics。

Token 与墙钟时间按 phase（initial / reflection / retry）分别统计并可汇总。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from reflexion import (
    attach_token_stats_from_text,
    batch_generate,
    build_per_task_reflexion_records,
    build_reflection_prompt,
    build_retry_prompt,
    format_execution_feedback,
    get_syntax_error,
    make_generation_record,
    summarize_reflexion_timing,
    summarize_reflexion_token_cost,
    summarize_task_generations,
)


A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
# 复用 dpo/scripts 里的 MBPP 加载、prompt、执行与 IO 工具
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
    save_json,
    save_jsonl,
)
from mbpp_eval_sc import load_tokenizer, resolve_model_path  # noqa: E402


DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(ASSIGNMENT_ROOT / "models" / "qwen15_sft_with_signature"),
    )
)
DEFAULT_OUTPUT_DIR = A5_ROOT / "outputs" / "eval_reflexion"


def parse_args() -> argparse.Namespace:
    """解析命令行：数据路径、生成/反思超参、重试轮数、成本单价等。"""
    parser = argparse.ArgumentParser(description="MBPP Reflexion evaluation")
    parser.add_argument("--mbpp_dir", type=Path, default=DEFAULT_MBPP_DIR)
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", choices=("sanitized", "full"), default="sanitized")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--prompt_mode",
        choices=("zero_shot", "one_shot", "three_shot"),
        default="zero_shot",
    )
    parser.add_argument("--prompt_task_ids", default="2,3,4")
    parser.add_argument("--limit", type=int, default=0, help="0 means evaluate all rows.")
    parser.add_argument("--start_index", type=int, default=0)
    # 写码阶段（initial / retry）与反思阶段的生成长度分开控制
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_reflection_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--test_timeout", type=float, default=5.0)
    parser.add_argument("--memory_mb", type=int, default=1024)
    parser.add_argument("--include_challenge_tests", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument(
        "--max_retries",
        type=int,
        default=2,
        help="Number of reflection+retry rounds after the initial attempt.",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument(
        "--reflection_mode",
        choices=("llm", "feedback"),
        default="llm",
        help="llm: model writes a verbal reflection; feedback: use execution feedback directly.",
    )
    # 塞进反思 prompt 的失败测例条数与反馈总字符上限（防上下文膨胀）
    parser.add_argument("--max_failed_tests", type=int, default=3)
    parser.add_argument("--max_feedback_chars", type=int, default=2400)
    parser.add_argument(
        "--run_greedy_baseline",
        action="store_true",
        help="Also run one greedy decode per task for pass@1_greedy comparison.",
    )
    # 跳过推理，从已有 records 回填 token 并重算 metrics
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--records_path", type=Path, default=None)
    parser.add_argument(
        "--input_price_per_1m",
        type=float,
        default=0.0,
        help="Optional input-token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output_price_per_1m",
        type=float,
        default=0.0,
        help="Optional output-token price in USD per 1M tokens.",
    )
    return parser.parse_args()


def enrich_eval_result(eval_result: dict[str, Any]) -> dict[str, Any]:
    """补全语法错误摘要与粗分错误类别，便于日志与反馈摘要。"""
    if not eval_result.get("syntax_ok", True):
        eval_result["syntax_error"] = get_syntax_error(eval_result.get("code", ""))
    eval_result["error_category"] = _classify_from_eval(eval_result)
    return eval_result


def _classify_from_eval(eval_result: dict[str, Any]) -> str:
    """包装 reflexion.classify_error（延迟 import，避免循环依赖时的杂讯）。"""
    from reflexion import classify_error

    return classify_error(eval_result)


def evaluate_attempt(
    generation: dict[str, Any],
    row: dict[str, Any],
    config: str,
    include_challenge: bool,
    timeout: float,
    memory_mb: int,
) -> dict[str, Any]:
    """对一次 generation 跑测例，并把 phase / attempt / token 等元数据合并进结果。"""
    result = evaluate_generation(
        generation,
        row,
        config,
        include_challenge,
        timeout,
        memory_mb,
    )
    result.update(
        {
            "phase": generation.get("phase"),
            "attempt_id": generation.get("attempt_id"),
            "reflection": generation.get("reflection", ""),
            "feedback": generation.get("feedback", ""),
            "input_tokens": generation.get("input_tokens", 0),
            "output_tokens": generation.get("output_tokens", 0),
            "total_tokens": generation.get("total_tokens", 0),
            "elapsed_seconds": generation.get("elapsed_seconds", 0.0),
        }
    )
    return enrich_eval_result(result)


def _print_generation_progress(
    *,
    phase: str,
    done: int,
    total: int,
    elapsed: float,
    retry_round: int | None = None,
) -> None:
    """打印某 phase 的 batch 进度与上一批耗时。"""
    round_note = f", round={retry_round}" if retry_round is not None else ""
    print(
        f"[reflexion] {phase}: {done}/{total} generations "
        f"({elapsed:.1f}s for last batch{round_note})",
        flush=True,
    )


def run_reflexion_loop(
    eval_rows: list[dict[str, Any]],
    prompts: list[str],
    model_path: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """编排完整 Reflexion 循环：initial 写码 → 测例 →（反馈→反思→重试）× max_retries。

    返回 (每题 task_record 列表, 各阶段耗时/次数 timing dict)。
    已通过的题不会进入后续 retry round。
    """
    load_start = time.perf_counter()
    tokenizer, model, torch = load_model(model_path, args.trust_remote_code)
    model_load_seconds = time.perf_counter() - load_start

    # 墙上时间按阶段累加，供 summarize_reflexion_timing 使用
    timing = {
        "model_load_seconds": model_load_seconds,
        "initial_generation_seconds": 0.0,
        "reflection_generation_seconds": 0.0,
        "retry_generation_seconds": 0.0,
        "test_execution_seconds": 0.0,
        "num_initial_generations": 0,
        "num_reflection_generations": 0,
        "num_retry_generations": 0,
    }

    # 每题维护独立状态：generations / attempts / 是否已通过 / 最近一次评测
    task_states: dict[int, dict[str, Any]] = {}
    for row, prompt in zip(eval_rows, prompts):
        task_id = int(row["task_id"])
        task_states[task_id] = {
            "task_id": task_id,
            "prompt": row_prompt(row, args.config),  # 不含 few-shot 前缀的题面
            "original_prompt": prompt,  # 完整写码 prompt（含 few-shot + [BEGIN]）
            "reference_code": row.get("code", ""),
            "row": row,
            "attempts": [],
            "generations": [],
            "passed": False,
            "final_attempt_id": 0,
        }

    active_ids = list(task_states.keys())
    num_tasks = len(active_ids)
    print(
        f"[reflexion] Model ready. Starting initial generation for {num_tasks} tasks "
        f"(batch_size={args.batch_size}, max_retries={args.max_retries}).",
        flush=True,
    )
    print(
        "[reflexion] The first batch can take 1-3 minutes while CUDA kernels warm up; "
        "this is normal.",
        flush=True,
    )

    # --- Round 0: 全量初始写码（采样，非 greedy）---
    for start in range(0, len(active_ids), args.batch_size):
        batch_ids = active_ids[start : start + args.batch_size]
        batch_prompts = [task_states[task_id]["original_prompt"] for task_id in batch_ids]
        if start == 0:
            print("[reflexion] Running first generation batch...", flush=True)
        completions, token_stats_list, elapsed = batch_generate(
            batch_prompts,
            tokenizer=tokenizer,
            model=model,
            torch=torch,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            greedy=False,
            apply_chat_template_fn=apply_chat_template,
        )
        timing["initial_generation_seconds"] += elapsed
        timing["num_initial_generations"] += len(batch_ids)
        _print_generation_progress(
            phase="initial",
            done=min(start + len(batch_ids), num_tasks),
            total=num_tasks,
            elapsed=elapsed,
        )

        for task_id, completion, token_stats in zip(batch_ids, completions, token_stats_list):
            code = extract_candidate_code(completion)
            gen = make_generation_record(
                task_id=task_id,
                phase="initial",
                attempt_id=0,
                prompt=task_states[task_id]["original_prompt"],
                completion=completion,
                code=code,
                token_stats=token_stats,
                # 批内墙钟均摊到单题，便于后续 per-call 报表
                elapsed_seconds=elapsed / max(len(batch_ids), 1),
            )
            task_states[task_id]["generations"].append(gen)
            task_states[task_id]["current_generation"] = gen

    # 初始代码全部测一遍
    exec_start = time.perf_counter()
    for task_id in active_ids:
        state = task_states[task_id]
        gen = state["current_generation"]
        eval_result = evaluate_attempt(
            gen,
            state["row"],
            args.config,
            args.include_challenge_tests,
            args.test_timeout,
            args.memory_mb,
        )
        state["attempts"].append(eval_result)
        state["passed"] = bool(eval_result.get("passed"))
        state["final_attempt_id"] = 0
        state["last_eval"] = eval_result
    timing["test_execution_seconds"] += time.perf_counter() - exec_start
    passed_after_initial = sum(1 for task_id in active_ids if task_states[task_id]["passed"])
    print(
        f"[reflexion] Initial evaluation done: {passed_after_initial}/{num_tasks} passed.",
        flush=True,
    )

    # --- Round 1..max_retries: 仅对仍失败的题做 反馈 → 反思 → 重写 → 再测 ---
    for retry_round in range(1, args.max_retries + 1):
        failed_ids = [task_id for task_id in active_ids if not task_states[task_id]["passed"]]
        if not failed_ids:
            break
        print(
            f"[reflexion] Retry round {retry_round}/{args.max_retries}: "
            f"{len(failed_ids)} failed tasks remaining.",
            flush=True,
        )

        reflections: dict[int, str] = {}
        reflection_prompts: list[str] = []
        reflection_task_ids: list[int] = []

        # ① 压缩执行反馈；feedback 模式直接把反馈当「反思」文本，跳过 LLM
        for task_id in failed_ids:
            state = task_states[task_id]
            feedback = format_execution_feedback(
                state["last_eval"],
                max_failed_tests=args.max_failed_tests,
                max_feedback_chars=args.max_feedback_chars,
            )
            state["last_feedback"] = feedback

            if args.reflection_mode == "feedback":
                reflections[task_id] = feedback
                continue

            reflection_prompts.append(
                build_reflection_prompt(
                    task_prompt=state["prompt"],
                    code=state["last_eval"].get("code", ""),
                    feedback=feedback,
                )
            )
            reflection_task_ids.append(task_id)

        # ② llm 模式：批量生成口头反思（不写代码，max_reflection_tokens）
        if reflection_prompts:
            for start in range(0, len(reflection_task_ids), args.batch_size):
                batch_ids = reflection_task_ids[start : start + args.batch_size]
                batch_prompts = reflection_prompts[start : start + args.batch_size]
                completions, token_stats_list, elapsed = batch_generate(
                    batch_prompts,
                    tokenizer=tokenizer,
                    model=model,
                    torch=torch,
                    max_new_tokens=args.max_reflection_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    greedy=False,
                    apply_chat_template_fn=apply_chat_template,
                )
                timing["reflection_generation_seconds"] += elapsed
                timing["num_reflection_generations"] += len(batch_ids)
                _print_generation_progress(
                    phase="reflection",
                    done=min(start + len(batch_ids), len(reflection_task_ids)),
                    total=len(reflection_task_ids),
                    elapsed=elapsed,
                    retry_round=retry_round,
                )

                for task_id, completion, token_stats in zip(
                    batch_ids, completions, token_stats_list
                ):
                    reflections[task_id] = completion.strip()
                    gen = make_generation_record(
                        task_id=task_id,
                        phase="reflection",
                        attempt_id=retry_round,
                        prompt=build_reflection_prompt(
                            task_prompt=task_states[task_id]["prompt"],
                            code=task_states[task_id]["last_eval"].get("code", ""),
                            feedback=task_states[task_id]["last_feedback"],
                        ),
                        completion=completion,
                        code="",
                        token_stats=token_stats,
                        elapsed_seconds=elapsed / max(len(batch_ids), 1),
                        reflection=completion.strip(),
                    )
                    task_states[task_id]["generations"].append(gen)

        # ③ 用原题 + 失败代码 + 反思 构造重试写码 prompt
        retry_prompts: list[str] = []
        retry_task_ids: list[int] = []
        retry_prompt_by_task: dict[int, str] = {}
        for task_id in failed_ids:
            state = task_states[task_id]
            reflection = reflections[task_id]
            retry_prompt = build_retry_prompt(
                original_prompt=state["original_prompt"],
                code=state["last_eval"].get("code", ""),
                reflection=reflection,
            )
            retry_prompts.append(retry_prompt)
            retry_task_ids.append(task_id)
            retry_prompt_by_task[task_id] = retry_prompt
            state["last_reflection"] = reflection

        # ④ 批量重写代码
        for start in range(0, len(retry_task_ids), args.batch_size):
            batch_ids = retry_task_ids[start : start + args.batch_size]
            batch_prompts = retry_prompts[start : start + args.batch_size]
            completions, token_stats_list, elapsed = batch_generate(
                batch_prompts,
                tokenizer=tokenizer,
                model=model,
                torch=torch,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                greedy=False,
                apply_chat_template_fn=apply_chat_template,
            )
            timing["retry_generation_seconds"] += elapsed
            timing["num_retry_generations"] += len(batch_ids)
            _print_generation_progress(
                phase="retry",
                done=min(start + len(batch_ids), len(retry_task_ids)),
                total=len(retry_task_ids),
                elapsed=elapsed,
                retry_round=retry_round,
            )

            for task_id, completion, token_stats in zip(batch_ids, completions, token_stats_list):
                code = extract_candidate_code(completion)
                gen = make_generation_record(
                    task_id=task_id,
                    phase="retry",
                    attempt_id=retry_round,
                    prompt=retry_prompt_by_task[task_id],
                    completion=completion,
                    code=code,
                    token_stats=token_stats,
                    elapsed_seconds=elapsed / max(len(batch_ids), 1),
                    reflection=task_states[task_id]["last_reflection"],
                )
                task_states[task_id]["generations"].append(gen)
                task_states[task_id]["current_generation"] = gen

        # ⑤ 对本轮新代码再测；更新 passed / final_attempt_id
        exec_start = time.perf_counter()
        for task_id in failed_ids:
            state = task_states[task_id]
            gen = state["current_generation"]
            gen["feedback"] = state.get("last_feedback", "")
            eval_result = evaluate_attempt(
                gen,
                state["row"],
                args.config,
                args.include_challenge_tests,
                args.test_timeout,
                args.memory_mb,
            )
            state["attempts"].append(eval_result)
            state["passed"] = bool(eval_result.get("passed"))
            state["final_attempt_id"] = retry_round
            state["last_eval"] = eval_result
        timing["test_execution_seconds"] += time.perf_counter() - exec_start
        passed_now = sum(1 for task_id in active_ids if task_states[task_id]["passed"])
        print(
            f"[reflexion] After round {retry_round}: {passed_now}/{num_tasks} passed.",
            flush=True,
        )

    # 组装可落盘的 task_record（含全部 generations / attempts / 分阶段 token）
    task_records = []
    for row in eval_rows:
        task_id = int(row["task_id"])
        state = task_states[task_id]
        token_stats = summarize_task_generations(state["generations"])
        task_records.append(
            {
                "task_id": task_id,
                "prompt": state["prompt"],
                "reference_code": state.get("reference_code", ""),
                "num_attempts": len(state["attempts"]),
                "num_generations": len(state["generations"]),
                "passed": state["passed"],
                "final_attempt_id": state["final_attempt_id"],
                "attempts": state["attempts"],
                "generations": state["generations"],
                "token_stats": token_stats,
            }
        )

    return task_records, timing


def run_greedy_baseline(
    eval_rows: list[dict[str, Any]],
    prompts: list[str],
    model_path: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    """每题贪心解码一次，作为 pass@1_greedy 对照（不再反思重试）。

    返回 (greedy task_records, 累计 generate 墙钟秒数)；测例执行在 main 里单独做。
    """
    tokenizer, model, torch = load_model(model_path, args.trust_remote_code)
    generations_seconds = 0.0
    task_records = []

    for start in range(0, len(eval_rows), args.batch_size):
        batch_rows = eval_rows[start : start + args.batch_size]
        batch_prompts = prompts[start : start + args.batch_size]
        completions, token_stats_list, elapsed = batch_generate(
            batch_prompts,
            tokenizer=tokenizer,
            model=model,
            torch=torch,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            greedy=True,
            apply_chat_template_fn=apply_chat_template,
        )
        generations_seconds += elapsed

        for row, prompt, completion, token_stats in zip(
            batch_rows, batch_prompts, completions, token_stats_list
        ):
            task_id = int(row["task_id"])
            code = extract_candidate_code(completion)
            gen = make_generation_record(
                task_id=task_id,
                phase="greedy",
                attempt_id=0,
                prompt=prompt,
                completion=completion,
                code=code,
                token_stats=token_stats,
                elapsed_seconds=elapsed / max(len(batch_rows), 1),
            )
            task_records.append(
                {
                    "task_id": task_id,
                    "prompt": row_prompt(row, args.config),
                    "reference_code": row.get("code", ""),
                    "num_attempts": 1,
                    "generations": [gen],
                    "token_stats": summarize_task_generations([gen]),
                }
            )

    return task_records, generations_seconds


def build_final_cases(task_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """取每题最终 attempt（由 final_attempt_id 指向）作为报表用 case。

    策略标记为 reflexion_last_attempt：以最后一轮（通过或用尽重试）为准。
    """
    cases = []
    for record in task_records:
        attempts = record.get("attempts") or []
        if not attempts:
            continue
        final_attempt_id = int(record.get("final_attempt_id", len(attempts) - 1))
        final = attempts[min(final_attempt_id, len(attempts) - 1)]
        cases.append(
            {
                **final,
                "task_id": record["task_id"],
                "final_attempt_id": final_attempt_id,
                "num_attempts": record.get("num_attempts", len(attempts)),
                "selection": {
                    "strategy": "reflexion_last_attempt",
                    "final_attempt_id": final_attempt_id,
                },
            }
        )
    return cases


def build_metrics(
    *,
    args: argparse.Namespace,
    task_records: list[dict[str, Any]],
    final_cases: list[dict[str, Any]],
    greedy_cases: list[dict[str, Any]] | None,
    greedy_task_records: list[dict[str, Any]] | None,
    greedy_generation_seconds: float,
    loop_timing: dict[str, Any],
    total_seconds: float,
    records_path: Path,
) -> dict[str, Any]:
    """汇总 pass@1、相对 initial/greedy 的增益、token_cost、timing 等 metrics JSON。"""
    total = len(final_cases)
    passed = sum(1 for case in final_cases if case.get("passed"))
    syntax_ok = sum(1 for case in final_cases if case.get("syntax_ok"))
    total_tests = sum(case.get("total_tests", 0) for case in final_cases)
    passed_tests = sum(case.get("passed_tests", 0) for case in final_cases)

    # 仅看 attempt 0（initial），对比反思前后提升
    first_attempt_cases = [
        (record.get("attempts") or [{}])[0] for record in task_records if record.get("attempts")
    ]
    first_passed = sum(1 for case in first_attempt_cases if case.get("passed"))

    # 初始失败但最终通过的题数
    improved = 0
    for record in task_records:
        attempts = record.get("attempts") or []
        if len(attempts) >= 2 and not attempts[0].get("passed") and attempts[-1].get("passed"):
            improved += 1

    timing = summarize_reflexion_timing(
        num_tasks=total,
        max_retries=args.max_retries,
        total_seconds=total_seconds,
        model_load_seconds=loop_timing.get("model_load_seconds", 0.0),
        initial_generation_seconds=loop_timing.get("initial_generation_seconds", 0.0),
        reflection_generation_seconds=loop_timing.get("reflection_generation_seconds", 0.0),
        retry_generation_seconds=loop_timing.get("retry_generation_seconds", 0.0),
        test_execution_seconds=loop_timing.get("test_execution_seconds", 0.0),
        num_initial_generations=loop_timing.get("num_initial_generations", 0),
        num_reflection_generations=loop_timing.get("num_reflection_generations", 0),
        num_retry_generations=loop_timing.get("num_retry_generations", 0),
        greedy_generation_seconds=greedy_generation_seconds,
        greedy_num_generations=len(greedy_task_records or []),
        skipped_generation=args.skip_generation,
    )

    metrics: dict[str, Any] = {
        "benchmark": "MBPP",
        "method": "reflexion",
        "config": args.config,
        "split": args.split,
        "model_path": str(resolve_model_path(args.model_path)),
        "records_path": str(records_path),
        "num_tasks": total,
        "max_retries": args.max_retries,
        "reflection_mode": args.reflection_mode,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "pass_at_1_reflexion": passed / total if total else 0.0,
        "pass_at_1_initial": first_passed / total if total else 0.0,
        "syntax_pass_rate_reflexion": syntax_ok / total if total else 0.0,
        "avg_test_pass_rate_reflexion": passed_tests / total_tests if total_tests else 0.0,
        "passed_tasks_reflexion": passed,
        "passed_tasks_initial": first_passed,
        "tasks_improved_by_reflexion": improved,
        "reflexion_gain_over_initial": (passed - first_passed) / total if total else 0.0,
        "total_tests": total_tests,
        "passed_tests_reflexion": passed_tests,
        "prompt": {
            "mode": args.prompt_mode,
            "example_task_ids": [
                int(item) for item in args.prompt_task_ids.split(",") if item.strip()
            ],
        },
        "execution_note": (
            "Reflexion runs initial generation, evaluates code, then on failure builds "
            "execution feedback, optionally asks the model for a reflection, and retries "
            "with the reflection appended to the prompt."
        ),
        "token_cost": summarize_reflexion_token_cost(
            task_records,
            final_cases=final_cases,
            greedy_task_records=greedy_task_records,
            max_retries=args.max_retries,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
        ),
        "timing": timing,
    }

    if greedy_cases is not None:
        greedy_passed = sum(1 for case in greedy_cases if case.get("passed"))
        greedy_rate = greedy_passed / total if total else 0.0
        reflexion_rate = metrics["pass_at_1_reflexion"]
        metrics.update(
            {
                "pass_at_1_greedy": greedy_rate,
                "passed_tasks_greedy": greedy_passed,
                "reflexion_gain_over_greedy": reflexion_rate - greedy_rate,
            }
        )

    return metrics


def read_task_records(path: Path) -> list[dict[str, Any]]:
    """从已保存的 jsonl 读取 task_records（配合 --skip_generation）。"""
    return read_jsonl(path)


def main() -> None:
    """入口：准备数据 → 跑 Reflexion（或复用 records）→ 可选 greedy → 写 metrics。"""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_model_path(args.model_path)
    records_path = args.records_path or (args.output_dir / "mbpp_reflexion_records.jsonl")

    # few-shot 示例来自 prompt split；评测行来自指定 split，可 start_index/limit 切片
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

    total_start = time.perf_counter()
    loop_timing: dict[str, Any] = {}
    greedy_task_records = None
    greedy_cases = None
    greedy_generation_seconds = 0.0

    if args.skip_generation:
        # 离线模式：不重新 generate，用文本回填缺失 token 后重算报表
        task_records = read_task_records(records_path)
        tokenizer = load_tokenizer(model_path, args.trust_remote_code)
        for record in task_records:
            attach_token_stats_from_text(
                record.get("generations", []),
                tokenizer,
                apply_chat_template_fn=apply_chat_template,
            )
            record["token_stats"] = summarize_task_generations(record.get("generations", []))
    else:
        task_records, loop_timing = run_reflexion_loop(
            eval_rows,
            prompts,
            model_path,
            args,
        )
        save_jsonl(records_path, task_records)

    final_cases = build_final_cases(task_records)
    save_jsonl(args.output_dir / "mbpp_cases_reflexion.jsonl", final_cases)
    save_jsonl(args.output_dir / "mbpp_attempts_reflexion.jsonl", task_records)

    # 可选：同设定下 greedy 单次解码，用于 gain_over_greedy
    if args.run_greedy_baseline and not args.skip_generation:
        greedy_task_records, greedy_generation_seconds = run_greedy_baseline(
            eval_rows,
            prompts,
            model_path,
            args,
        )
        greedy_cases = []
        for record, row in zip(greedy_task_records, eval_rows):
            gen = record["generations"][0]
            greedy_cases.append(
                evaluate_attempt(
                    gen,
                    row,
                    args.config,
                    args.include_challenge_tests,
                    args.test_timeout,
                    args.memory_mb,
                )
            )
        save_jsonl(args.output_dir / "mbpp_cases_greedy.jsonl", greedy_cases)

    total_seconds = time.perf_counter() - total_start

    metrics = build_metrics(
        args=args,
        task_records=task_records,
        final_cases=final_cases,
        greedy_cases=greedy_cases,
        greedy_task_records=greedy_task_records,
        greedy_generation_seconds=greedy_generation_seconds,
        loop_timing=loop_timing,
        total_seconds=total_seconds,
        records_path=records_path,
    )
    save_json(args.output_dir / "mbpp_metrics_reflexion.json", metrics)
    save_json(args.output_dir / "token_cost.json", metrics["token_cost"])
    save_json(args.output_dir / "timing.json", metrics["timing"])
    save_jsonl(
        args.output_dir / "mbpp_token_cost_per_task.jsonl",
        build_per_task_reflexion_records(task_records),
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote records to {records_path}")
    print(f"Wrote metrics to {args.output_dir / 'mbpp_metrics_reflexion.json'}")
    print(f"Wrote token cost to {args.output_dir / 'token_cost.json'}")
    print(f"Wrote timing to {args.output_dir / 'timing.json'}")
    _print_cost_summary(metrics)


def _print_cost_summary(metrics: dict[str, Any]) -> None:
    """在 stdout 打印 token / 阶段拆分 / 耗时（及可选美元估价）的一行摘要。"""
    token_cost = metrics.get("token_cost", {})
    timing = metrics.get("timing", {})
    generation = token_cost.get("generation", {})
    print(
        "Token cost summary: "
        f"total={generation.get('total_tokens', 0)} "
        f"(in={generation.get('input_tokens', 0)}, out={generation.get('output_tokens', 0)}); "
        f"generations={generation.get('num_generations', 0)}"
    )
    by_phase = token_cost.get("by_phase") or {}
    if by_phase:
        parts = [
            f"{phase}={bucket.get('total_tokens', 0)}"
            for phase, bucket in sorted(by_phase.items())
        ]
        print("Tokens by phase: " + ", ".join(parts))
    print(
        "Timing summary: "
        f"total={timing.get('total_seconds', 0)}s, "
        f"generation={timing.get('generation_seconds', 0)}s, "
        f"tests={timing.get('test_execution_seconds', 0)}s, "
        f"avg_per_task={timing.get('avg_seconds_per_task', 0)}s"
    )
    estimated = token_cost.get("estimated_cost_usd")
    if estimated and estimated.get("generation"):
        print(f"Estimated USD: ${estimated['generation'].get('total_cost_usd', 0.0):.4f}")


if __name__ == "__main__":
    main()
