"""Reflexion helpers for MBPP code generation.

Reflexion（口头反思再重写）流水线大致为：
  1. 生成初始代码并执行测例
  2. 失败时把语法/测试反馈压成短文本
  3. （可选）让模型只写自然语言反思，不写代码
  4. 带着反思与旧代码再生成修正版，重复直到通过或达到 max_retries

本模块提供反馈格式化、反思/重试 prompt、批量生成与 token/耗时汇总；
端到端评测循环在 mbpp_eval_reflexion.py 中编排。
"""

from __future__ import annotations

import ast
import re
import time
from typing import Any

from token_stats import count_sample_generation_tokens, count_text_tokens


# 反思阶段：要求模型分析失败原因并给出修复思路，禁止再输出代码
REFLECTION_INSTRUCTION = (
    "You are reviewing a failed Python solution. Analyze what went wrong and "
    "outline how to fix it. Write 3-6 concise sentences. Do not write code."
)

# 重试阶段：在原题 prompt 上附加“参考反思，重写代码”
RETRY_INSTRUCTION = (
    "Your previous attempt failed. Use the reflection below to write corrected "
    "Python code that passes all tests."
)


def clean_text(value: Any) -> str:
    """统一换行并去掉首尾空白，便于拼接 prompt / 比较。"""
    return str(value or "").replace("\r\n", "\n").strip()


def truncate_text(text: str, limit: int) -> str:
    """超长反馈截断，防止 reflection/retry 上下文膨胀。"""
    if limit <= 0 or len(text) <= limit:
        return text
    keep = max(0, limit - 80)
    return text[:keep].rstrip() + "\n... [truncated]"


def get_syntax_error(code: str) -> str:
    """用 ast.parse 检查语法；合法返回空串，否则返回可读的 SyntaxError 摘要。"""
    if not clean_text(code):
        return "Empty code block."
    try:
        ast.parse(code)
        return ""
    except SyntaxError as exc:
        location = f"line {exc.lineno}" if exc.lineno else "unknown location"
        message = exc.msg or "invalid syntax"
        return f"SyntaxError at {location}: {message}"


def compact_traceback(stderr: str) -> str:
    """从 stderr 提炼 assert / Error / File...line 等关键行，最多保留末尾 8 行。

    完整 traceback 往往很长且含无关噪声，压缩后更适合塞进反思 prompt。
    """
    stderr = clean_text(stderr)
    if not stderr:
        return ""
    lines = stderr.splitlines()
    useful: list[str] = []
    for line in lines:
        stripped = line.strip()
        if (
            stripped.startswith("assert ")
            or stripped.endswith("Error")
            or "Error:" in stripped
            or "AssertionError" in stripped
            or "SyntaxError:" in stripped
            or re.match(r"File .*, line \d+", stripped)
        ):
            useful.append(line)
    return "\n".join(useful[-8:]) if useful else stderr


def classify_error(eval_result: dict[str, Any]) -> str:
    """把执行结果粗分为错误类别，写入反馈摘要供模型快速定位问题类型。"""
    if not eval_result.get("syntax_ok", True):
        return "syntax_error"
    stderr = "\n".join(
        clean_text(result.get("stderr"))
        for result in eval_result.get("test_results", [])
    )
    if "NameError" in stderr:
        return "name_error"
    if "AssertionError" in stderr:
        return "assertion_failure"
    if "TypeError" in stderr:
        return "type_error"
    if "IndexError" in stderr:
        return "index_error"
    if "ValueError" in stderr:
        return "value_error"
    if "timeout" in stderr.lower():
        return "timeout"
    if stderr.strip():
        return "runtime_error"
    return "failed"


def format_execution_feedback(
    eval_result: dict[str, Any],
    *,
    max_failed_tests: int = 3,
    max_feedback_chars: int = 2400,
) -> str:
    """把语法/测试失败整理成紧凑反馈块，供反思与日志使用。

    结构：总览（通过数 + 错误类别）→ 语法信息（若有）→ 最多若干条失败测例的
    error_type / stdout / 压缩 stderr。无细节时给兜底说明。
    """
    chunks: list[str] = []

    if not eval_result.get("syntax_ok", True):
        syntax_msg = eval_result.get("syntax_error") or get_syntax_error(
            eval_result.get("code", "")
        )
        if syntax_msg:
            chunks.append(f"Syntax check failed:\n{syntax_msg}")

    results = eval_result.get("test_results") or []
    failed = [result for result in results if not result.get("passed")]
    # 优先报失败测例；若列表为空则退回前几条结果（少见兜底）
    selected = failed[:max_failed_tests] if failed else results[:max_failed_tests]

    for idx, result in enumerate(selected, start=1):
        error_type = clean_text(result.get("error_type")) or "unknown"
        stdout = clean_text(result.get("stdout"))
        stderr = compact_traceback(clean_text(result.get("stderr")))
        parts = [f"Test {idx}: {error_type}"]
        if stdout:
            parts.append("stdout:\n" + stdout)
        if stderr:
            parts.append("stderr:\n" + stderr)
        chunks.append("\n".join(parts))

    if not chunks:
        chunks.append("The candidate did not pass evaluation, but no traceback was captured.")

    summary = (
        f"Passed {eval_result.get('passed_tests', 0)} / "
        f"{eval_result.get('total_tests', 0)} tests. "
        f"Error category: {classify_error(eval_result)}."
    )
    feedback = summary + "\n\n" + "\n\n---\n\n".join(chunks)
    return truncate_text(feedback, max_feedback_chars)


def build_reflection_prompt(
    *,
    task_prompt: str,
    code: str,
    feedback: str,
) -> str:
    """构造“只写反思、不写代码”的 prompt：题目 + 提交代码 + 执行反馈。"""
    return (
        f"{REFLECTION_INSTRUCTION}\n\n"
        "### Task\n"
        f"{task_prompt}\n\n"
        "### Submitted Code\n"
        "```python\n"
        f"{clean_text(code)}\n"
        "```\n\n"
        "### Execution Feedback\n"
        f"{feedback}\n\n"
        "### Reflection\n"
    )


def strip_begin_marker(prompt: str) -> str:
    """去掉原题 prompt 末尾的 [BEGIN]，便于在中间插入反思后再重新挂上 [BEGIN]。"""
    text = clean_text(prompt)
    if text.endswith("[BEGIN]"):
        return text[: -len("[BEGIN]")].rstrip()
    return text


def build_retry_prompt(
    *,
    original_prompt: str,
    code: str,
    reflection: str,
) -> str:
    """构造重试写码 prompt：原题 + 失败代码 + 反思文案，并以 [BEGIN] 引导代码输出。"""
    base = strip_begin_marker(original_prompt)
    return (
        f"{base}\n\n"
        f"{RETRY_INSTRUCTION}\n\n"
        "### Previous Code\n"
        "```python\n"
        f"{clean_text(code)}\n"
        "```\n\n"
        "### Reflection\n"
        f"{clean_text(reflection)}\n\n"
        "Write the corrected Python code.\n"
        "[BEGIN]\n"
    )


def make_generation_record(
    *,
    task_id: int,
    phase: str,
    attempt_id: int,
    prompt: str,
    completion: str,
    code: str,
    token_stats: dict[str, int],
    elapsed_seconds: float,
    reflection: str = "",
) -> dict[str, Any]:
    """单次 LLM 调用的结构化记录。

    phase 通常为 initial / reflection / retry，用于按阶段统计 token 与耗时。
    """
    return {
        "task_id": task_id,
        "phase": phase,
        "attempt_id": attempt_id,
        "prompt": prompt,
        "completion": completion,
        "code": code,
        "reflection": reflection,
        "input_tokens": token_stats["input_tokens"],
        "output_tokens": token_stats["output_tokens"],
        "total_tokens": token_stats["total_tokens"],
        "elapsed_seconds": round(elapsed_seconds, 4),
    }


def batch_generate(
    prompts: list[str],
    *,
    tokenizer: Any,
    model: Any,
    torch: Any,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    greedy: bool,
    apply_chat_template_fn,
) -> tuple[list[str], list[dict[str, int]], float]:
    """对一批 prompt 各生成一条 completion。

    返回 (文本列表, 每条 token 统计, 本批 generate 墙钟时间)。
    初始写码 / 反思 / 重试都复用此函数；greedy=True 时关闭采样。
    """
    if not prompts:
        return [], [], 0.0

    rendered = [apply_chat_template_fn(tokenizer, prompt) for prompt in prompts]
    inputs = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    prompt_width = inputs["input_ids"].shape[1]
    attention_mask = inputs.get("attention_mask")

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": not greedy,
        "num_beams": 1,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if not greedy:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)
    elapsed = time.perf_counter() - start

    completions: list[str] = []
    token_stats_list: list[dict[str, int]] = []
    for offset, output in enumerate(output_ids):
        # 只解码新增 token，不含 prompt 部分
        completion = tokenizer.decode(output[prompt_width:], skip_special_tokens=True)
        token_stats = count_sample_generation_tokens(
            attention_mask_row=attention_mask[offset],
            output_ids_row=output,
            prompt_width=prompt_width,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        completions.append(completion)
        token_stats_list.append(token_stats)
    return completions, token_stats_list, elapsed


def summarize_task_generations(generations: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总单题所有 LLM 调用的 token，并按 phase 分桶。"""
    input_tokens = sum(int(item.get("input_tokens", 0)) for item in generations)
    output_tokens = sum(int(item.get("output_tokens", 0)) for item in generations)
    total_tokens = sum(int(item.get("total_tokens", 0)) for item in generations)
    by_phase: dict[str, dict[str, int]] = {}
    for item in generations:
        phase = str(item.get("phase", "unknown"))
        bucket = by_phase.setdefault(
            phase,
            {"count": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "seconds": 0.0},
        )
        bucket["count"] += 1
        bucket["input_tokens"] += int(item.get("input_tokens", 0))
        bucket["output_tokens"] += int(item.get("output_tokens", 0))
        bucket["total_tokens"] += int(item.get("total_tokens", 0))
        bucket["seconds"] += float(item.get("elapsed_seconds", 0.0))

    return {
        "num_generations": len(generations),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "by_phase": by_phase,
    }


def summarize_reflexion_token_cost(
    task_records: list[dict[str, Any]],
    *,
    final_cases: list[dict[str, Any]] | None = None,
    greedy_task_records: list[dict[str, Any]] | None = None,
    max_retries: int,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
) -> dict[str, Any]:
    """汇总整次 Reflexion 评测的 token 成本。

    计入所有阶段（initial + reflection + retry）；可选对比 greedy baseline、
    估算美元成本，以及仅最终答案那一轮的 token（final_answer）。
    """
    num_tasks = len(task_records)
    if num_tasks == 0:
        return {
            "method": "reflexion",
            "num_tasks": 0,
            "max_retries": max_retries,
            "generation": _empty_reflexion_block(),
            "per_task_avg_generation": _empty_reflexion_block(),
            "by_phase": {},
            "final_answer": None,
            "greedy": None,
            "reflexion_over_greedy_total_ratio": None,
            "estimated_cost_usd": None,
        }

    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "num_generations": 0}
    phase_totals: dict[str, dict[str, Any]] = {}
    for record in task_records:
        stats = record.get("token_stats") or summarize_task_generations(record.get("generations", []))
        totals["input_tokens"] += int(stats.get("input_tokens", 0))
        totals["output_tokens"] += int(stats.get("output_tokens", 0))
        totals["total_tokens"] += int(stats.get("total_tokens", 0))
        totals["num_generations"] += int(stats.get("num_generations", 0))
        for phase, bucket in (stats.get("by_phase") or {}).items():
            entry = phase_totals.setdefault(
                phase,
                {"count": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "seconds": 0.0},
            )
            entry["count"] += int(bucket.get("count", 0))
            entry["input_tokens"] += int(bucket.get("input_tokens", 0))
            entry["output_tokens"] += int(bucket.get("output_tokens", 0))
            entry["total_tokens"] += int(bucket.get("total_tokens", 0))
            entry["seconds"] += float(bucket.get("seconds", 0.0))

    generation_block = _finalize_reflexion_block(totals, num_tasks)
    per_task_avg = _divide_reflexion_block(totals, num_tasks)

    # 仅统计最终提交那条的 token（不计反思/中间尝试），便于和“答一次”对比
    final_block = None
    if final_cases:
        final_totals = {
            "input_tokens": sum(int(case.get("input_tokens", 0)) for case in final_cases),
            "output_tokens": sum(int(case.get("output_tokens", 0)) for case in final_cases),
            "total_tokens": sum(int(case.get("total_tokens", 0)) for case in final_cases),
            "num_generations": len(final_cases),
        }
        final_block = _finalize_reflexion_block(final_totals, len(final_cases))

    greedy_totals = None
    ratio = None
    if greedy_task_records:
        greedy_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "num_generations": 0}
        for record in greedy_task_records:
            stats = record.get("token_stats") or summarize_task_generations(record.get("generations", []))
            greedy_totals["input_tokens"] += int(stats.get("input_tokens", 0))
            greedy_totals["output_tokens"] += int(stats.get("output_tokens", 0))
            greedy_totals["total_tokens"] += int(stats.get("total_tokens", 0))
            greedy_totals["num_generations"] += int(stats.get("num_generations", 0))
        if greedy_totals["total_tokens"] > 0:
            ratio = totals["total_tokens"] / greedy_totals["total_tokens"]

    estimated = None
    if input_price_per_1m > 0.0 or output_price_per_1m > 0.0:
        input_cost = totals["input_tokens"] * input_price_per_1m / 1_000_000
        output_cost = totals["output_tokens"] * output_price_per_1m / 1_000_000
        estimated = {
            "generation": {
                "input_cost_usd": input_cost,
                "output_cost_usd": output_cost,
                "total_cost_usd": input_cost + output_cost,
            }
        }

    return {
        "method": "reflexion",
        "num_tasks": num_tasks,
        "max_retries": max_retries,
        "num_generations": totals["num_generations"],
        "generation": generation_block,
        "per_task_avg_generation": per_task_avg,
        "by_phase": phase_totals,
        "final_answer": final_block,
        "greedy": greedy_totals,
        "reflexion_over_greedy_total_ratio": ratio,
        "estimated_cost_usd": estimated,
        "note": (
            "Reflexion counts every LLM call: initial code, optional reflection, and "
            "each retry. Reflection phase tokens are included in generation totals."
        ),
    }


def build_per_task_reflexion_records(task_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """导出每题精简记录（尝试次数、是否通过、分阶段 token），写入报表用。"""
    rows = []
    for record in task_records:
        stats = record.get("token_stats") or summarize_task_generations(record.get("generations", []))
        rows.append(
            {
                "task_id": int(record["task_id"]),
                "num_attempts": int(record.get("num_attempts", 0)),
                "num_generations": int(stats.get("num_generations", 0)),
                "passed": bool(record.get("passed")),
                "final_attempt_id": record.get("final_attempt_id"),
                "generation": {
                    "input_tokens": int(stats.get("input_tokens", 0)),
                    "output_tokens": int(stats.get("output_tokens", 0)),
                    "total_tokens": int(stats.get("total_tokens", 0)),
                },
                "by_phase": stats.get("by_phase", {}),
            }
        )
    return rows


def summarize_reflexion_timing(
    *,
    num_tasks: int,
    max_retries: int,
    total_seconds: float,
    model_load_seconds: float,
    initial_generation_seconds: float,
    reflection_generation_seconds: float,
    retry_generation_seconds: float,
    test_execution_seconds: float,
    num_initial_generations: int,
    num_reflection_generations: int,
    num_retry_generations: int,
    greedy_generation_seconds: float = 0.0,
    greedy_num_generations: int = 0,
    skipped_generation: bool = False,
) -> dict[str, Any]:
    """汇总端到端耗时，并拆成 initial / reflection / retry / 测例执行等阶段。

    total_seconds 为整次评测墙钟；accounted_seconds 为可归因分项之和，
    二者差值记入 unaccounted_seconds（如 I/O、Python 调度开销等）。
    """
    generation_seconds = (
        initial_generation_seconds + reflection_generation_seconds + retry_generation_seconds
    )
    accounted = (
        model_load_seconds
        + generation_seconds
        + test_execution_seconds
        + greedy_generation_seconds
    )
    return {
        "method": "reflexion",
        "num_tasks": num_tasks,
        "max_retries": max_retries,
        "skipped_generation": skipped_generation,
        "total_seconds": round(total_seconds, 3),
        "accounted_seconds": round(accounted, 3),
        "unaccounted_seconds": round(max(0.0, total_seconds - accounted), 3),
        "model_load_seconds": round(model_load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "test_execution_seconds": round(test_execution_seconds, 3),
        "avg_seconds_per_task": round(total_seconds / num_tasks, 4) if num_tasks else 0.0,
        "phases": {
            "initial": _phase_timing(initial_generation_seconds, num_initial_generations, num_tasks),
            "reflection": _phase_timing(
                reflection_generation_seconds, num_reflection_generations, num_tasks
            ),
            "retry": _phase_timing(retry_generation_seconds, num_retry_generations, num_tasks),
        },
        "greedy": {
            "generation_seconds": round(greedy_generation_seconds, 3),
            "num_generations": greedy_num_generations,
        }
        if greedy_num_generations > 0 or greedy_generation_seconds > 0
        else None,
        "reflexion_over_greedy_generation_ratio": (
            generation_seconds / greedy_generation_seconds
            if greedy_generation_seconds > 0
            else None
        ),
        "note": (
            "total_seconds is end-to-end wall time. generation_seconds sums initial, "
            "reflection, and retry model.generate calls. test_execution_seconds covers "
            "subprocess asserts for every attempt."
        ),
    }


def attach_token_stats_from_text(
    generations: list[dict[str, Any]],
    tokenizer: Any,
    *,
    apply_chat_template_fn=None,
) -> None:
    """跳过生成、复用落盘记录时：用 prompt/completion 文本回填缺失的 token 统计（原地更新）。"""
    for item in generations:
        if all(key in item for key in ("input_tokens", "output_tokens", "total_tokens")):
            continue
        stats = count_text_tokens(
            tokenizer,
            item.get("prompt", ""),
            item.get("completion", ""),
            apply_chat_template_fn=apply_chat_template_fn,
        )
        item.update(stats)


def _phase_timing(seconds: float, num_generations: int, num_tasks: int) -> dict[str, float]:
    """单阶段耗时的人均/次均指标。"""
    return {
        "seconds": round(seconds, 3),
        "num_generations": num_generations,
        "seconds_per_generation": round(seconds / num_generations, 4) if num_generations else 0.0,
        "seconds_per_task": round(seconds / num_tasks, 4) if num_tasks else 0.0,
    }


def _empty_reflexion_block() -> dict[str, float]:
    """空评测时返回零值 token 块。"""
    return {
        "num_generations": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "avg_input_tokens_per_task": 0.0,
        "avg_output_tokens_per_task": 0.0,
        "avg_total_tokens_per_task": 0.0,
    }


def _finalize_reflexion_block(totals: dict[str, Any], num_tasks: int) -> dict[str, Any]:
    """totals → 带每题平均的 generation 汇总块。"""
    return {
        "num_generations": int(totals.get("num_generations", 0)),
        "input_tokens": int(totals.get("input_tokens", 0)),
        "output_tokens": int(totals.get("output_tokens", 0)),
        "total_tokens": int(totals.get("total_tokens", 0)),
        "avg_input_tokens_per_task": totals["input_tokens"] / num_tasks if num_tasks else 0.0,
        "avg_output_tokens_per_task": totals["output_tokens"] / num_tasks if num_tasks else 0.0,
        "avg_total_tokens_per_task": totals["total_tokens"] / num_tasks if num_tasks else 0.0,
    }


def _divide_reflexion_block(totals: dict[str, Any], divisor: int) -> dict[str, float]:
    """把总量除以任务数（或其它 divisor），得到 per-task 平均视图。"""
    if divisor <= 0:
        return _empty_reflexion_block()
    return {
        "num_generations": totals.get("num_generations", 0) / divisor,
        "input_tokens": totals["input_tokens"] / divisor,
        "output_tokens": totals["output_tokens"] / divisor,
        "total_tokens": totals["total_tokens"] / divisor,
        "avg_input_tokens_per_task": totals["input_tokens"] / divisor,
        "avg_output_tokens_per_task": totals["output_tokens"] / divisor,
        "avg_total_tokens_per_task": totals["total_tokens"] / divisor,
    }
