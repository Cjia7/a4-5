"""多样本推理（SC / Best-of-N / Reflexion）的 Token 用量统计模块。

在评测或离线回填时统计：
  - 单条生成的 input / output / total tokens
  - 按任务汇总、按最终选中答案统计的有效成本
  - 相对 greedy 基线的倍数，以及可选的美元计价

被 ``mbpp_eval_sc.py`` / ``mbpp_eval_bon.py`` 在线统计调用，
也被 ``count_tokens.py`` 从已保存 samples 离线回填时使用。
"""

from __future__ import annotations

from typing import Any

# 命令行 / 脚本中的短别名 → 内部规范方法名
METHOD_ALIASES = {
    "sc": "self_consistency",
    "bon": "best_of_n",
    "reflexion": "reflexion",
    "self_consistency": "self_consistency",
    "best_of_n": "best_of_n",
}


def count_sample_generation_tokens(
    *,
    attention_mask_row: Any,
    output_ids_row: Any,
    prompt_width: int,
    pad_token_id: int | None,
    eos_token_id: int | None,
) -> dict[str, int]:
    """从一次 generate 的 tensor 行统计单条样本的 token 数。

    Args:
        attention_mask_row: 该样本 prompt 侧的 attention mask（非 pad 位置为 1）。
        output_ids_row: 含 prompt+生成 的完整 token id 序列。
        prompt_width: prompt 占位长度；之后才计为 output。
        pad_token_id / eos_token_id: 遇到 eos 停止计数；跳过 pad。

    Returns:
        含 input_tokens、output_tokens、total_tokens 的字典。
    """
    input_tokens = int(attention_mask_row.sum().item())

    output_tokens = 0
    for token_id in output_ids_row[prompt_width:]:
        tid = int(token_id.item())
        if eos_token_id is not None and tid == eos_token_id:
            break
        if pad_token_id is not None and tid == pad_token_id:
            continue
        output_tokens += 1

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def count_text_tokens(
    tokenizer: Any,
    prompt: str,
    completion: str,
    *,
    apply_chat_template_fn=None,
) -> dict[str, int]:
    """从已保存的 prompt/completion 文本用 tokenizer 估算 token 用量。

    用于离线回填：samples 文件里没有在线统计时的 tensor 字段。
    若提供 apply_chat_template_fn，会先把裸 prompt 套成与训练一致的 chat 模板再编码。
    """
    prompt_text = str(prompt or "")
    if apply_chat_template_fn is not None:
        prompt_text = apply_chat_template_fn(tokenizer, prompt_text)
    completion_text = str(completion or "")
    input_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))
    output_tokens = len(tokenizer.encode(completion_text, add_special_tokens=False))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def attach_token_stats_to_task_records(
    task_records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    apply_chat_template_fn=None,
) -> list[dict[str, Any]]:
    """为每条 task 记录补齐缺失的 per-sample / per-task token 统计。

    已有 input/output/total 字段的样本直接复用；否则用文本重新 tokenize。
    同时写入 record["token_stats"] 作为该题全部样本的合计与均值。
    """
    for record in task_records:
        task_input = 0
        task_output = 0
        task_total = 0
        for sample in record.get("samples", []):
            if all(key in sample for key in ("input_tokens", "output_tokens", "total_tokens")):
                token_stats = {
                    "input_tokens": int(sample["input_tokens"]),
                    "output_tokens": int(sample["output_tokens"]),
                    "total_tokens": int(sample["total_tokens"]),
                }
            else:
                token_stats = count_text_tokens(
                    tokenizer,
                    sample.get("prompt", record.get("prompt", "")),
                    sample.get("completion", ""),
                    apply_chat_template_fn=apply_chat_template_fn,
                )
                sample.update(token_stats)

            task_input += token_stats["input_tokens"]
            task_output += token_stats["output_tokens"]
            task_total += token_stats["total_tokens"]

        record["token_stats"] = {
            "num_samples": len(record.get("samples", [])),
            "input_tokens": task_input,
            "output_tokens": task_output,
            "total_tokens": task_total,
            "avg_input_tokens_per_sample": task_input / len(record["samples"]) if record["samples"] else 0.0,
            "avg_output_tokens_per_sample": task_output / len(record["samples"]) if record["samples"] else 0.0,
            "avg_total_tokens_per_sample": task_total / len(record["samples"]) if record["samples"] else 0.0,
        }
    return task_records


def _normalize_method(method: str) -> str:
    """将 sc/bon 等别名规范为内部方法名；未知则抛错。"""
    normalized = METHOD_ALIASES.get(method, method)
    if normalized not in {"self_consistency", "best_of_n", "reflexion"}:
        raise ValueError(f"Unknown inference method for token stats: {method}")
    return normalized


def _token_fields(record: dict[str, Any]) -> dict[str, int]:
    """从任意记录中抽取三项 token 字段，缺省为 0。"""
    return {
        "input_tokens": int(record.get("input_tokens", 0)),
        "output_tokens": int(record.get("output_tokens", 0)),
        "total_tokens": int(record.get("total_tokens", 0)),
    }


def _sum_token_fields(records: list[dict[str, Any]]) -> dict[str, int]:
    """对多条记录的三项 token 字段求和。"""
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for record in records:
        fields = _token_fields(record)
        for key in totals:
            totals[key] += fields[key]
    return totals


def _finalize_token_block(
    totals: dict[str, int],
    *,
    num_items: int,
    num_generations: int | None = None,
) -> dict[str, Any]:
    """把合计 token 转成带每 item / 每 generation 均值的统计块。"""
    generations = num_generations if num_generations is not None else num_items
    return {
        "num_items": num_items,
        "num_generations": generations,
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "total_tokens": totals["total_tokens"],
        "avg_input_tokens_per_item": totals["input_tokens"] / num_items if num_items else 0.0,
        "avg_output_tokens_per_item": totals["output_tokens"] / num_items if num_items else 0.0,
        "avg_total_tokens_per_item": totals["total_tokens"] / num_items if num_items else 0.0,
        "avg_input_tokens_per_generation": totals["input_tokens"] / generations if generations else 0.0,
        "avg_output_tokens_per_generation": totals["output_tokens"] / generations if generations else 0.0,
        "avg_total_tokens_per_generation": totals["total_tokens"] / generations if generations else 0.0,
    }


def _estimate_monetary_cost(
    totals: dict[str, int],
    *,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> dict[str, float] | None:
    """按每百万 token 单价估算美元成本；两侧价格都 ≤0 时返回 None。"""
    if input_price_per_1m <= 0.0 and output_price_per_1m <= 0.0:
        return None
    input_cost = totals["input_tokens"] * input_price_per_1m / 1_000_000
    output_cost = totals["output_tokens"] * output_price_per_1m / 1_000_000
    return {
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": input_cost + output_cost,
        "input_price_per_1m_tokens": input_price_per_1m,
        "output_price_per_1m_tokens": output_price_per_1m,
    }


def summarize_selected_token_cost(selected_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """只统计每题最终被选中的那一条答案的 token 成本（有效 serving 成本）。"""
    totals = _sum_token_fields(selected_cases)
    return _finalize_token_block(totals, num_items=len(selected_cases))


def summarize_wasted_token_cost(
    generation_totals: dict[str, int],
    selected_totals: dict[str, int],
) -> dict[str, Any]:
    """生成总量减去选中答案后的“浪费” token，并给出浪费比例。"""
    wasted_output = max(0, generation_totals["output_tokens"] - selected_totals["output_tokens"])
    wasted_input = max(0, generation_totals["input_tokens"] - selected_totals["input_tokens"])
    wasted_total = wasted_output + wasted_input
    return {
        "input_tokens": wasted_input,
        "output_tokens": wasted_output,
        "total_tokens": wasted_total,
        "output_waste_ratio": (
            wasted_output / generation_totals["output_tokens"]
            if generation_totals["output_tokens"] > 0
            else 0.0
        ),
        "total_waste_ratio": (
            wasted_total / generation_totals["total_tokens"]
            if generation_totals["total_tokens"] > 0
            else 0.0
        ),
    }


def build_per_task_token_records(
    task_records: list[dict[str, Any]],
    selected_cases: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按任务输出 generation / selected / wasted 明细，便于检查或下游计费。"""
    selected_by_task = {
        int(case["task_id"]): case for case in (selected_cases or [])
    }
    rows = []
    for record in task_records:
        task_id = int(record["task_id"])
        task_stats = record.get("token_stats") or {}
        selected = selected_by_task.get(task_id)
        selected_tokens = _token_fields(selected) if selected else {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        generation_tokens = {
            "input_tokens": int(task_stats.get("input_tokens", 0)),
            "output_tokens": int(task_stats.get("output_tokens", 0)),
            "total_tokens": int(task_stats.get("total_tokens", 0)),
        }
        if not generation_tokens["total_tokens"]:
            generation_tokens = _sum_token_fields(record.get("samples", []))

        wasted = summarize_wasted_token_cost(generation_tokens, selected_tokens)
        rows.append(
            {
                "task_id": task_id,
                "num_samples": int(record.get("num_samples", len(record.get("samples", [])))),
                "generation": generation_tokens,
                "selected": selected_tokens,
                "wasted": {
                    "input_tokens": wasted["input_tokens"],
                    "output_tokens": wasted["output_tokens"],
                    "total_tokens": wasted["total_tokens"],
                },
                "selected_sample_id": selected.get("sample_id") if selected else None,
            }
        )
    return rows


def summarize_token_cost(
    task_records: list[dict[str, Any]],
    *,
    num_samples: int,
    greedy_task_records: list[dict[str, Any]] | None = None,
    method: str = "sc",
    selected_cases: list[dict[str, Any]] | None = None,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
) -> dict[str, Any]:
    """汇总全数据集的 token 用量与可选货币成本。

    输出中：
      - generation: 所有采样路径合计（input 随 num_samples 放大）
      - selected / wasted: 若提供选中 cases，则给有效成本与浪费
      - greedy / multi_sample_over_greedy_*: 与单条 greedy 基线对比
      - sc / per_task_avg_sc: 兼容旧 SC 脚本的别名字段
    """
    normalized_method = _normalize_method(method)
    num_tasks = len(task_records)
    if num_tasks == 0:
        empty = _empty_split_stats()
        return {
            "method": normalized_method,
            "num_tasks": 0,
            "num_samples_per_task": num_samples,
            "generation": empty,
            "per_task_avg_generation": empty,
            "selected": None,
            "wasted": None,
            "greedy": None,
            "per_task_avg_greedy": None,
            "multi_sample_over_greedy_total_ratio": None,
            "multi_sample_over_greedy_per_task_ratio": None,
            "estimated_cost_usd": None,
            "sc": empty,
            "per_task_avg_sc": empty,
            "sc_over_greedy_total_ratio": None,
            "sc_over_greedy_per_task_ratio": None,
        }

    generation_totals = _sum_task_records(task_records)
    generation_block = _finalize_token_block(
        {
            "input_tokens": generation_totals["input_tokens"],
            "output_tokens": generation_totals["output_tokens"],
            "total_tokens": generation_totals["total_tokens"],
        },
        num_items=num_tasks,
        num_generations=generation_totals["num_generations"],
    )
    per_task_avg_generation = _divide_stats(generation_totals, num_tasks)

    selected_block = None
    wasted_block = None
    if selected_cases:
        selected_summary = summarize_selected_token_cost(selected_cases)
        selected_block = {
            "num_tasks": len(selected_cases),
            "input_tokens": selected_summary["input_tokens"],
            "output_tokens": selected_summary["output_tokens"],
            "total_tokens": selected_summary["total_tokens"],
            "avg_input_tokens_per_task": selected_summary["avg_input_tokens_per_item"],
            "avg_output_tokens_per_task": selected_summary["avg_output_tokens_per_item"],
            "avg_total_tokens_per_task": selected_summary["avg_total_tokens_per_item"],
        }
        wasted_block = summarize_wasted_token_cost(
            {
                "input_tokens": generation_totals["input_tokens"],
                "output_tokens": generation_totals["output_tokens"],
                "total_tokens": generation_totals["total_tokens"],
            },
            {
                "input_tokens": selected_summary["input_tokens"],
                "output_tokens": selected_summary["output_tokens"],
                "total_tokens": selected_summary["total_tokens"],
            },
        )

    greedy_totals = None
    greedy_per_task_avg = None
    multi_over_greedy_total_ratio = None
    multi_over_greedy_per_task_ratio = None
    if greedy_task_records:
        greedy_totals = _sum_task_records(greedy_task_records)
        greedy_per_task_avg = _divide_stats(greedy_totals, len(greedy_task_records))
        if greedy_totals["total_tokens"] > 0:
            multi_over_greedy_total_ratio = (
                generation_totals["total_tokens"] / greedy_totals["total_tokens"]
            )
        if per_task_avg_generation["total_tokens"] > 0 and greedy_per_task_avg["total_tokens"] > 0:
            multi_over_greedy_per_task_ratio = (
                per_task_avg_generation["total_tokens"] / greedy_per_task_avg["total_tokens"]
            )

    estimated_cost = _estimate_monetary_cost(
        {
            "input_tokens": generation_totals["input_tokens"],
            "output_tokens": generation_totals["output_tokens"],
            "total_tokens": generation_totals["total_tokens"],
        },
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    selected_cost = None
    if selected_block is not None:
        selected_cost = _estimate_monetary_cost(
            {
                "input_tokens": selected_block["input_tokens"],
                "output_tokens": selected_block["output_tokens"],
                "total_tokens": selected_block["total_tokens"],
            },
            input_price_per_1m=input_price_per_1m,
            output_price_per_1m=output_price_per_1m,
        )

    result = {
        "method": normalized_method,
        "num_tasks": num_tasks,
        "num_samples_per_task": num_samples,
        "num_generations": generation_totals["num_generations"],
        "generation": generation_block,
        "per_task_avg_generation": per_task_avg_generation,
        "selected": selected_block,
        "wasted": wasted_block,
        "greedy": greedy_totals,
        "per_task_avg_greedy": greedy_per_task_avg,
        "multi_sample_over_greedy_total_ratio": multi_over_greedy_total_ratio,
        "multi_sample_over_greedy_per_task_ratio": multi_over_greedy_per_task_ratio,
        "estimated_cost_usd": {
            "generation": estimated_cost,
            "selected": selected_cost,
        }
        if estimated_cost is not None or selected_cost is not None
        else None,
        "note": (
            "generation counts every sampled path; the same prompt is encoded once per sample, "
            "so input_tokens scales with num_samples. selected counts only the reranked answer "
            "per task and is the effective serving cost if you discard non-winning candidates."
        ),
        # 兼容旧 Self-Consistency 脚本的字段名
        "sc": generation_totals,
        "per_task_avg_sc": per_task_avg_generation,
        "sc_over_greedy_total_ratio": multi_over_greedy_total_ratio,
        "sc_over_greedy_per_task_ratio": multi_over_greedy_per_task_ratio,
    }
    return result


def _empty_split_stats() -> dict[str, float]:
    """空数据集时的占位统计。"""
    return {
        "num_generations": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "avg_input_tokens_per_generation": 0.0,
        "avg_output_tokens_per_generation": 0.0,
        "avg_total_tokens_per_generation": 0.0,
    }


def _sum_task_records(task_records: list[dict[str, Any]]) -> dict[str, Any]:
    """遍历任务记录累加 token；优先用 record["token_stats"]，否则扫 samples。"""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    num_generations = 0

    for record in task_records:
        stats = record.get("token_stats")
        if stats:
            input_tokens += int(stats.get("input_tokens", 0))
            output_tokens += int(stats.get("output_tokens", 0))
            total_tokens += int(stats.get("total_tokens", 0))
            num_generations += int(stats.get("num_samples", len(record.get("samples", []))))
            continue

        for sample in record.get("samples", []):
            input_tokens += int(sample.get("input_tokens", 0))
            output_tokens += int(sample.get("output_tokens", 0))
            total_tokens += int(sample.get("total_tokens", 0))
            num_generations += 1

    return {
        "num_generations": num_generations,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "avg_input_tokens_per_generation": input_tokens / num_generations if num_generations else 0.0,
        "avg_output_tokens_per_generation": output_tokens / num_generations if num_generations else 0.0,
        "avg_total_tokens_per_generation": total_tokens / num_generations if num_generations else 0.0,
    }


def _divide_stats(stats: dict[str, Any], divisor: int) -> dict[str, float]:
    """将合计统计除以 divisor（通常为任务数），得到 per-task 均值。"""
    if divisor <= 0:
        return {
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "total_tokens": 0.0,
            "avg_input_tokens_per_generation": 0.0,
            "avg_output_tokens_per_generation": 0.0,
            "avg_total_tokens_per_generation": 0.0,
        }
    num_generations = int(stats.get("num_generations", 0))
    return {
        "input_tokens": stats["input_tokens"] / divisor,
        "output_tokens": stats["output_tokens"] / divisor,
        "total_tokens": stats["total_tokens"] / divisor,
        "avg_input_tokens_per_generation": (
            stats["input_tokens"] / num_generations if num_generations else 0.0
        ),
        "avg_output_tokens_per_generation": (
            stats["output_tokens"] / num_generations if num_generations else 0.0
        ),
        "avg_total_tokens_per_generation": (
            stats["total_tokens"] / num_generations if num_generations else 0.0
        ),
    }
