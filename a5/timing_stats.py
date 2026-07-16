"""多样本评测（Self-Consistency / Best-of-N）的推理耗时统计模块。

把加载模型、生成、打分/执行、重排等各阶段秒数汇总成统一结构，
并提供人类可读的一行摘要。被 ``mbpp_eval_sc.py`` / ``mbpp_eval_bon.py`` 调用。

字段命名同时兼容两套脚本：scoring ≈ sample_execution，rerank ≈ aggregation。
"""

from __future__ import annotations

from typing import Any

# 短别名 → 规范方法名（仅支持 SC / BoN）
METHOD_ALIASES = {
    "sc": "self_consistency",
    "bon": "best_of_n",
    "self_consistency": "self_consistency",
    "best_of_n": "best_of_n",
}


def _normalize_method(method: str) -> str:
    """规范化方法名；未知则抛错。"""
    normalized = METHOD_ALIASES.get(method, method)
    if normalized not in {"self_consistency", "best_of_n"}:
        raise ValueError(f"Unknown inference method for timing stats: {method}")
    return normalized


def summarize_timing(
    *,
    method: str,
    num_tasks: int,
    num_samples: int,
    total_seconds: float | None = None,
    wall_clock_seconds: float | None = None,
    model_load_seconds: float = 0.0,
    generation_seconds: float = 0.0,
    num_generations: int = 0,
    scoring_seconds: float = 0.0,
    num_scored_candidates: int = 0,
    rerank_seconds: float = 0.0,
    tokenizer_attach_seconds: float = 0.0,
    greedy_model_load_seconds: float = 0.0,
    greedy_generation_seconds: float = 0.0,
    greedy_num_generations: int = 0,
    greedy_scoring_seconds: float = 0.0,
    skipped_generation: bool = False,
    # 评测脚本里的旧参数名，内部映射到 scoring / rerank
    sample_execution_seconds: float | None = None,
    aggregation_seconds: float | None = None,
    greedy_sample_execution_seconds: float | None = None,
    generation_timing: dict[str, float] | None = None,
    scoring_timing: dict[str, float] | None = None,
    greedy_generation_timing: dict[str, float] | None = None,
) -> dict[str, Any]:
    """汇总各阶段推理延迟，返回可落盘的 timing 字典。

    优先读嵌套的 ``*_timing`` 字典；旧别名参数会覆盖到 scoring / rerank。
    ``core_inference_seconds`` 不含模型加载；``total_seconds`` 含加载与可选 tokenizer 回填。
    """
    normalized_method = _normalize_method(method)

    # 兼容 SC 脚本的 sample_execution / aggregation 命名
    if sample_execution_seconds is not None:
        scoring_seconds = sample_execution_seconds
    if aggregation_seconds is not None:
        rerank_seconds = aggregation_seconds
    if greedy_sample_execution_seconds is not None:
        greedy_scoring_seconds = greedy_sample_execution_seconds

    if generation_timing:
        model_load_seconds = float(generation_timing.get("model_load_seconds", model_load_seconds))
        generation_seconds = float(generation_timing.get("generation_seconds", generation_seconds))
        num_generations = int(generation_timing.get("num_generations", num_generations))

    if scoring_timing:
        scoring_seconds = float(scoring_timing.get("scoring_seconds", scoring_seconds))
        if "execution_seconds" in scoring_timing:
            scoring_seconds = float(scoring_timing["execution_seconds"])
        num_scored_candidates = int(
            scoring_timing.get("num_scored_candidates", num_scored_candidates)
        )

    if greedy_generation_timing:
        greedy_model_load_seconds = float(
            greedy_generation_timing.get("model_load_seconds", greedy_model_load_seconds)
        )
        greedy_generation_seconds = float(
            greedy_generation_timing.get("generation_seconds", greedy_generation_seconds)
        )
        greedy_num_generations = int(
            greedy_generation_timing.get("num_generations", greedy_num_generations)
        )

    # 核心推理 = 生成 + 打分/执行 + 重排（含可选 greedy 基线）
    core_inference_seconds = (
        generation_seconds
        + scoring_seconds
        + rerank_seconds
        + greedy_generation_seconds
        + greedy_scoring_seconds
    )
    total_model_load_seconds = model_load_seconds + greedy_model_load_seconds
    measured_total = total_seconds if total_seconds is not None else (
        core_inference_seconds + total_model_load_seconds + tokenizer_attach_seconds
    )
    wall_clock = wall_clock_seconds if wall_clock_seconds is not None else total_seconds

    generation_block = {
        "seconds": round(generation_seconds, 3),
        "num_generations": num_generations,
        "seconds_per_generation": (
            round(generation_seconds / num_generations, 3) if num_generations else 0.0
        ),
    }
    greedy_generation_block = {
        "seconds": round(greedy_generation_seconds, 3),
        "num_generations": greedy_num_generations,
        "seconds_per_generation": (
            round(greedy_generation_seconds / greedy_num_generations, 3)
            if greedy_num_generations
            else 0.0
        ),
    }

    result: dict[str, Any] = {
        "method": normalized_method,
        "num_tasks": num_tasks,
        "num_samples_per_task": num_samples,
        "skipped_generation": skipped_generation,
        "model_load_seconds": round(total_model_load_seconds, 3),
        "generation": generation_block,
        "scoring_seconds": round(scoring_seconds, 3),
        "num_scored_candidates": num_scored_candidates,
        "seconds_per_scored_candidate": (
            round(scoring_seconds / num_scored_candidates, 3) if num_scored_candidates else 0.0
        ),
        "rerank_seconds": round(rerank_seconds, 3),
        # 与 SC / BoN 脚本字段名双向兼容
        "aggregation_seconds": round(rerank_seconds, 3),
        "sample_execution_seconds": round(scoring_seconds, 3),
        "tokenizer_attach_seconds": round(tokenizer_attach_seconds, 3),
        "greedy_generation": greedy_generation_block,
        "greedy_scoring_seconds": round(greedy_scoring_seconds, 3),
        "core_inference_seconds": round(core_inference_seconds, 3),
        "total_seconds": round(measured_total, 3),
        "seconds_per_task": round(measured_total / num_tasks, 3) if num_tasks else 0.0,
        "wall_clock_seconds": round(wall_clock, 3) if wall_clock is not None else None,
        "phases": {
            "model_load": {
                "seconds": round(total_model_load_seconds, 3),
                "num_items": 1,
                "seconds_per_item": round(total_model_load_seconds, 3),
            },
            "generation": {
                "seconds": generation_block["seconds"],
                "num_items": num_generations,
                "seconds_per_item": generation_block["seconds_per_generation"],
            },
            "scoring": {
                "seconds": round(scoring_seconds, 3),
                "num_items": num_scored_candidates,
                "seconds_per_item": (
                    round(scoring_seconds / num_scored_candidates, 3)
                    if num_scored_candidates
                    else 0.0
                ),
            },
            "rerank": {
                "seconds": round(rerank_seconds, 3),
                "num_items": num_tasks,
                "seconds_per_item": round(rerank_seconds / num_tasks, 3) if num_tasks else 0.0,
            },
            "tokenizer_attach": {
                "seconds": round(tokenizer_attach_seconds, 3),
                "num_items": 1,
                "seconds_per_item": round(tokenizer_attach_seconds, 3),
            },
        },
        "note": (
            "generation.seconds counts only model.generate() calls. "
            "scoring_seconds covers verifier/test execution over all candidates. "
            "total_seconds = model_load + generation + scoring + rerank (+ greedy if enabled)."
        ),
    }

    if greedy_generation_seconds > 0 and generation_seconds > 0:
        result["multi_sample_over_greedy_generation_ratio"] = round(
            generation_seconds / greedy_generation_seconds,
            3,
        )

    return result


def format_timing_summary(timing: dict[str, Any]) -> str:
    """把 timing 字典格式化成一行可读摘要，便于评测结束时打印。"""
    generation = timing.get("generation", {})
    parts = [
        f"total={timing.get('total_seconds', 0.0)}s",
        f"model_load={timing.get('model_load_seconds', 0.0)}s",
        f"generation={generation.get('seconds', 0.0)}s",
        f"({generation.get('seconds_per_generation', 0.0)}s/gen)",
        f"scoring={timing.get('scoring_seconds', timing.get('sample_execution_seconds', 0.0))}s",
        f"rerank={timing.get('rerank_seconds', timing.get('aggregation_seconds', 0.0))}s",
        f"per_task={timing.get('seconds_per_task', 0.0)}s",
    ]
    if timing.get("wall_clock_seconds") is not None:
        parts.append(f"wall_clock={timing['wall_clock_seconds']}s")
    return "Inference timing: " + ", ".join(parts)
