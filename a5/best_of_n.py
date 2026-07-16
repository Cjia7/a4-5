"""MBPP 代码评测的 Best-of-N 重排辅助模块。

Best-of-N（BoN）流程：对每个任务采样 N 条 completion，用 verifier 对每条候选打分
（格式 / 语法 / 函数名 / 单元测试），再按指定策略选出最优的一条作为最终答案。

本模块不负责模型推理或数据加载，仅提供：
  - 题目元数据构建
  - 单条候选打分
  - 多种重排策略
  - pass@n 与重排统计汇总

被 ``mbpp_eval_bon.py`` 调用；打分器 ``CodeRewardEvaluator`` 与 RL 训练（PPO/GRPO）
的 reward server 共用同一套逻辑。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 将项目根目录加入 sys.path，以便导入 rl.reward.code_reward
A5_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = A5_ROOT.parent
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from rl.reward.code_reward import CodeRewardConfig, CodeRewardEvaluator  


def build_task_meta(
    row: dict[str, Any],
    config: str,
    include_challenge: bool,
    *,
    row_prompt_fn,
    row_setup_fn,
    row_tests_fn,
) -> dict[str, Any]:
    """将 MBPP 数据集的一行记录整理为 CodeRewardEvaluator 所需的 meta 字典。

    通过注入 row_*_fn 回调解耦对 mbpp_eval_dpo 的直接依赖，便于单测与复用。

    Args:
        row: MBPP jsonl 中的一行，至少含 task_id、code（参考答案）等字段。
        config: 数据集配置名，如 "sanitized" 或 "full"。
        include_challenge: 是否包含 challenge 测试用例。
        row_prompt_fn: 从 row 提取题目描述的函数，签名 (row, config) -> str。
        row_setup_fn: 从 row 提取测试前 setup 代码的函数。
        row_tests_fn: 从 row 提取 assert 测试列表的函数。

    Returns:
        供 evaluator.score(completion, meta) 使用的元数据字典，字段包括：
        task_id、prompt、reference_code、tests、setup_code。
    """
    reference_code = str(row.get("code", "") or "").strip()
    return {
        "task_id": int(row["task_id"]),
        "prompt": row_prompt_fn(row, config),
        "reference_code": reference_code,  # 用于从参考答案推断期望函数名
        "tests": row_tests_fn(row, include_challenge),
        "setup_code": row_setup_fn(row, config),  # 部分题目测试前需先执行 setup
    }


def score_candidate(
    sample: dict[str, Any],
    meta: dict[str, Any],
    evaluator: CodeRewardEvaluator,
) -> dict[str, Any]:
    """对单条生成样本调用 verifier 打分，并附加重排所需的结构化字段。

    在原始 sample（含 completion、sample_id、token 统计等）基础上，
    合并代码抽取结果、各项检查结果与 verifier 加权总分。

    Args:
        sample: 一条采样结果，至少含 "completion" 字段。
        meta: build_task_meta() 返回的题目元数据。
        evaluator: 已配置权重的 CodeRewardEvaluator 实例。

    Returns:
        扩展后的 sample 字典，新增字段包括：
        - code: 从 completion 抽取的可执行 Python 代码
        - syntax_ok / format_ok / func_name_ok: 各分项检查是否通过
        - passed_tests / total_tests / test_pass_rate: 测试执行统计
        - passed: 是否全部测试通过（total_tests > 0 且 passed_tests == total_tests）
        - verifier_score: 加权总分（即 RewardBreakdown.total，可含 bonus/penalty）
        - verifier_components: 各分项得分明细
        - expected_func_name / extracted_func_names: 函数名检查相关信息
    """
    completion = sample.get("completion", "")
    breakdown = evaluator.score(completion, meta)
    return {
        **sample,
        "code": breakdown.code or sample.get("code", ""),
        "syntax_ok": breakdown.syntax_ok,
        "format_ok": breakdown.format_ok,
        "func_name_ok": breakdown.func_name_ok,
        "passed_tests": breakdown.passed_tests,
        "total_tests": breakdown.total_tests,
        # passed 为离散布尔信号，重排时通常优先于连续的 verifier_score
        "passed": breakdown.total_tests > 0 and breakdown.passed_tests == breakdown.total_tests,
        "test_pass_rate": breakdown.test_pass_rate,
        "verifier_score": breakdown.total,
        "verifier_components": breakdown.components,
        "expected_func_name": breakdown.expected_func_name,
        "extracted_func_names": breakdown.extracted_func_names,
    }


def rerank_key_lexicographic(sample: dict[str, Any]) -> tuple[Any, ...]:
    """字典序重排键：执行结果优先，verifier 分仅作细粒度 tie-break。

    用于 sorted(key=...)：tuple 按元素从左到右比较，值越小排名越靠前。
    优先级：全通过 > 通过测试数 > 语法正确 > 格式正确 > verifier 分 > sample_id。
    
   
    """
    return (
        0 if sample.get("passed") else 1,
        -int(sample.get("passed_tests", 0)),  # 负数使通过数多的排前面
        0 if sample.get("syntax_ok") else 1,
        0 if sample.get("format_ok") else 1,
        -float(sample.get("verifier_score", 0.0)),
        int(sample.get("sample_id", 0)),  # 完全平局时取更早采样的那条
    )


def rerank_key_verifier(sample: dict[str, Any]) -> tuple[Any, ...]:
    """Verifier 分优先的重排键：完全信任加权 reward，执行信号仅作 tie-break。

    优先级：verifier_score > 全通过 > 通过测试数 > 语法 > 格式 > sample_id。

    适合 reward 设计与 RL 训练目标高度一致、希望直接按训练信号选答案的场景。
    """
    return (
        -float(sample.get("verifier_score", 0.0)),
        0 if sample.get("passed") else 1,
        -int(sample.get("passed_tests", 0)),
        0 if sample.get("syntax_ok") else 1,
        0 if sample.get("format_ok") else 1,
        int(sample.get("sample_id", 0)),
    )


def rerank_key_tests_first(sample: dict[str, Any]) -> tuple[Any, ...]:
    """测试优先的重排键：全通过与通过测试数优先，verifier 只打破平局。

    优先级：全通过 > 通过测试数 > verifier 分 > 语法 > 格式 > sample_id。

    介于 lexicographic 与 verifier 之间：比 lexicographic 更早用到 verifier 分，
    但仍把离散执行结果放在 verifier 之前。
    """
    return (
        0 if sample.get("passed") else 1,
        -int(sample.get("passed_tests", 0)),
        -float(sample.get("verifier_score", 0.0)),
        0 if sample.get("syntax_ok") else 1,
        0 if sample.get("format_ok") else 1,
        int(sample.get("sample_id", 0)),
    )


# 策略名 -> 重排键函数；由 mbpp_eval_bon.py 的 --rerank_strategy 选择
RERANK_STRATEGIES = {
    "lexicographic": rerank_key_lexicographic,
    "verifier": rerank_key_verifier,
    "tests_first": rerank_key_tests_first,
}


def select_best_sample(
    samples: list[dict[str, Any]],
    strategy: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """从 N 条已打分的候选中，按指定策略选出最优的一条。

    Args:
        samples: 同一任务的 sample_evals 列表（每条已由 score_candidate 打分）。
        strategy: 重排策略名，须为 RERANK_STRATEGIES 的键。

    Returns:
        (selected, meta) 元组：
        - selected: 排名最高的那条 sample（含完整打分字段）
        - meta: 选择过程的摘要，用于日志分析与 summarize_rerank()

    Raises:
        ValueError: samples 为空，或 strategy 未知。
    """
    if not samples:
        raise ValueError("Cannot rerank an empty sample list")

    key_fn = RERANK_STRATEGIES.get(strategy)
    if key_fn is None:
        raise ValueError(f"Unknown rerank strategy: {strategy}")

    ranked = sorted(samples, key=key_fn)
    selected = ranked[0]
    meta = {
        "strategy": strategy,
        "selected_sample_id": selected.get("sample_id"),
        "num_candidates": len(samples),
        # N 条中有几条全部测试通过；用于计算 oracle_pass_rate
        "num_passed_candidates": sum(1 for item in samples if item.get("passed")),
        # 所有候选中的最高 verifier 分（oracle 分数上界）
        "best_verifier_score": max(float(item.get("verifier_score", 0.0)) for item in samples),
        "selected_verifier_score": float(selected.get("verifier_score", 0.0)),
        # 按最终排名排列的候选摘要，便于事后分析“为何选了这条”
        "candidate_scores": [
            {
                "sample_id": item.get("sample_id"),
                "passed": item.get("passed"),
                "passed_tests": item.get("passed_tests"),
                "syntax_ok": item.get("syntax_ok"),
                "format_ok": item.get("format_ok"),
                "verifier_score": item.get("verifier_score"),
            }
            for item in ranked
        ],
    }
    return selected, meta


def pass_at_n(sample_evals: list[dict[str, Any]]) -> bool:
    """判断 N 条候选中是否至少有一条全部通过测试（pass@n / oracle 指标）。

    与 pass_at_1_bon 的区别：
    - pass_at_n：采样上界，只要 N 条里有一条全对即算该任务成功
    - pass_at_1_bon：重排后实际提交的那条是否全对（部署指标）

    若 pass_at_n 远高于 pass_at_1_bon，说明采样到了正确答案但重排策略未选对。
    """
    return any(sample.get("passed") for sample in sample_evals)


def summarize_rerank(meta_list: list[dict[str, Any]], num_samples: int) -> dict[str, float]:
    """跨任务汇总 select_best_sample 返回的 meta，用于写入 mbpp_metrics_bon.json。

    Args:
        meta_list: 每个任务一条 select_best_sample 的 meta。
        num_samples: 每任务采样数 N（写入结果便于复现）。

    Returns:
        平均统计字典，字段含义：
        - avg_num_passed_candidates: 平均每题 N 条中有几条全通过
        - avg_selected_verifier_score: 被选中答案的平均 verifier 分
        - avg_best_verifier_score: N 条中最高分的平均（理论可达上界）
        - oracle_pass_rate: 至少有一条全通过的任务占比（等价于 pass@n）
        - num_samples: 采样数 N
    """
    if not meta_list:
        return {
            "avg_num_passed_candidates": 0.0,
            "avg_selected_verifier_score": 0.0,
            "avg_best_verifier_score": 0.0,
            "oracle_pass_rate": 0.0,
        }

    passed_counts = [float(meta.get("num_passed_candidates", 0)) for meta in meta_list]
    selected_scores = [float(meta.get("selected_verifier_score", 0.0)) for meta in meta_list]
    best_scores = [float(meta.get("best_verifier_score", 0.0)) for meta in meta_list]
    oracle_hits = [1.0 if count > 0 else 0.0 for count in passed_counts]
    return {
        "avg_num_passed_candidates": sum(passed_counts) / len(meta_list),
        "avg_selected_verifier_score": sum(selected_scores) / len(meta_list),
        "avg_best_verifier_score": sum(best_scores) / len(meta_list),
        "oracle_pass_rate": sum(oracle_hits) / len(meta_list),
        "num_samples": float(num_samples),
    }


def make_evaluator(
    *,
    test_timeout: float,
    memory_mb: int,
    weight_format: float,
    weight_syntax: float,
    weight_func_name: float,
    weight_tests: float,
    require_fenced_or_begin: bool,
) -> CodeRewardEvaluator:
    """根据命令行参数构造 CodeRewardEvaluator，封装 CodeRewardConfig 细节。

    默认权重与 eval_bon.sh 一致（format/syntax/func_name/tests = 0.10/0.15/0.15/0.60），
    传入 CodeRewardConfig 后会经 normalized_weights() 归一化再计分。

    Args:
        test_timeout: 单条 assert 子进程执行超时（秒）。
        memory_mb: 测试子进程内存上限（MB）。
        weight_format: 格式检查权重。
        weight_syntax: 语法检查权重。
        weight_func_name: 函数名检查权重。
        weight_tests: 测试通过率权重（通常占比最大）。
        require_fenced_or_begin: 是否要求输出含 fenced code 或 [BEGIN] 等格式标记。

    Returns:
        配置完成的 CodeRewardEvaluator 实例。
    """
    return CodeRewardEvaluator(
        CodeRewardConfig(
            weight_format=weight_format,
            weight_syntax=weight_syntax,
            weight_func_name=weight_func_name,
            weight_tests=weight_tests,
            test_timeout=test_timeout,
            memory_mb=memory_mb,
            require_fenced_or_begin=require_fenced_or_begin,
        )
    )
