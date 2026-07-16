"""Self-Consistency aggregation helpers for MBPP code evaluation.

Self-Consistency 核心思想：对同一题多样采样多条路径，按“答案是否一致”
聚类后做多数票，用最大簇的代表作为最终提交。

本模块只负责聚合选样；采样与执行评测在 mbpp_eval_sc.py 中完成。
代码任务的“答案”没有单一标准字符串，因此提供三种 signature 策略：
  - code_text:            归一化后的源码文本相同视为一致
  - execution_signature:  测例通过位图 / 通过数 / 错误类型相同视为一致
  - hybrid:               优先执行签名；簇过碎时回退到文本投票
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def normalize_code_for_cluster(code: str) -> str:
    """去掉空白差异，使仅格式不同的代码仍能落入同一簇。"""
    return re.sub(r"\s+", "", (code or "").strip())


def code_text_signature(code: str) -> str:
    """文本策略的签名：归一化代码字符串。"""
    return normalize_code_for_cluster(code)


def execution_signature(eval_result: dict[str, Any]) -> tuple[Any, ...]:
    """从单条样本的执行结果构造可哈希签名。

    组成：
      - passed_tests: 通过测例个数
      - test_bits:    每个测例是否通过的布尔元组（行为指纹）
      - error_type:   语法错误 / 首个失败测例的错误类型；全过则为空串

    行为相同（即使源码写法不同）的样本会得到相同签名，从而聚到一簇。
    """
    test_bits = tuple(item.get("passed", False) for item in eval_result.get("test_results", []))
    error_type = ""
    if not eval_result.get("syntax_ok", False):
        error_type = "syntax_error"
    else:
        # 只记录第一个失败测例的错误类型，用于区分“错在同类失败模式”
        for item in eval_result.get("test_results", []):
            if not item.get("passed", False):
                error_type = item.get("error_type", "runtime_error")
                break
    return (
        int(eval_result.get("passed_tests", 0)),
        test_bits,
        error_type,
    )


def _sample_sort_key(sample: dict[str, Any]) -> tuple[Any, ...]:
    """簇内代表样例的排序键：越小越优先被选中。

    优先级（从前到后）：
      1. 已整体通过 (passed)
      2. 通过测例数更多
      3. 语法合法
      4. 代码更短（同质量下偏好简洁实现）
      5. sample_id 更小（保证确定性平局打破）
    """
    code = sample.get("code", "")
    return (
        0 if sample.get("passed") else 1,
        -int(sample.get("passed_tests", 0)),
        0 if sample.get("syntax_ok") else 1,
        len(code),
        sample.get("sample_id", 0),
    )


def _pick_representative(cluster: list[dict[str, Any]]) -> dict[str, Any]:
    """从最大簇中选出一条代表作为最终答案。"""
    return sorted(cluster, key=_sample_sort_key)[0]


def _majority_cluster(
    samples: list[dict[str, Any]],
    signature_fn,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """通用多数票：按 signature_fn 分簇，选最大簇及其代表。

    簇之间排序：簇大小 ↓ → 簇内最大 passed_tests ↓ → 簇内语法通过数 ↓。
    返回 (选中的 sample, 供指标汇总的 meta)。
    """
    clusters: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        clusters[signature_fn(sample)].append(sample)

    # 多数票：先看票数（簇大小），同票时偏向通过测例更多 / 语法更好的簇
    ranked = sorted(
        clusters.items(),
        key=lambda item: (
            -len(item[1]),
            -max(int(s.get("passed_tests", 0)) for s in item[1]),
            -sum(1 for s in item[1] if s.get("syntax_ok")),
        ),
    )
    winning_key, winning_cluster = ranked[0]
    selected = _pick_representative(winning_cluster)
    meta = {
        "winning_signature": winning_key,
        "cluster_size": len(winning_cluster),
        "num_clusters": len(clusters),
        "cluster_sizes": {str(key): len(group) for key, group in clusters.items()},
    }
    return selected, meta


def select_by_code_text(samples: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """策略 code_text：按归一化源码文本做多数票。"""
    return _majority_cluster(samples, lambda sample: code_text_signature(sample.get("code", "")))


def select_by_execution_signature(
    samples: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """策略 execution_signature：按执行行为指纹做多数票（默认策略）。"""
    return _majority_cluster(samples, execution_signature)


def select_hybrid(samples: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """策略 hybrid：优先执行签名；执行共识过弱时回退到文本投票。

    1. 优先只在语法合法样本上投票（若全不合法则退回全体）。
    2. 先用 execution_signature；若最大簇 size<=1（几乎无共识）且候选>1，
       再试 code_text；仅当文本簇更大时才真正回退，并在 meta 中标记 fallback。
    """
    syntax_ok_samples = [sample for sample in samples if sample.get("syntax_ok")]
    candidate_pool = syntax_ok_samples or samples

    selected, meta = select_by_execution_signature(candidate_pool)
    # 执行签名把每条路径都拆开时，改用源码文本找共识
    if int(meta.get("cluster_size", 0)) <= 1 and len(candidate_pool) > 1:
        fallback, fallback_meta = select_by_code_text(candidate_pool)
        if int(fallback_meta.get("cluster_size", 0)) > int(meta.get("cluster_size", 0)):
            meta["fallback"] = "code_text"
            meta["execution_cluster_size"] = meta.get("cluster_size")
            meta.update(fallback_meta)
            return fallback, meta

    meta["fallback"] = None
    return selected, meta


def select_sample(
    samples: list[dict[str, Any]],
    strategy: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按策略名分派选样入口；供 mbpp_eval_sc.aggregate_sc_results 调用。"""
    if strategy == "code_text":
        return select_by_code_text(samples)
    if strategy == "execution_signature":
        return select_by_execution_signature(samples)
    if strategy == "hybrid":
        return select_hybrid(samples)
    raise ValueError(f"Unknown strategy: {strategy}")


def pass_at_k(sample_evals: list[dict[str, Any]]) -> bool:
    """N 条样本中是否至少有一条整体通过（pass@k 的上界指示）。"""
    return any(sample.get("passed") for sample in sample_evals)


def summarize_consistency(meta_list: list[dict[str, Any]], num_samples: int) -> dict[str, float]:
    """汇总全体任务的一致性统计，写入 metrics['consistency']。

    - avg_cluster_size:   多数簇平均大小
    - avg_num_clusters:   平均簇数（越大说明路径越分散）
    - avg_majority_ratio: 多数簇大小 / num_samples（共识强度）
    """
    if not meta_list:
        return {
            "avg_cluster_size": 0.0,
            "avg_num_clusters": 0.0,
            "avg_majority_ratio": 0.0,
        }

    cluster_sizes = [float(meta.get("cluster_size", 0)) for meta in meta_list]
    num_clusters = [float(meta.get("num_clusters", 0)) for meta in meta_list]
    majority_ratio = [size / num_samples for size in cluster_sizes] if num_samples else [0.0]
    return {
        "avg_cluster_size": sum(cluster_sizes) / len(cluster_sizes),
        "avg_num_clusters": sum(num_clusters) / len(num_clusters),
        "avg_majority_ratio": sum(majority_ratio) / len(majority_ratio),
    }
