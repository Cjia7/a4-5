#!/usr/bin/env python3
"""Sanity-check the code reward function on MBPP reference solutions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from rl.reward.code_reward import CodeRewardEvaluator, TaskMetaStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta_path", type=Path, default=ASSIGNMENT_ROOT / "rl" / "data" / "code_rl_meta.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--expect_min_score", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.meta_path.exists():
        raise SystemExit(f"Missing metadata: {args.meta_path}. Run: python3 rl/scripts/prepare_rl_data.py")

    store = TaskMetaStore(args.meta_path)
    evaluator = CodeRewardEvaluator()

    tasks = list(store.by_task_id.values())[: args.limit]
    if not tasks:
        raise SystemExit("No tasks found in metadata")

    print(f"Evaluating {len(tasks)} reference solutions...")
    failures = 0
    for task in tasks:
        completion = f"[BEGIN]\n{task['reference_code']}\n[DONE]"
        breakdown = evaluator.score(completion, task)
        ok = breakdown.total >= args.expect_min_score
        failures += int(not ok)
        print(
            f"task={task['task_id']} score={breakdown.total:.3f} "
            f"(format={breakdown.format_ok}, syntax={breakdown.syntax_ok}, "
            f"func={breakdown.func_name_ok}, tests={breakdown.passed_tests}/{breakdown.total_tests})"
        )

    summary = {"checked": len(tasks), "failures": failures}
    print(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(f"{failures} tasks scored below {args.expect_min_score}")


if __name__ == "__main__":
    main()
