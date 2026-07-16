#!/usr/bin/env python3
"""Parse DPO full vs LoRA training logs and produce comparison artifacts."""

from __future__ import annotations

import ast
import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def parse_gpu_csv(path: Path, max_mem: int = 30_000) -> dict:
    mems: list[int] = []
    utils: list[int] = []
    with path.open() as f:
        for row in csv.DictReader(f):
            mem = int(row["memory_used_MiB"].strip())
            if mem <= max_mem:
                mems.append(mem)
                utils.append(int(row["gpu_util_pct"].strip()))
    return {
        "samples": len(mems),
        "mean": round(statistics.mean(mems), 1),
        "median": round(statistics.median(mems), 1),
        "max": max(mems),
        "min": min(mems),
        "p95": sorted(mems)[int(0.95 * len(mems)) - 1],
        "util_mean": round(statistics.mean(utils), 1),
        "util_median": round(statistics.median(utils), 1),
    }


def parse_log_metrics(path: Path) -> dict:
    text = path.read_text()
    match = re.search(
        r"'train_runtime': '([^']+)'.*"
        r"'train_samples_per_second': '([^']+)'.*"
        r"'train_steps_per_second': '([^']+)'.*"
        r"'train_loss': '([^']+)'",
        text,
    )
    if not match:
        raise ValueError(f"Could not parse train metrics from {path}")
    runtime_s = float(match.group(1))
    return {
        "train_runtime_s": runtime_s,
        "train_runtime_hms": (
            f"{int(runtime_s // 3600)}:"
            f"{int((runtime_s % 3600) // 60):02d}:"
            f"{int(runtime_s % 60):02d}"
        ),
        "samples_per_sec": float(match.group(2)),
        "steps_per_sec": float(match.group(3)),
        "train_loss": float(match.group(4)),
    }


def parse_step_times(path: Path, lo: float = 1.5, hi: float = 10.0, limit: int = 500) -> dict:
    times = [float(x) for x in re.findall(r"(\d+\.\d+)s/it", path.read_text())[:limit]]
    stable = [t for t in times if lo <= t <= hi]
    return {
        "count": len(stable),
        "mean_s_per_it": round(statistics.mean(stable), 2) if stable else None,
        "median_s_per_it": round(statistics.median(stable), 2) if stable else None,
    }


def load_trainer_state(path: Path) -> tuple[list[int], list[float], list[float], list[float]]:
    data = json.loads(path.read_text())
    steps: list[int] = []
    losses: list[float] = []
    accs: list[float] = []
    margins: list[float] = []
    for entry in data.get("log_history", []):
        if "loss" in entry and "step" in entry:
            steps.append(entry["step"])
            losses.append(float(entry["loss"]))
            if "rewards/accuracies" in entry:
                accs.append(float(entry["rewards/accuracies"]))
            if "rewards/margins" in entry:
                margins.append(float(entry["rewards/margins"]))
    return steps, losses, accs, margins


def load_cases(path: Path) -> dict[int, dict]:
    cases: dict[int, dict] = {}
    with path.open() as f:
        for line in f:
            case = json.loads(line)
            cases[case["task_id"]] = case
    return cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    full_log = ROOT / "dpo/log/with/train_full_dpo_with.log"
    lora_log = ROOT / "dpo/log/with/train_lora_sigmoid.log"
    full_gpu_path = ROOT / "dpo/gpu/train_full_dpo_with.csv"
    lora_gpu_path = ROOT / "dpo/gpu/train_lora_sigmoid.csv"
    full_state = ROOT / "dpo/outputs/train_full_dpo/trainer_state.json"
    lora_state = ROOT / "dpo/outputs/with/train_lora_sigmoid_with/trainer_state.json"
    full_mbpp_path = ROOT / "dpo/outputs/with/eval_full_dpo_with/mbpp_metrics.json"
    lora_mbpp_path = ROOT / "dpo/outputs/with/eval_lora_sigmoid_with/mbpp_metrics.json"
    full_cases_path = ROOT / "dpo/outputs/with/eval_full_dpo_with/mbpp_cases.jsonl"
    lora_cases_path = ROOT / "dpo/outputs/with/eval_lora_sigmoid_with/mbpp_cases.jsonl"

    full_gpu = parse_gpu_csv(full_gpu_path)
    lora_gpu = parse_gpu_csv(lora_gpu_path)
    full_train = parse_log_metrics(full_log)
    lora_train = parse_log_metrics(lora_log)
    full_speed = parse_step_times(full_log)
    lora_speed = parse_step_times(lora_log)

    full_steps, full_loss, full_acc, full_margin = load_trainer_state(full_state)
    lora_steps, lora_loss, lora_acc, lora_margin = load_trainer_state(lora_state)

    full_mbpp = json.loads(full_mbpp_path.read_text())
    lora_mbpp = json.loads(lora_mbpp_path.read_text())
    full_cases = load_cases(full_cases_path)
    lora_cases = load_cases(lora_cases_path)

    only_full = sorted(
        tid for tid, case in full_cases.items() if case["passed"] and not lora_cases[tid]["passed"]
    )
    only_lora = sorted(
        tid for tid, case in lora_cases.items() if case["passed"] and not full_cases[tid]["passed"]
    )
    both_pass = sorted(
        tid
        for tid in full_cases
        if full_cases[tid]["passed"] and lora_cases[tid]["passed"]
    )

    summary = {
        "full": {
            "gpu": full_gpu,
            "train": full_train,
            "step_time": full_speed,
            "mbpp": {
                k: full_mbpp[k]
                for k in [
                    "pass_at_1",
                    "syntax_pass_rate",
                    "avg_test_pass_rate",
                    "passed_tasks",
                    "passed_tests",
                ]
            },
            "loss_start": full_loss[0],
            "loss_end": full_loss[-1],
            "acc_end": full_acc[-1] if full_acc else None,
        },
        "lora": {
            "gpu": lora_gpu,
            "train": lora_train,
            "step_time": lora_speed,
            "mbpp": {
                k: lora_mbpp[k]
                for k in [
                    "pass_at_1",
                    "syntax_pass_rate",
                    "avg_test_pass_rate",
                    "passed_tasks",
                    "passed_tests",
                ]
            },
            "loss_start": lora_loss[0],
            "loss_end": lora_loss[-1],
            "acc_end": lora_acc[-1] if lora_acc else None,
        },
        "mbpp_overlap": {
            "only_full": only_full,
            "only_lora": only_lora,
            "both_pass": both_pass,
        },
    }
    (OUT / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(full_steps, full_loss, label="Full FT", alpha=0.85)
    axes[0, 0].plot(lora_steps, lora_loss, label="LoRA FT", alpha=0.85)
    axes[0, 0].set_title("DPO Loss")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(full_steps[: len(full_acc)], full_acc, label="Full FT")
    axes[0, 1].plot(lora_steps[: len(lora_acc)], lora_acc, label="LoRA FT")
    axes[0, 1].set_title("Reward Accuracy")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(full_steps[: len(full_margin)], full_margin, label="Full FT")
    axes[1, 0].plot(lora_steps[: len(lora_margin)], lora_margin, label="LoRA FT")
    axes[1, 0].set_title("Reward Margin")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Margin")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    labels = ["Full FT", "LoRA FT"]
    mem_vals = [full_gpu["max"], lora_gpu["max"]]
    axes[1, 1].bar(labels, mem_vals, color=["#4C78A8", "#F58518"])
    axes[1, 1].set_title("Peak GPU Memory (MiB)")
    axes[1, 1].set_ylabel("MiB")
    for idx, value in enumerate(mem_vals):
        axes[1, 1].text(idx, value + 200, f"{value:,}", ha="center")

    plt.tight_layout()
    plt.savefig(OUT / "comparison_plots.png", dpi=150)
    plt.close()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
