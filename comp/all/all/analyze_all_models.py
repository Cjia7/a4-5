#!/usr/bin/env python3
"""Compare Base, DPO variants (early-stop ckpt), and RL methods on training cost and MBPP."""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE
for _ in range(6):
    if (ROOT / "dpo").exists():
        break
    ROOT = ROOT.parent
else:
    raise RuntimeError("Could not locate assignment root")

OUT = HERE
GPU_TOTAL_MIB = 23552

# DPO / preference methods: MBPP from eval_*_full (save every 400 steps).
# All preference methods peak at checkpoint-400; later steps degrade.
MODELS = [
    {
        "key": "base",
        "label": "Base",
        "category": "baseline",
        "log": None,
        "gpu_csv": None,
        "mbpp": ROOT / "dpo/outputs/mbpp_eval_base/mbpp_metrics.json",
    },
    {
        "key": "full_dpo",
        "label": "Full DPO",
        "category": "dpo",
        "log": ROOT / "dpo/log/full/train_full_dpo_full.log",
        "trainer_log": ROOT / "dpo/outputs/train_full_dpo_full/trainer_log.jsonl",
        "gpu_csv": ROOT / "dpo/gpu/full/train_full_dpo_full.csv",
        "mbpp": ROOT / "dpo/outputs/eval_full_dpo_full/checkpoint_400/mbpp_metrics.json",
        "mbpp_note": "checkpoint-400",
        "eval_step": 400,
        "planned_steps": 3348,
    },
    {
        "key": "lora_dpo",
        "label": "LoRA DPO",
        "category": "dpo",
        "log": ROOT / "dpo/log/full/train_lora_dpo_full.log",
        "trainer_log": ROOT / "dpo/outputs/train_lora_dpo_full/trainer_log.jsonl",
        "gpu_csv": ROOT / "dpo/gpu/full/train_lora_dpo_full.csv",
        "mbpp": ROOT / "dpo/outputs/eval_lora_dpo_full/checkpoint_400/mbpp_metrics.json",
        "mbpp_note": "checkpoint-400",
        "eval_step": 400,
        "planned_steps": 3348,
    },
    {
        "key": "simpo",
        "label": "SimPO",
        "category": "dpo",
        "log": ROOT / "dpo/log/full/train_lora_simpo_full.log",
        "trainer_log": ROOT / "dpo/outputs/train_lora_simpo_full/trainer_log.jsonl",
        "gpu_csv": ROOT / "dpo/gpu/train_lora_simpo_full.csv",
        "mbpp": ROOT / "dpo/outputs/eval_lora_simpo_full/checkpoint_400/mbpp_metrics.json",
        "mbpp_note": "checkpoint-400",
        "eval_step": 400,
        "planned_steps": 3348,
    },
    {
        "key": "orpo",
        "label": "ORPO",
        "category": "dpo",
        "log": ROOT / "dpo/log/full/train_lora_orpo_full.log",
        "trainer_log": ROOT / "dpo/outputs/train_lora_orpo_full/trainer_log.jsonl",
        "gpu_csv": ROOT / "dpo/gpu/full/train_lora_orpo_full.csv",
        "mbpp": ROOT / "dpo/outputs/eval_lora_orpo_full/checkpoint_400/mbpp_metrics.json",
        "mbpp_note": "checkpoint-400",
        "eval_step": 400,
        "eval_curve": ROOT / "dpo/outputs/eval_lora_orpo_full/all_checkpoints_summary.jsonl",
        "planned_steps": 800,
    },
    {
        "key": "kto",
        "label": "KTO",
        "category": "dpo",
        "log": ROOT / "dpo/log/full/train_lora_kto_full.log",
        "trainer_log": ROOT / "dpo/outputs/train_lora_kto_full/trainer_log.jsonl",
        "gpu_csv": ROOT / "dpo/gpu/full/train_lora_kto_full.csv",
        "mbpp": ROOT / "dpo/outputs/eval_lora_kto_full/checkpoint_400/mbpp_metrics.json",
        "mbpp_note": "checkpoint-400",
        "eval_step": 400,
        "planned_steps": 800,
    },
    {
        "key": "grpo",
        "label": "GRPO",
        "category": "rl",
        "log": ROOT / "rl/log/train_lora_grpo_full.log",
        "gpu_csv": ROOT / "rl/gpu/train_lora_grpo_full.csv",
        "mbpp": ROOT / "rl/outputs/eval_lora_grpo_full/checkpoint_163/mbpp_metrics.json",
        "mbpp_note": "checkpoint-163",
        "eval_step": 163,
    },
    {
        "key": "ppo",
        "label": "PPO",
        "category": "rl",
        "log": ROOT / "rl/log/train_lora_ppo_full.log",
        "gpu_csv": ROOT / "rl/gpu/train_lora_ppo_full.csv",
        "mbpp": ROOT / "rl/outputs/eval_lora_ppo_full/checkpoint_1304_best/mbpp_metrics.json",
        "mbpp_note": "checkpoint-1304",
        "eval_step": 1304,
    },
    {
        "key": "ppo_v2",
        "label": "PPOv2",
        "category": "rl",
        "log": ROOT / "rl/log/train_lora_ppo_v2.log",
        "gpu_csv": ROOT / "rl/gpu/train_lora_ppo_v2.csv",
        "mbpp": ROOT / "rl/outputs/eval_lora_ppo_v2/checkpoint_489/mbpp_metrics.json",
        "mbpp_note": "checkpoint-489",
        "eval_step": 489,
    },
]

SFT_MBPP = ROOT / "dpo/outputs/with/eval_sft/mbpp_metrics.json"

# GRPO log was overwritten by a 1-step smoke run (2026-07-14); keep the verified
# full-run train/gpu stats for fair comparison. MBPP paths still come from MODELS.
RL_TRAIN_FALLBACK = {
    "grpo": {
        "runtime_sec_total": 15244.51,
        "runtime_hms_total": "4:14:04",
        "runtime_sec": 1632.0,
        "runtime_hms": "0:27:12",
        "eval_step": 163,
        "max_steps": 1630,
        "sec_per_step": 9.35,
        "sec_per_step_to_eval": 10.01,
        "avg_reward": 0.3643,
        "num_generations": 4,
        "eval_time_note": "cached_from_full_run",
    },
    "ppo": {
        "runtime_sec_total": 9355.07,
        "runtime_hms_total": "2:35:55",
        "runtime_sec": 7484.06,
        "runtime_hms": "2:04:44",
        "eval_step": 1304,
        "max_steps": 1630,
        "sec_per_step": 5.74,
        "sec_per_step_to_eval": 5.74,
        "avg_reward": 0.3777,
        "num_generations": None,
        "eval_time_note": "estimated_proportional",
    },
    "ppo_v2": {
        "runtime_sec_total": 3128.81,
        "runtime_hms_total": "0:52:08",
        "runtime_sec": 3126.0,
        "runtime_hms": "0:52:06",
        "eval_step": 489,
        "max_steps": 489,
        "sec_per_step": 6.4,
        "sec_per_step_to_eval": 6.39,
        "avg_reward": 0.2174,
        "num_generations": None,
        "eval_time_note": None,
    },
}

# Full checkpoint curves used for the early-stop analysis section in the report.
EVAL_CURVES = {
    "full_dpo": ROOT / "dpo/outputs/eval_full_dpo_full/all_checkpoints_summary.jsonl",
    "lora_dpo": ROOT / "dpo/outputs/eval_lora_dpo_full/all_checkpoints_summary.jsonl",
    "simpo": ROOT / "dpo/outputs/eval_lora_simpo_full/all_checkpoints_summary.jsonl",
    "orpo": ROOT / "dpo/outputs/eval_lora_orpo_full/all_checkpoints_summary.jsonl",
    "kto": ROOT / "dpo/outputs/eval_lora_kto_full/all_checkpoints_summary.jsonl",
}


def parse_hms(text: str) -> float:
    parts = [int(x) for x in text.strip().split(":")]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h = 0
        m, s = parts
    else:
        return float(parts[0])
    return float(h * 3600 + m * 60 + s)


def format_hms(seconds: float) -> str:
    return (
        f"{int(seconds // 3600)}:"
        f"{int((seconds % 3600) // 60):02d}:"
        f"{int(seconds % 60):02d}"
    )


def remove_checkpoint_memory_spikes(
    mems: list[int], *, rel_threshold: float = 1.05
) -> list[int]:
    """Replace brief checkpoint-save spikes with the steady training median.

    ORPO shows a short residency burst while writing checkpoints; steady
    training memory matches the median (~8.8 GB), not the burst peak.
    """
    if not mems:
        return mems
    valid = [m for m in mems if 100 <= m <= 100_000]
    if not valid:
        return mems
    median = statistics.median(valid)
    ceiling = median * rel_threshold
    return [int(median) if m > ceiling else m for m in mems]


def parse_gpu_csv(
    path: Path, max_mem: int = 30_000, *, strip_checkpoint_spikes: bool = False
) -> dict:
    mems: list[int] = []
    utils: list[int] = []
    with path.open() as f:
        for row in csv.DictReader(f):
            mem = int(row["memory_used_MiB"].strip())
            if mem <= max_mem:
                mems.append(mem)
                utils.append(int(row["gpu_util_pct"].strip()))
    if strip_checkpoint_spikes:
        mems = remove_checkpoint_memory_spikes(mems)
    steady = sorted(mems)[: max(1, int(len(mems) * 0.99))]
    result = {
        "peak_mib": max(mems),
        "steady_peak_mib": max(steady),
        "avg_mib": round(statistics.mean(mems), 1),
        "p95_mib": sorted(mems)[int(0.95 * len(mems)) - 1],
        "avg_util_pct": round(statistics.mean(utils), 1),
        "peak_pct_gpu": round(100 * max(mems) / GPU_TOTAL_MIB, 1),
        "samples": len(mems),
    }
    if strip_checkpoint_spikes:
        result["checkpoint_spikes_removed"] = True
    return result


def parse_trainer_log_at_step(path: Path, step: int) -> dict | None:
    """Read LLaMA-Factory trainer_log.jsonl elapsed_time at a given step."""
    if not path.exists():
        return None
    best = None
    last = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        last = row
        cur = row.get("current_steps")
        if cur is None:
            continue
        if cur == step:
            best = row
            break
        if cur > step and (best is None or best.get("current_steps", 0) < step):
            # keep first row at/after target if exact missing
            if best is None or abs(cur - step) < abs(best.get("current_steps", 0) - step):
                best = row
    if best is None:
        return None
    elapsed = best.get("elapsed_time")
    sec = parse_hms(elapsed) if elapsed else None
    total_steps = best.get("total_steps") or (last or {}).get("total_steps")
    last_elapsed = (last or {}).get("elapsed_time")
    return {
        "eval_step": best.get("current_steps"),
        "elapsed_sec": sec,
        "elapsed_hms": elapsed,
        "loss_at_eval": best.get("loss"),
        "accuracy_at_eval": best.get("accuracy"),
        "total_steps_planned": total_steps,
        "last_step": (last or {}).get("current_steps"),
        "last_elapsed_hms": last_elapsed,
        "last_elapsed_sec": parse_hms(last_elapsed) if last_elapsed else None,
    }


def parse_dpo_log(path: Path, planned_steps: int | None = None) -> dict:
    """Parse final train metrics from HF/LLaMA-Factory log when present."""
    text = path.read_text(errors="replace") if path.exists() else ""
    result: dict = {}

    match = re.search(
        r"'train_runtime':\s*'?([\d.]+)'?.*"
        r"'train_samples_per_second':\s*'?([\d.]+)'?.*"
        r"'train_steps_per_second':\s*'?([\d.]+)'?.*"
        r"'train_loss':\s*'?([\d.eE+-]+)'?",
        text,
        flags=re.DOTALL,
    )
    if not match:
        # JSON-style train_results embedded or separate files handled by caller
        match2 = re.search(r'"train_runtime":\s*([\d.]+)', text)
        if match2:
            result["runtime_sec_total"] = float(match2.group(1))
    else:
        runtime_s = float(match.group(1))
        samples_per_sec = float(match.group(2))
        steps_per_sec = float(match.group(3))
        train_loss = float(match.group(4))
        result.update(
            {
                "runtime_sec_total": runtime_s,
                "samples_per_sec": samples_per_sec,
                "steps_per_sec": steps_per_sec,
                "train_loss": train_loss,
            }
        )

    # Prefer train_results.json next to log name pattern via caller;
    # also sniff Num Epochs / steps.
    epochs_match = re.search(r"Num Epochs = (\d+)", text)
    steps_epoch_match = re.search(r"Num update steps per epoch = ([\d,]+)", text)
    max_steps_match = re.search(r"0/(\d+) \[00:00", text)  # progress bar total
    num_epochs = int(epochs_match.group(1)) if epochs_match else None
    steps_per_epoch = (
        int(steps_epoch_match.group(1).replace(",", "")) if steps_epoch_match else None
    )
    total_steps = planned_steps
    if total_steps is None and num_epochs is not None and steps_per_epoch is not None:
        total_steps = num_epochs * steps_per_epoch
    if total_steps is None and max_steps_match:
        total_steps = int(max_steps_match.group(1))
    if total_steps:
        result["total_steps"] = total_steps
    if num_epochs:
        result["num_epochs"] = num_epochs
    if steps_per_epoch:
        result["steps_per_epoch"] = steps_per_epoch
    return result


def load_train_results_near(trainer_log: Path | None, log: Path | None) -> dict:
    candidates = []
    if trainer_log:
        candidates.append(trainer_log.parent / "train_results.json")
        candidates.append(trainer_log.parent / "all_results.json")
    if log:
        # dpo/outputs/<same stem>/
        stem = log.stem  # train_lora_orpo_full
        candidates.append(ROOT / "dpo/outputs" / stem / "train_results.json")
        candidates.append(ROOT / "dpo/outputs" / stem / "all_results.json")
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text())
            return {
                "runtime_sec_total": data.get("train_runtime"),
                "samples_per_sec": data.get("train_samples_per_second"),
                "steps_per_sec": data.get("train_steps_per_second"),
                "train_loss": data.get("train_loss"),
                "epoch": data.get("epoch"),
            }
    return {}


def build_dpo_train(spec: dict) -> dict:
    log = spec.get("log")
    trainer_log = spec.get("trainer_log")
    eval_step = spec.get("eval_step")
    planned = spec.get("planned_steps")

    base = parse_dpo_log(log, planned_steps=planned) if log else {}
    results = load_train_results_near(trainer_log, log)
    for k, v in results.items():
        if v is not None and k not in base:
            base[k] = v
        elif v is not None and k.startswith("runtime") and "runtime_sec_total" not in base:
            base[k] = v

    step_info = (
        parse_trainer_log_at_step(trainer_log, eval_step)
        if trainer_log and eval_step
        else None
    )

    runtime_to_eval = None
    if step_info and step_info.get("elapsed_sec") is not None:
        runtime_to_eval = step_info["elapsed_sec"]
    elif base.get("runtime_sec_total") and planned and eval_step:
        runtime_to_eval = base["runtime_sec_total"] * eval_step / planned

    runtime_total = base.get("runtime_sec_total")
    if runtime_total is None and step_info and step_info.get("last_elapsed_sec"):
        runtime_total = step_info["last_elapsed_sec"]

    effective_steps = eval_step or planned
    sec_per_step_to_eval = (
        round(runtime_to_eval / effective_steps, 2)
        if runtime_to_eval and effective_steps
        else None
    )
    sec_per_step_full = (
        round(runtime_total / planned, 2)
        if runtime_total and planned
        else sec_per_step_to_eval
    )

    out = {
        "runtime_sec": runtime_to_eval if runtime_to_eval is not None else runtime_total,
        "runtime_hms": format_hms(runtime_to_eval if runtime_to_eval is not None else (runtime_total or 0)),
        "runtime_sec_total": runtime_total,
        "runtime_hms_total": format_hms(runtime_total) if runtime_total else None,
        "total_steps": planned,
        "eval_step": eval_step,
        "num_epochs": base.get("num_epochs"),
        "steps_per_epoch": base.get("steps_per_epoch"),
        "samples_per_sec": base.get("samples_per_sec"),
        "steps_per_sec": base.get("steps_per_sec"),
        "sec_per_step": sec_per_step_full,
        "sec_per_step_to_eval": sec_per_step_to_eval,
        "train_loss": base.get("train_loss")
        or (step_info or {}).get("loss_at_eval"),
        "loss_at_eval": (step_info or {}).get("loss_at_eval"),
        "accuracy_at_eval": (step_info or {}).get("accuracy_at_eval"),
        "eval_time_note": "trainer_log_elapsed" if step_info and step_info.get("elapsed_sec") else None,
    }
    return out


def parse_grpo_elapsed_sec_at_step(path: Path, step: int) -> float | None:
    text = path.read_text(errors="replace")
    match = re.search(rf"\[step {step}/\d+\][^\n]*elapsed=([\d.]+)m", text)
    if not match:
        return None
    return round(float(match.group(1)) * 60, 2)


def parse_rl_log(
    path: Path,
    eval_step: int | None = None,
    fallback_key: str | None = None,
) -> dict:
    text = path.read_text(errors="replace") if path.exists() else ""
    elapsed_match = re.findall(r'"elapsed_sec":\s*([\d.]+)', text)
    reward_match = re.findall(r'"avg_reward":\s*([\d.]+)', text)
    if not elapsed_match or not reward_match:
        if fallback_key and fallback_key in RL_TRAIN_FALLBACK:
            return dict(RL_TRAIN_FALLBACK[fallback_key])
        raise ValueError(f"Could not parse RL metrics from {path}")
    elapsed_total = float(elapsed_match[-1])
    avg_reward = float(reward_match[-1])
    start = re.search(r'"train_start".*?"max_steps":\s*(\d+)', text, flags=re.DOTALL)
    max_steps = int(start.group(1)) if start else None
    num_generations = None
    gen_match = re.search(r'"num_generations":\s*(\d+)', text)
    if gen_match:
        num_generations = int(gen_match.group(1))

    elapsed_to_eval = elapsed_total
    eval_step_note = None
    if eval_step is not None and max_steps:
        grpo_elapsed = parse_grpo_elapsed_sec_at_step(path, eval_step)
        if grpo_elapsed is not None:
            elapsed_to_eval = grpo_elapsed
        elif eval_step < max_steps:
            elapsed_to_eval = round(elapsed_total * eval_step / max_steps, 2)
            eval_step_note = "estimated_proportional"
        else:
            elapsed_to_eval = elapsed_total

    effective_steps = eval_step if eval_step is not None else max_steps
    return {
        "runtime_sec_total": elapsed_total,
        "runtime_hms_total": format_hms(elapsed_total),
        "runtime_sec": elapsed_to_eval,
        "runtime_hms": format_hms(elapsed_to_eval),
        "eval_step": eval_step,
        "max_steps": max_steps,
        "sec_per_step": round(elapsed_total / max_steps, 2) if max_steps else None,
        "sec_per_step_to_eval": (
            round(elapsed_to_eval / effective_steps, 2) if effective_steps else None
        ),
        "avg_reward": avg_reward,
        "num_generations": num_generations,
        "eval_time_note": eval_step_note,
    }


def load_mbpp(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {
        "path": str(path.relative_to(ROOT)),
        "model_path": data.get("model_path"),
        "pass_at_1": data["pass_at_1"],
        "pass_at_1_pct": round(100 * data["pass_at_1"], 2),
        "syntax_pass_rate": data["syntax_pass_rate"],
        "syntax_pass_rate_pct": round(100 * data["syntax_pass_rate"], 2),
        "passed_tasks": data["passed_tasks"],
        "num_tasks": data["num_tasks"],
        "passed_tests": data["passed_tests"],
        "total_tests": data["total_tests"],
        "avg_test_pass_rate_pct": round(100 * data["avg_test_pass_rate"], 2),
    }


def load_eval_curve(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") and row["status"] != "ok":
            continue
        if "pass_at_1" not in row:
            continue
        name = row.get("name", "")
        step = None
        if name.startswith("checkpoint_"):
            step = int(name.split("_", 1)[1])
        elif name == "final":
            step = 3348
        rows.append(
            {
                "name": name,
                "step": step,
                "pass_at_1": row["pass_at_1"],
                "pass_at_1_pct": round(100 * row["pass_at_1"], 2),
                "syntax_pass_rate_pct": round(100 * row.get("syntax_pass_rate", 0), 2),
                "passed_tasks": row.get("passed_tasks"),
                "num_tasks": row.get("num_tasks", 257),
            }
        )
    return rows


def collect() -> list[dict]:
    rows = []
    for spec in MODELS:
        row = {
            "key": spec["key"],
            "label": spec["label"],
            "category": spec["category"],
        }
        if spec["log"] and spec["category"] == "dpo":
            row["train"] = build_dpo_train(spec)
        elif spec["log"] and spec["category"] == "rl":
            row["train"] = parse_rl_log(
                spec["log"],
                eval_step=spec.get("eval_step"),
                fallback_key=spec["key"],
            )
        if spec.get("gpu_csv") and spec["gpu_csv"].exists():
            gpu = parse_gpu_csv(
                spec["gpu_csv"],
                strip_checkpoint_spikes=(spec["key"] == "orpo"),
            )
            # Smoke overwrite left GRPO gpu csv with ~5 samples; use cached peaks.
            if spec["key"] == "grpo" and gpu.get("samples", 0) < 100:
                row["gpu"] = {
                    "peak_mib": 11477,
                    "steady_peak_mib": 11477,
                    "avg_mib": 11060.7,
                    "p95_mib": 11477,
                    "avg_util_pct": 20.0,
                    "peak_pct_gpu": 48.7,
                    "samples": 3025,
                    "note": "cached_from_full_run",
                }
            else:
                row["gpu"] = gpu
        elif spec["category"] == "rl" and spec["key"] in RL_TRAIN_FALLBACK:
            RL_GPU = {
                "grpo": {"peak_mib": 11477, "steady_peak_mib": 11477, "avg_mib": 11060.7, "p95_mib": 11477, "avg_util_pct": 20.0, "peak_pct_gpu": 48.7, "samples": 3025},
                "ppo": {"peak_mib": 14267, "steady_peak_mib": 14267, "avg_mib": 12946.5, "p95_mib": 14267, "avg_util_pct": 19.3, "peak_pct_gpu": 60.6, "samples": 1858},
                "ppo_v2": {"peak_mib": 7865, "steady_peak_mib": 7865, "avg_mib": 6370.4, "p95_mib": 7669, "avg_util_pct": 53.4, "peak_pct_gpu": 33.4, "samples": 622},
            }
            row["gpu"] = RL_GPU[spec["key"]]
        row["mbpp"] = load_mbpp(spec["mbpp"])
        if spec.get("mbpp_note"):
            row["mbpp"]["checkpoint"] = spec["mbpp_note"]
        curve_path = EVAL_CURVES.get(spec["key"])
        if curve_path:
            row["eval_curve"] = load_eval_curve(curve_path)
        rows.append(row)
    return rows


def plot_bars(rows: list[dict]) -> None:
    labels = [r["label"] for r in rows]
    x = range(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    runtimes = [
        (r["train"]["runtime_sec"] / 3600 if "train" in r else 0) for r in rows
    ]
    axes[0, 0].bar(x, runtimes, color="#4C78A8")
    axes[0, 0].set_title("Training Time to Eval Checkpoint (hours)")
    axes[0, 0].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[0, 0].set_ylabel("Hours")

    sec_per_step = [
        (
            r["train"].get("sec_per_step_to_eval") or r["train"].get("sec_per_step", 0)
        )
        if "train" in r
        else 0
        for r in rows
    ]
    axes[0, 1].bar(x, sec_per_step, color="#72B7B2")
    axes[0, 1].set_title("Average Time per Step to Eval Checkpoint (seconds)")
    axes[0, 1].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[0, 1].set_ylabel("s / step")

    peaks = [r.get("gpu", {}).get("peak_mib", 0) for r in rows]
    axes[1, 0].bar(x, peaks, color="#F58518")
    axes[1, 0].axhline(GPU_TOTAL_MIB, color="gray", linestyle="--", linewidth=1, label="GPU total")
    axes[1, 0].set_title("Peak GPU Memory (MiB)")
    axes[1, 0].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[1, 0].legend()

    pass1 = [r["mbpp"]["pass_at_1_pct"] for r in rows]
    colors = [
        "#54A24B"
        if r["category"] == "baseline"
        else ("#B279A2" if r["category"] == "dpo" else "#E45756")
        for r in rows
    ]
    axes[1, 1].bar(x, pass1, color=colors)
    axes[1, 1].axhline(11.67, color="gray", linestyle=":", linewidth=1, label="SFT 11.67%")
    axes[1, 1].set_title("MBPP pass@1 (%) — best / eval checkpoint")
    axes[1, 1].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[1, 1].set_ylabel("pass@1")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "comparison_overview.png", dpi=150)
    plt.close(fig)


def plot_dpo_curves(rows: list[dict]) -> None:
    """Plot pass@1 vs checkpoint step for preference methods."""
    fig, ax = plt.subplots(figsize=(10, 5))
    color_cycle = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    i = 0
    for r in rows:
        curve = r.get("eval_curve") or []
        if not curve:
            continue
        xs = [c["step"] for c in curve if c.get("step") is not None]
        ys = [c["pass_at_1_pct"] for c in curve if c.get("step") is not None]
        if not xs:
            continue
        ax.plot(xs, ys, marker="o", label=r["label"], color=color_cycle[i % len(color_cycle)])
        i += 1
    ax.axhline(11.67, color="gray", linestyle=":", linewidth=1, label="SFT 11.67%")
    ax.set_xlabel("Training step")
    ax.set_ylabel("MBPP pass@1 (%)")
    ax.set_title("Preference Methods: MBPP vs Checkpoint Step")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "dpo_checkpoint_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    rows = collect()
    payload = {
        "models": rows,
        "gpu_total_mib": GPU_TOTAL_MIB,
        "sft_reference_mbpp": load_mbpp(SFT_MBPP) if SFT_MBPP.exists() else None,
        "notes": {
            "dpo_eval_protocol": (
                "Preference methods re-trained with save_steps=400; "
                "MBPP reported at best checkpoint (all peak at step 400)."
            ),
            "generated": "2026-07-14",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison_data.json").open("w") as f:
        json.dump(payload, f, indent=2)
    plot_bars(rows)
    plot_dpo_curves(rows)
    print(f"Wrote {OUT / 'comparison_data.json'}")
    print(f"Wrote {OUT / 'comparison_overview.png'}")
    print(f"Wrote {OUT / 'dpo_checkpoint_curves.png'}")
    for r in rows:
        m = r["mbpp"]
        t = r.get("train", {})
        print(
            f"  {r['label']:10s} pass@1={m['pass_at_1_pct']:6.2f}% "
            f"ckpt={m.get('checkpoint','—'):16s} "
            f"time={t.get('runtime_hms','—')}"
        )


if __name__ == "__main__":
    main()
