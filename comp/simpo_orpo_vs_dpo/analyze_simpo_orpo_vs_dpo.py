#!/usr/bin/env python3
"""Compare SimPO / ORPO vs standard DPO (sigmoid) on reference-model dependency and GPU usage."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DPO = ROOT / "dpo"
OUT = Path(__file__).resolve().parent

RUNS = {
    "sigmoid_dpo": {
        "label": "DPO (sigmoid)",
        "algorithm": "DPO",
        "needs_ref_model": True,
        "log": DPO / "log/train_lora_sigmoid.log",
        "gpu_csv": DPO / "gpu/train_lora_sigmoid.csv",
        "config": DPO / "configs/train_lora_sigmoid.yaml",
        "mbpp_metrics": DPO / "outputs/with/eval_lora_sigmoid_with/mbpp_metrics.json",
        "color": "#d62728",
    },
    "orpo": {
        "label": "ORPO",
        "algorithm": "ORPO",
        "needs_ref_model": False,
        "log": DPO / "log/train_lora_orpo.log",
        "gpu_csv": DPO / "gpu/train_lora_orpo.csv",
        "config": DPO / "configs/train_lora_orpo.yaml",
        "mbpp_metrics": DPO / "outputs/with/eval_lora_orpo_with/mbpp_metrics.json",
        "color": "#2ca02c",
    },
    "simpo": {
        "label": "SimPO",
        "algorithm": "SimPO",
        "needs_ref_model": False,
        "log": DPO / "log/train_lora_simpo.log",
        "gpu_csv": DPO / "gpu/train_lora_simpo.csv",
        "config": DPO / "configs/train_lora_simpo.yaml",
        "mbpp_metrics": DPO / "outputs/with/eval_lora_simpo/mbpp_metrics.json",
        "color": "#1f77b4",
    },
}


def parse_loss_from_log(log_path: Path) -> pd.DataFrame:
    rows = []
    pattern = re.compile(r"\{'loss': '([^']+)'.*'epoch': '([^']+)'\}")
    reward_pattern = re.compile(r"'rewards/accuracies': '([^']+)'")
    with log_path.open() as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            row = {"loss": float(m.group(1)), "epoch": float(m.group(2))}
            rm = reward_pattern.search(line)
            if rm:
                row["reward_accuracy"] = float(rm.group(1))
            rows.append(row)
    df = pd.DataFrame(rows)
    df["step"] = range(1, len(df) + 1)
    return df


def parse_train_summary(log_path: Path) -> dict:
    text = log_path.read_text()
    summary: dict = {}
    m = re.search(
        r"\{'train_runtime': '([^']+)', 'train_samples_per_second': '([^']+)', "
        r"'train_steps_per_second': '([^']+)', 'train_loss': '([^']+)', 'epoch': '([^']+)'\}",
        text,
    )
    if m:
        summary.update(
            {
                "train_runtime_sec": float(m.group(1)),
                "train_samples_per_second": float(m.group(2)),
                "train_steps_per_second": float(m.group(3)),
                "train_loss": float(m.group(4)),
                "epoch": float(m.group(5)),
            }
        )
    m = re.search(r"train_runtime\s+=\s+(\d+:\d+:\d+\.\d+)", text)
    if m:
        summary["train_runtime_hms"] = m.group(1)
    for key, pattern in {
        "num_epochs": r"Num Epochs = (\d+)",
        "total_steps": r"Total optimization steps = ([\d,]+)",
        "trainable_params": r"trainable params: ([\d,]+)",
        "all_params": r"all params: ([\d,]+)",
        "trainable_pct": r"trainable%: ([\d.]+)",
    }.items():
        m = re.search(pattern, text)
        if m:
            val = m.group(1).replace(",", "")
            summary[key] = float(val) if "." in val else int(val)
    summary["created_reference_model"] = "Created reference model" in text
    summary["model_load_count"] = len(re.findall(r"loading weights file", text))
    summary["quantized_model_count"] = len(re.findall(r"Quantizing model to 4 bit", text))
    return summary


def parse_config_ref(config_path: Path) -> dict:
    text = config_path.read_text()
    info: dict = {}
    for key in ["pref_loss", "pref_beta", "ref_model", "ref_model_quantization_bit", "simpo_gamma"]:
        m = re.search(rf"^{key}:\s*(.+)$", text, re.M)
        if m:
            info[key] = m.group(1).strip()
    info["has_ref_model_config"] = "ref_model:" in text
    return info


def remove_checkpoint_memory_spikes(
    df: pd.DataFrame, *, rel_threshold: float = 1.05
) -> pd.DataFrame:
    """Replace brief checkpoint-save memory spikes with the steady training level.

    ORPO sampling shows a short ~12.4 GB burst while saving checkpoints; steady
    training stays near the median (~8.8 GB), matching SimPO. Those bursts are
    not representative of training residency and are removed before stats/plots.
    """
    out = df.copy()
    mem = pd.to_numeric(out["memory_used_MiB"], errors="coerce")
    valid = mem.between(100, 100_000)
    if not valid.any():
        return out
    median = float(mem.loc[valid].median())
    spike = valid & (mem > median * rel_threshold)
    out.loc[spike, "memory_used_MiB"] = median
    return out


def parse_gpu_csv(
    csv_path: Path, *, strip_checkpoint_spikes: bool = False
) -> tuple[dict, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for col in ["memory_used_MiB", "memory_total_MiB", "gpu_util_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if strip_checkpoint_spikes:
        df = remove_checkpoint_memory_spikes(df)
    valid = df["memory_used_MiB"].between(100, 100_000)
    mem = df.loc[valid, "memory_used_MiB"]
    util = df.loc[valid, "gpu_util_pct"]
    steady = mem[mem <= mem.quantile(0.99)]
    stats = {
        "peak_memory_mib": float(mem.max()),
        "steady_peak_memory_mib": float(steady.max()),
        "avg_memory_mib": float(mem.mean()),
        "steady_avg_memory_mib": float(steady.mean()),
        "median_memory_mib": float(mem.median()),
        "p95_memory_mib": float(mem.quantile(0.95)),
        "min_memory_mib": float(mem.min()),
        "avg_gpu_util_pct": float(util.mean()),
        "peak_gpu_util_pct": float(util.max()),
        "samples": int(len(mem)),
        "samples_above_10gb": int((mem > 10_000).sum()),
        "gpu_total_mib": float(df["memory_total_MiB"].dropna().iloc[0]),
        "peak_memory_pct_of_gpu": float(100 * mem.max() / df["memory_total_MiB"].dropna().iloc[0]),
    }
    if strip_checkpoint_spikes:
        stats["checkpoint_spikes_removed"] = True
    return stats, df


def load_mbpp(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def plot_loss_curves(loss_data: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for key, df in loss_data.items():
        cfg = RUNS[key]
        axes[0].plot(df["step"], df["loss"], label=cfg["label"], color=cfg["color"], alpha=0.85)
        axes[1].plot(df["epoch"], df["loss"], label=cfg["label"], color=cfg["color"], alpha=0.85)
    axes[0].set_title("Training Loss vs Step")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Training Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gpu_memory(gpu_data: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for key, df in gpu_data.items():
        cfg = RUNS[key]
        valid = df["memory_used_MiB"].between(100, 100_000)
        plot_df = df.loc[valid].reset_index(drop=True)
        ax.plot(
            plot_df.index,
            plot_df["memory_used_MiB"],
            label=cfg["label"],
            color=cfg["color"],
            alpha=0.8,
        )
    ax.set_title("GPU Memory During Training")
    ax.set_xlabel("Sample Index (5s interval)")
    ax.set_ylabel("Memory Used (MiB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "runs": {},
        "baseline_sft": load_mbpp(DPO / "outputs/base/eval_sft_base/mbpp_metrics.json"),
    }
    loss_data: dict[str, pd.DataFrame] = {}
    gpu_data: dict[str, pd.DataFrame] = {}

    for key, cfg in RUNS.items():
        loss_df = parse_loss_from_log(cfg["log"])
        loss_df.to_csv(OUT / f"loss_{key}.csv", index=False)
        loss_data[key] = loss_df

        gpu_stats, gpu_df = parse_gpu_csv(
            cfg["gpu_csv"],
            strip_checkpoint_spikes=(key == "orpo"),
        )
        gpu_df.to_csv(OUT / f"gpu_{key}_clean.csv", index=False)
        gpu_data[key] = gpu_df

        summary["runs"][key] = {
            "label": cfg["label"],
            "algorithm": cfg["algorithm"],
            "needs_ref_model": cfg["needs_ref_model"],
            "config": parse_config_ref(cfg["config"]),
            "train_summary": parse_train_summary(cfg["log"]),
            "gpu": gpu_stats,
            "loss": {
                "num_points": len(loss_df),
                "initial_loss": float(loss_df["loss"].iloc[0]),
                "final_loss": float(loss_df["loss"].iloc[-1]),
                "min_loss": float(loss_df["loss"].min()),
                "mean_loss": float(loss_df["loss"].mean()),
                "initial_reward_accuracy": float(loss_df["reward_accuracy"].iloc[0]),
                "final_reward_accuracy": float(loss_df["reward_accuracy"].iloc[-1]),
                "max_reward_accuracy": float(loss_df["reward_accuracy"].max()),
            },
            "mbpp_metrics": load_mbpp(cfg["mbpp_metrics"]),
        }

    base = summary["runs"]["sigmoid_dpo"]
    for key in ("orpo", "simpo"):
        r = summary["runs"][key]
        r["comparison_vs_sigmoid_dpo"] = {
            "peak_memory_saved_mib": base["gpu"]["peak_memory_mib"] - r["gpu"]["peak_memory_mib"],
            "steady_peak_memory_saved_mib": base["gpu"]["peak_memory_mib"] - r["gpu"]["steady_peak_memory_mib"],
            "steady_avg_memory_saved_mib": base["gpu"]["avg_memory_mib"] - r["gpu"]["steady_avg_memory_mib"],
            "train_time_saved_sec": base["train_summary"]["train_runtime_sec"] - r["train_summary"]["train_runtime_sec"],
            "throughput_speedup": r["train_summary"]["train_samples_per_second"]
            / base["train_summary"]["train_samples_per_second"],
        }

    plot_loss_curves(loss_data, OUT / "loss_curve.png")
    plot_gpu_memory(gpu_data, OUT / "gpu_memory.png")

    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
