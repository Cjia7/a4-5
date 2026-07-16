#!/usr/bin/env python3
"""Unified evaluation for multiple DPO loss variants on MBPP.

This script evaluates one or more trained model directories with the same
MBPP benchmark settings and produces a comparable summary. It reuses the
project's existing MBPP-style prompts and execution-based checks, and
avoids generating duplicates for the same model when `--predictions` are
already available.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LLAMA_FACTORY_DIR = PROJECT_ROOT / "LlamaFactory"

DEFAULT_MODEL_DIRS = [
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_full_dpo_qlora",
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_lora_dpo_sigmoid",
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_lora_dpo_hinge",
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_lora_dpo_ipo",
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_lora_dpo_orpo",
    PROJECT_ROOT / "dpo" / "outputs" / "qwen15_code_lora_dpo_simpo",
]
BASELINE_LABEL = "dpo_sigmoid"
DEFAULT_MBPP_DIR = PROJECT_ROOT.parent / "mbpp"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dpo" / "outputs" / "loss_compare"
DEFAULT_CHECKPOINT = "last"


def env() -> dict[str, str]:
    current = os.environ.copy()
    current["PYTHONPATH"] = f"{LLAMA_FACTORY_DIR / 'src'}:{current.get('PYTHONPATH', '')}"
    current.setdefault("HF_DATASETS_OFFLINE", "1")
    current.setdefault("TRANSFORMERS_OFFLINE", "1")
    current.setdefault("WANDB_DISABLED", "true")
    current.setdefault("TOKENIZERS_PARALLELISM", "false")
    return current


def model_label(model_path: Path) -> str:
    name = model_path.name
    if name.startswith("qwen15_code_lora_dpo_"):
        return name.replace("qwen15_code_lora_dpo_", "dpo_", 1)
    if name.startswith("qwen15_code_full_dpo_"):
        return name.replace("qwen15_code_full_dpo_", "dpo_", 1)
    return name


def resolve_checkpoint(model_path: Path, checkpoint: str) -> Path:
    if checkpoint == "last":
        candidates = sorted(model_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* found under {model_path}")
        return candidates[-1]
    if checkpoint == "best":
        # LLaMA-Factory does not always write best. Fall back to last for consistency.
        candidates = sorted(model_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* found under {model_path}")
        return candidates[-1]
    return model_path / checkpoint


def run_mbpp_eval(
    model_path: Path,
    mbpp_dir: Path,
    predictions_out: Path,
    *,
    checkpoint: str,
    prompt_mode: str,
    split: str,
    max_new_tokens: int,
    batch_size: int,
    test_timeout: float,
    memory_mb: int,
    trust_remote_code: bool,
    include_challenge_tests: bool,
    config: str,
) -> Path:
    script = PROJECT_ROOT / "dpo" / "scripts" / "mbpp_eval_dpo.py"
    cmd = [
        sys.executable,
        str(script),
        "--mbpp_dir",
        str(mbpp_dir),
        "--model_path",
        str(resolve_checkpoint(model_path, checkpoint)),
        "--output_dir",
        str(predictions_out.parent),
        "--config",
        config,
        "--split",
        split,
        "--prompt_mode",
        prompt_mode,
        "--max_new_tokens",
        str(max_new_tokens),
        "--batch_size",
        str(batch_size),
        "--test_timeout",
        str(test_timeout),
        "--memory_mb",
        str(memory_mb),
        "--trust_remote_code",
        "true" if trust_remote_code else "false",
        "--predictions",
        str(predictions_out),
    ]
    if include_challenge_tests:
        cmd.append("--include_challenge_tests")

    if predictions_out.exists():
        return predictions_out

    print(f"[eval] Generating for {model_label(model_path)} -> {predictions_out}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env(), check=True)
    return predictions_out


def load_metrics(predictions_out: Path) -> dict[str, Any]:
    metrics_path = predictions_out.parent / "mbpp_metrics.json"
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified eval for DPO loss variants.")
    parser.add_argument(
        "--model_dirs",
        nargs="+",
        default=[str(path) for path in DEFAULT_MODEL_DIRS],
        help="Model output directories to evaluate.",
    )
    parser.add_argument("--mbpp_dir", type=Path, default=DEFAULT_MBPP_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="last, best, or a specific checkpoint subdir name.")
    parser.add_argument("--prompt_mode", choices=("zero_shot", "one_shot", "three_shot"), default="zero_shot")
    parser.add_argument("--prompt_task_ids", default="2,3,4")
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", choices=("sanitized", "full"), default="sanitized")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--test_timeout", type=float, default=5.0)
    parser.add_argument("--memory_mb", type=int, default=1024)
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument("--include_challenge_tests", action="store_true")
    parser.add_argument("--skip_generation", action="store_true", help="Only aggregate existing prediction/metrics files.")
    parser.add_argument("--summary_name", default="loss_compare_summary.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dirs = [Path(p).resolve() for p in args.model_dirs]

    rows = []
    for model_path in model_dirs:
        label = model_label(model_path)
        prediction_name = f"{label}_mbpp_generations.jsonl"
        predictions_out = args.output_dir / prediction_name
        summary = {
            "model_path": str(model_path),
            "label": label,
            "checkpoint": args.checkpoint,
            "prediction_path": str(predictions_out),
        }

        if not args.skip_generation:
            try:
                run_mbpp_eval(
                    model_path,
                    args.mbpp_dir,
                    predictions_out,
                    checkpoint=args.checkpoint,
                    prompt_mode=args.prompt_mode,
                    split=args.split,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                    test_timeout=args.test_timeout,
                    memory_mb=args.memory_mb,
                    trust_remote_code=args.trust_remote_code,
                    include_challenge_tests=args.include_challenge_tests,
                    config=args.config,
                )
            except Exception as exc:
                summary["status"] = f"error: {exc}"
                rows.append(summary)
                continue

        metrics = load_metrics(predictions_out)
        summary["status"] = "ok"
        summary.update({k: metrics.get(k) for k in metrics.keys()})
        rows.append(summary)

    baseline = next((item for item in rows if item.get("label") == BASELINE_LABEL), {})
    baseline_pass_at_1 = baseline.get("pass_at_1")
    for row in rows:
        if baseline_pass_at_1 is not None and row.get("pass_at_1") is not None:
            row["pass_at_1_delta_vs_sigmoid"] = row["pass_at_1"] - baseline_pass_at_1
        else:
            row["pass_at_1_delta_vs_sigmoid"] = None

    summary_path = args.output_dir / args.summary_name
    with summary_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    try:
        df = pd.DataFrame(rows)
        csv_path = args.output_dir / "loss_compare_summary.csv"
        df.to_csv(csv_path, index=False)
    except Exception:
        csv_path = None

    print(f"Wrote summary to {summary_path}")
    if csv_path is not None:
        print(f"Wrote CSV to {csv_path}")
    print("\nComparison:")
    for row in rows:
        delta = row.get("pass_at_1_delta_vs_sigmoid")
        delta_text = f"{delta:+.4f}" if isinstance(delta, (int, float)) else "NA"
        print(
            f"- {row.get('label', 'unknown'):>28} | "
            f"pass@1={row.get('pass_at_1', 'NA'):.4f} | "
            f"delta_sigmoid={delta_text} | "
            f"syntax={row.get('syntax_pass_rate', 'NA'):.4f} | "
            f"avg_test={row.get('avg_test_pass_rate', 'NA'):.4f} | "
            f"status={row.get('status', 'unknown')}"
        )


if __name__ == "__main__":
    main()
