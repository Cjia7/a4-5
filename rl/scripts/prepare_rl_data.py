#!/usr/bin/env python3
"""Prepare MBPP-based prompts + metadata for RL (PPO) training."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any


ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MBPP_DIR = Path(
    os.environ.get(
        "MBPP_DIR",
        str(
            ASSIGNMENT_ROOT / "mbpp"
            if (ASSIGNMENT_ROOT / "mbpp").exists()
            else ASSIGNMENT_ROOT.parent / "mbpp"
        ),
    )
)
DEFAULT_OUTPUT_DIR = ASSIGNMENT_ROOT / "rl" / "data"

OFFICIAL_PROMPT_TEMPLATE = (
    "You are an expert Python programmer, and here is your task: {prompt} "
    "Your code should pass these tests:\n\n{tests}\n[BEGIN]\n{code}\n[DONE]"
)
TASK_MARKER = "[RL_TASK_ID:{task_id}]"
FUNC_DEF_RE = re.compile(r"def\s+(\w+)\s*\(")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RL prompts from MBPP")
    parser.add_argument("--mbpp_dir", type=Path, default=DEFAULT_MBPP_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", choices=("sanitized", "full"), default="sanitized")
    parser.add_argument("--splits", default="train,validation", help="Comma-separated MBPP splits for RL training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=0, help="0 means keep all rows.")
    parser.add_argument(
        "--include_task_marker",
        action="store_true",
        default=False,
        help="If set, append [RL_TASK_ID] to the visible prompt (legacy). Default: store task_id separately.",
    )
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").strip()


def listify(value: Any) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if str(value).strip():
        return [str(value)]
    return []


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    except Exception:
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")


def load_split(mbpp_dir: Path, config: str, split: str) -> list[dict[str, Any]]:
    path = mbpp_dir / config / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing MBPP split: {path}")
    return read_parquet_rows(path)


def row_prompt(row: dict[str, Any], config: str) -> str:
    key = "prompt" if config == "sanitized" else "text"
    return normalize_text(row.get(key))


def row_setup(row: dict[str, Any], config: str) -> str:
    if config == "sanitized":
        return "\n".join(listify(row.get("test_imports")))
    return normalize_text(row.get("test_setup_code"))


def row_tests(row: dict[str, Any]) -> list[str]:
    return listify(row.get("test_list"))


def extract_function_name(code: str) -> str:
    match = FUNC_DEF_RE.search(code or "")
    return match.group(1) if match else ""


def build_instruction(row: dict[str, Any], config: str, include_task_marker: bool) -> str:
    prompt = row_prompt(row, config)
    tests = row_tests(row)
    block = OFFICIAL_PROMPT_TEMPLATE.format(prompt=prompt, tests="\n".join(tests), code="")
    block = block.rsplit("[DONE]", 1)[0]
    if include_task_marker:
        block = f"{block}\n{TASK_MARKER.format(task_id=int(row['task_id']))}"
    return block


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    rows: list[dict[str, Any]] = []
    for split in [part.strip() for part in args.splits.split(",") if part.strip()]:
        rows.extend(load_split(args.mbpp_dir, args.config, split))

    random.shuffle(rows)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    train_rows: list[dict[str, Any]] = []
    meta_tasks: list[dict[str, Any]] = []
    for row in rows:
        task_id = int(row["task_id"])
        reference_code = normalize_text(row.get("code"))
        instruction = build_instruction(row, args.config, args.include_task_marker)
        train_rows.append({"instruction": instruction, "input": "", "task_id": str(task_id)})
        meta_tasks.append(
            {
                "task_id": str(task_id),
                "prompt": row_prompt(row, args.config),
                "reference_code": reference_code,
                "expected_func_name": extract_function_name(reference_code),
                "setup_code": row_setup(row, args.config),
                "tests": row_tests(row),
                "source_split": args.splits,
            }
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    save_json(output_dir / "code_rl_train.json", train_rows)
    save_json(output_dir / "code_rl_meta.json", {"tasks": meta_tasks})
    save_json(
        output_dir / "dataset_info.json",
        {
            "code_rl_train": {
                "file_name": "code_rl_train.json",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                },
            }
        },
    )

    stats = {
        "num_samples": len(train_rows),
        "splits": args.splits,
        "config": args.config,
        "mbpp_dir": str(args.mbpp_dir),
        "train_file": str(output_dir / "code_rl_train.json"),
        "meta_file": str(output_dir / "code_rl_meta.json"),
    }
    save_json(output_dir / "code_rl_statistics.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
