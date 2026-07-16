"""Shared helpers for PPO / GRPO RL training scripts."""
# 把 prepare_rl_data.py 产出的 json 转换为训练脚本能用的结构，
# 并在发给 reward server 之前添加 task_id 标记；同时加载 configs/*.yaml。
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TASK_ID_MARKER_RE = re.compile(r"\[RL_TASK_ID:(\d+)\]")
TASK_ID_TRAILER_RE = re.compile(r"\s*\[RL_TASK_ID:\d+\]\s*$")

# YAML 字段名 → TrainConfig 字段名的别名
_CONFIG_ALIASES: dict[str, str] = {
    "model_name_or_path": "model_path",
    "num_train_epochs": "num_epochs",
    "per_device_train_batch_size": "batch_size",
}


@dataclass
class RLTrainingSample:
    instruction: str
    task_id: str | None = None


def load_training_samples(path: Path) -> list[RLTrainingSample]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    samples: list[RLTrainingSample] = []
    for row in rows:
        instruction = str(row.get("instruction", "")).strip()
        if not instruction:
            continue

        task_id = str(row.get("task_id", "")).strip() or None
        match = TASK_ID_MARKER_RE.search(instruction)
        if match:
            if not task_id:
                task_id = match.group(1)
            instruction = TASK_ID_TRAILER_RE.sub("", instruction).strip()

        samples.append(RLTrainingSample(instruction=instruction, task_id=task_id))
    return samples


def build_reward_message(decoded_message: str, task_id: str | None) -> str:
    """Append hidden task id for the reward server without changing the model prompt."""
    if not task_id:
        return decoded_message
    if TASK_ID_MARKER_RE.search(decoded_message):
        return decoded_message
    return f"{decoded_message.rstrip()}\n[RL_TASK_ID:{task_id}]"


def load_train_yaml(path: Path | str) -> dict[str, Any]:
    """Load an RL training YAML config and normalize alias keys."""
    import yaml

    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {cfg_path}")

    out: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        out[_CONFIG_ALIASES.get(str(key), str(key))] = value
    return out


def resolve_path_value(value: Any, project_root: Path) -> Path:
    """Resolve relative paths against the assignment project root."""
    path = Path(str(value))
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path
