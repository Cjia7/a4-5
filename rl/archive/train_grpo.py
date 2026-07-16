#!/usr/bin/env python3
"""独立 GRPO 训练脚本：基于 HTTP reward server 的代码 RL 对齐。

技术栈：
  - transformers AutoModelForCausalLM + PEFT LoRA（仅训练 q_proj / v_proj）
  - 手写 GRPO 更新逻辑（无需 Value Head / Critic）

GRPO（Group Relative Policy Optimization）核心思路：
  1. 每个 prompt 采样 G 条 completion，构成一个 reward group
  2. 在组内对 reward 做标准化，得到相对 advantage（无需 Critic）
  3. 用 PPO 式 clipped policy gradient + KL 惩罚更新 LoRA

每个训练 step：采样 prompt → 每题生成 G 条代码 → HTTP 打分 → 组内归一化 advantage → GRPO 更新。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from trl.trainer.utils import selective_log_softmax


# 项目根目录，保证能 import rl.scripts.rl_train_utils
ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from rl.scripts.rl_train_utils import (
    build_reward_message,
    load_train_yaml,
    load_training_samples,
    resolve_path_value,
)


# 默认路径与 reward server 地址
DEFAULT_MODEL = ASSIGNMENT_ROOT / "sft" / "outputs_cgh" / "qwen15_sft_with_signature"
DEFAULT_DATA = ASSIGNMENT_ROOT / "rl" / "data" / "code_rl_train.json"
DEFAULT_OUTPUT = ASSIGNMENT_ROOT / "rl" / "outputs" / "train_lora_grpo"
DEFAULT_REWARD_URL = "http://127.0.0.1:8765/v1/reward"


@dataclass
class TrainConfig:
    """GRPO 训练超参数配置。"""

    model_path: Path  # SFT 基座模型路径
    data_path: Path  # 训练 prompt 文件（code_rl_train.json）
    output_dir: Path  # checkpoint 与日志输出目录
    reward_url: str  # HTTP reward server 地址
    lora_rank: int = 8  # LoRA 秩
    lora_alpha: int = 16  # LoRA 缩放系数
    lora_dropout: float = 0.05
    learning_rate: float = 1e-5
    batch_size: int = 1  # 每步采样题目数
    num_generations: int = 4  # 每个 prompt 采样几条 completion（GRPO 的 G）
    grpo_epochs: int = 2  # 同一批 rollout 重复优化的轮数
    max_steps: int = 100  # 总训练步数
    max_new_tokens: int = 512  # 生成代码的最大 token 数
    cutoff_len: int = 1024  # prompt 截断长度
    cliprange: float = 0.2  # PPO clip 范围 [1-ε, 1+ε]
    kl_coef: float = 0.04  # KL 惩罚系数，约束不偏离 SFT base
    advantage_eps: float = 1e-8  # 组内 advantage 标准化时的数值稳定项
    seed: int = 42
    save_steps: int = 50  # 每隔多少步保存 checkpoint
    logging_steps: int = 5  # 每隔多少步打印详细 stats
    temperature: float = 0.8  # 生成温度（较高，鼓励探索多样 completion）
    top_p: float = 0.9  # nucleus sampling
    resume_from_checkpoint: Path | None = None  # LoRA checkpoint 路径


def parse_args() -> TrainConfig:
    """解析命令行 / YAML 配置并构造 TrainConfig。

    优先读取 `--config`；命令行参数覆盖 YAML 中的同名字段。
    """
    parser = argparse.ArgumentParser(description="GRPO training with code reward API")
    parser.add_argument("--config", type=Path, default=None, help="YAML config under rl/configs/")
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--data_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--reward_url", default=None)
    parser.add_argument("--max_steps", type=int, default=None, help="0 表示由 num_epochs 推算")
    parser.add_argument("--num_epochs", type=float, default=None, help="max_steps=0 时，steps = epochs * ceil(n/batch)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_generations", type=int, default=None)
    parser.add_argument("--grpo_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=None)
    parser.add_argument("--kl_coef", type=float, default=None)
    parser.add_argument("--cliprange", type=float, default=None)
    parser.add_argument("--advantage_eps", type=float, default=None)
    parser.add_argument("--cutoff_len", type=int, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=Path, default=None)
    args = parser.parse_args()

    yaml_cfg: dict[str, Any] = {}
    if args.config is not None:
        yaml_cfg = load_train_yaml(args.config)
        stage = str(yaml_cfg.get("stage", "grpo")).lower()
        if stage != "grpo":
            raise SystemExit(f"Config stage={stage!r} is not grpo: {args.config}")

    def pick(cli_value: Any, *yaml_keys: str, default: Any) -> Any:
        if cli_value is not None:
            return cli_value
        for key in yaml_keys:
            if key in yaml_cfg and yaml_cfg[key] is not None:
                return yaml_cfg[key]
        return default

    model_path = resolve_path_value(pick(args.model_path, "model_path", default=DEFAULT_MODEL), ASSIGNMENT_ROOT)
    data_path = resolve_path_value(pick(args.data_path, "data_path", default=DEFAULT_DATA), ASSIGNMENT_ROOT)
    output_dir = resolve_path_value(pick(args.output_dir, "output_dir", default=DEFAULT_OUTPUT), ASSIGNMENT_ROOT)
    resume_raw = pick(args.resume_from_checkpoint, "resume_from_checkpoint", default=None)
    resume_from = resolve_path_value(resume_raw, ASSIGNMENT_ROOT) if resume_raw else None

    cfg = TrainConfig(
        model_path=model_path,
        data_path=data_path,
        output_dir=output_dir,
        reward_url=str(pick(args.reward_url, "reward_url", default=DEFAULT_REWARD_URL)),
        max_steps=int(pick(args.max_steps, "max_steps", default=0)),
        batch_size=int(pick(args.batch_size, "batch_size", default=1)),
        num_generations=int(pick(args.num_generations, "num_generations", default=4)),
        grpo_epochs=int(pick(args.grpo_epochs, "grpo_epochs", default=2)),
        learning_rate=float(pick(args.learning_rate, "learning_rate", default=1e-5)),
        save_steps=int(pick(args.save_steps, "save_steps", default=50)),
        logging_steps=int(pick(args.logging_steps, "logging_steps", default=5)),
        kl_coef=float(pick(args.kl_coef, "kl_coef", default=0.04)),
        cliprange=float(pick(args.cliprange, "cliprange", default=0.2)),
        advantage_eps=float(pick(args.advantage_eps, "advantage_eps", default=1e-8)),
        cutoff_len=int(pick(args.cutoff_len, "cutoff_len", default=1024)),
        lora_rank=int(pick(args.lora_rank, "lora_rank", default=8)),
        lora_alpha=int(pick(args.lora_alpha, "lora_alpha", default=16)),
        lora_dropout=float(pick(args.lora_dropout, "lora_dropout", default=0.05)),
        max_new_tokens=int(pick(args.max_new_tokens, "max_new_tokens", default=512)),
        temperature=float(pick(args.temperature, "temperature", default=0.8)),
        top_p=float(pick(args.top_p, "top_p", default=0.9)),
        seed=int(pick(args.seed, "seed", default=42)),
    )

    num_epochs = float(pick(args.num_epochs, "num_epochs", default=0))
    # 根据 epoch 数推算 max_steps：例如 3 epoch × 163 题 = 489 steps
    if cfg.max_steps <= 0:
        if num_epochs <= 0:
            cfg.max_steps = 100
        else:
            num_samples = len(load_training_samples(cfg.data_path))
            steps_per_epoch = max(1, math.ceil(num_samples / cfg.batch_size))
            cfg.max_steps = int(num_epochs * steps_per_epoch)

    cfg.resume_from_checkpoint = resume_from
    return cfg


def load_prompts(path: Path) -> list[str]:
    """从训练数据文件加载 prompt 文本列表。"""
    return [sample.instruction for sample in load_training_samples(path)]


def apply_chat_template(tokenizer: Any, prompt: str) -> str:
    """将 MBPP instruction 包装为 Qwen chat 模板格式。

    add_generation_prompt=True 会在末尾添加 assistant 起始标记，模型从此处续写代码。
    """
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def fetch_rewards(reward_url: str, messages: list[str]) -> list[float]:
    """调用 HTTP reward server，返回每条 message 的标量 reward。"""
    response = requests.post(
        reward_url,
        json={"model": "model", "messages": messages},
        headers={"Content-Type": "application/json"},
        timeout=120,  # 代码执行可能较慢
    )
    response.raise_for_status()
    return [float(x) for x in response.json()["scores"]]


def pad_sequences(sequences: list[torch.Tensor], pad_value: int) -> tuple[torch.Tensor, torch.Tensor]:
    """将不等长 token 序列 pad 为 batch，返回 (input_ids, attention_mask)。"""
    max_len = max(seq.size(0) for seq in sequences)
    batch = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.bool)
    for i, seq in enumerate(sequences):
        batch[i, : seq.size(0)] = seq
        mask[i, : seq.size(0)] = True
    return batch, mask


def build_model_and_tokenizer(cfg: TrainConfig, device: torch.device) -> tuple[Any, Any]:
    """构建 GRPO 策略模型：SFT base + LoRA（无 Value Head）。

    """
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_path), trust_remote_code=True)
    tokenizer.padding_side = "left"  # 左 padding，batch generate 时更自然
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if cfg.resume_from_checkpoint and cfg.resume_from_checkpoint.exists():
        # 续训：checkpoint 目录已含 LoRA 权重
        model = AutoModelForCausalLM.from_pretrained(
            str(cfg.resume_from_checkpoint),
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        print(f"Resumed LoRA weights from {cfg.resume_from_checkpoint}", flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(cfg.model_path),
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.train()
    return model, tokenizer


def generate_responses(
    model: Any,
    tokenizer: Any,
    query_tensors: list[torch.Tensor],
    cfg: TrainConfig,
) -> list[torch.Tensor]:
    """Rollout 阶段：用当前策略采样生成 response（代码）token 序列。

    注意：GRPO 会将同一 query 复制 G 份传入此函数，从而对每题采样多条不同 completion。
    """
    device = next(model.parameters()).device
    input_ids, attention_mask = pad_sequences(query_tensors, tokenizer.pad_token_id)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    gen_cfg = GenerationConfig(
        max_new_tokens=cfg.max_new_tokens,
        do_sample=True,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )
    responses: list[torch.Tensor] = []
    for i, query in enumerate(query_tensors):
        # 只保留 query 之后的 token，即模型新生成的部分
        responses.append(output[i, query.size(0) :].detach().cpu())
    return responses


def ensure_response(response: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """保证 response 非空；空生成时回退为单个 EOS token，避免 log prob 计算出错。"""
    if response.numel() == 0:
        return torch.tensor([eos_token_id], dtype=torch.long)
    return response


def forward_logprobs(
    model: Any,
    query: torch.Tensor,
    response: torch.Tensor,
    *,
    use_ref: bool,
) -> torch.Tensor:
    """前向传播：计算 response 部分每个 token 的 log prob。

    Args:
        use_ref: True 时关闭 LoRA（disable_adapter），得到 reference 策略的 log prob；
                 False 时使用当前策略（LoRA 开启）。

    Returns:
        response_logprobs: 每个 response token 的 log 概率，shape [response_len]
    """
    device = next(model.parameters()).device
    response = ensure_response(response, model.config.eos_token_id).to(device)
    input_ids = torch.cat([query.to(device), response], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)

    if use_ref and hasattr(model, "disable_adapter"):
        # 关闭 LoRA → 等价于 reference model（SFT base 权重）
        ctx = model.disable_adapter()
    else:
        ctx = nullcontext()
    with ctx:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits
    context_length = query.size(0)
    # logits[t] 预测 token[t+1]；取 response 对应的 logits 段
    response_logits = logits[:, context_length - 1 : -1, :]
    # 取出实际生成 token 的 log 概率
    return selective_log_softmax(response_logits, response.unsqueeze(0)).squeeze(0)


class nullcontext:
    """空上下文管理器，用于 use_ref=False 时替代 disable_adapter()。"""

    def __enter__(self):
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def compute_group_advantages(reward_groups: list[list[float]], eps: float) -> list[list[float]]:
    """GRPO 核心：在每组 G 条 completion 内对 reward 做标准化，得到相对 advantage。

    公式：A_i = (r_i - mean(group)) / (std(group) + eps)

    组内均值约为 0、方差约为 1，使模型学习「同题多条答案中谁更好」，
    无需 Critic 估计 baseline。与 PPO 直接用原始 reward 作为 advantage 不同。
    """
    advantages: list[list[float]] = []
    for group in reward_groups:
        mean_r = sum(group) / len(group)
        var = sum((r - mean_r) ** 2 for r in group) / len(group)
        std_r = math.sqrt(var) + eps
        advantages.append([(r - mean_r) / std_r for r in group])
    return advantages


def grpo_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    queries: list[torch.Tensor],
    response_groups: list[list[torch.Tensor]],
    advantage_groups: list[list[float]],
    cfg: TrainConfig,
) -> dict[str, float]:
    """执行一步 GRPO 更新。

    Loss = pg_loss + kl_coef * kl（无 vf_loss，因为不需要 Critic）
      - pg_loss: PPO clipped policy gradient，advantage 来自组内 reward 归一化
      - kl: 当前策略与 reference 策略的 KL 惩罚

    与 PPO 的主要区别：
      1. 每个 query 对应 G 条 response，advantage 是组内相对的
      2. 无 Value Head，总损失不含 vf_coef * vf_loss
    """
    device = next(model.parameters()).device
    total_loss = torch.tensor(0.0, device=device)
    total_pg = 0.0
    total_kl = 0.0
    num_updates = 0

    for query, responses, advantages in zip(queries, response_groups, advantage_groups):
        old_logprobs: list[torch.Tensor] = []
        ref_logprobs: list[torch.Tensor] = []
        # 阶段 1：无梯度收集 rollout 时的 old log prob 和 ref log prob
        for response in responses:
            response = ensure_response(response, model.config.eos_token_id)
            with torch.no_grad():
                old_logprobs.append(forward_logprobs(model, query, response, use_ref=False))
                ref_logprobs.append(forward_logprobs(model, query, response, use_ref=True))

        # 阶段 2：对组内每条 response 做 grpo_epochs 轮有梯度优化
        for response, advantage, old_lp, ref_lp in zip(responses, advantages, old_logprobs, ref_logprobs):
            # 组内 reward 完全相同（如全 0）时 advantage ≈ 0，跳过无学习信号的样本
            if abs(advantage) < 1e-8:
                continue
            response = ensure_response(response, model.config.eos_token_id)
            # 标量 advantage 广播到 response 的每个 token
            adv = torch.full_like(old_lp, advantage, dtype=torch.float32, device=device)

            for _ in range(cfg.grpo_epochs):
                new_lp = forward_logprobs(model, query, response, use_ref=False)
                # 策略比率 r(θ) = π_new / π_old = exp(new_lp - old_lp)
                ratio = torch.exp(new_lp - old_lp.to(device))
                # PPO clip: max(-A*r, -A*clip(r))
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(ratio, 1.0 - cfg.cliprange, 1.0 + cfg.cliprange)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                kl = (ref_lp.to(device) - new_lp).mean()

                loss = pg_loss + cfg.kl_coef * kl
                total_loss = total_loss + loss
                total_pg += float(pg_loss.detach())
                total_kl += float(kl.detach())
                num_updates += 1

    if num_updates == 0:
        return {"loss": 0.0, "pg_loss": 0.0, "kl": 0.0}

    optimizer.zero_grad()
    (total_loss / num_updates).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        "loss": float(total_loss.detach() / num_updates),
        "pg_loss": total_pg / num_updates,
        "kl": total_kl / num_updates,
    }


def save_checkpoint(model: Any, tokenizer: Any, output_dir: Path, step: int, *, publish_latest: bool = False) -> None:
    """保存 LoRA checkpoint 到 checkpoint-{step} 目录。

    publish_latest=True 时，将最新 adapter 复制到 output_dir 根目录，供评估脚本直接使用。
    """
    ckpt = output_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)  # 仅保存 LoRA adapter，非全量权重
    tokenizer.save_pretrained(ckpt)
    print(f"Saved checkpoint to {ckpt}", flush=True)

    if publish_latest:
        for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src = ckpt / name
            if src.exists():
                shutil.copy2(src, output_dir / name)
        (output_dir / "latest_checkpoint.txt").write_text(f"checkpoint-{step}\n", encoding="utf-8")
        print(f"Published latest adapter to {output_dir}", flush=True)


def main() -> None:
    """GRPO 训练主循环：采样 → 每题生成 G 条 → 打分 → 组内 advantage → 更新。"""
    cfg = parse_args()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    # 保存训练配置快照
    (cfg.output_dir / "train_config.json").write_text(
        json.dumps(
            {
                "algorithm": "grpo",
                "model_path": str(cfg.model_path),
                "data_path": str(cfg.data_path),
                "max_steps": cfg.max_steps,
                "batch_size": cfg.batch_size,
                "num_generations": cfg.num_generations,
                "grpo_epochs": cfg.grpo_epochs,
                "learning_rate": cfg.learning_rate,
                "kl_coef": cfg.kl_coef,
                "num_prompts": len(load_prompts(cfg.data_path)),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    samples = load_training_samples(cfg.data_path)
    if not samples:
        raise SystemExit(f"No prompts found in {cfg.data_path}")

    model, tokenizer = build_model_and_tokenizer(cfg, device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate)

    history: list[dict[str, float]] = []
    log_path = cfg.output_dir / "train_log.jsonl"
    start = time.time()
    print(
        json.dumps(
            {
                "event": "train_start",
                "algorithm": "grpo",
                "max_steps": cfg.max_steps,
                "num_prompts": len(samples),
                "num_generations": cfg.num_generations,
                "output_dir": str(cfg.output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    for step in range(cfg.max_steps):
        # ① 随机采样 batch，应用 chat 模板并 tokenize 为 query
        batch_samples = random.sample(samples, k=min(cfg.batch_size, len(samples)))
        rendered = [apply_chat_template(tokenizer, sample.instruction) for sample in batch_samples]
        query_tensors = [
            tokenizer(text, return_tensors="pt", truncation=True, max_length=cfg.cutoff_len)["input_ids"].squeeze(0)
            for text in rendered
        ]

        # ② 将每个 query 复制 G 份，以便对同一题采样多条不同 completion
        expanded_queries: list[torch.Tensor] = []
        expanded_task_ids: list[str | None] = []
        for query, sample in zip(query_tensors, batch_samples):
            expanded_queries.extend([query] * cfg.num_generations)
            expanded_task_ids.extend([sample.task_id] * cfg.num_generations)

        # ③ Rollout：当前策略采样生成代码（共 batch_size × G 条）
        responses = generate_responses(model, tokenizer, expanded_queries, cfg)

        # ④ 构造 reward 请求：decode(prompt+response)，附上隐藏 task_id
        messages = [
            build_reward_message(
                tokenizer.decode(torch.cat([q, r]), skip_special_tokens=False),
                task_id,
            )
            for q, r, task_id in zip(expanded_queries, responses, expanded_task_ids)
        ]
        flat_rewards = fetch_rewards(cfg.reward_url, messages)

        # ⑤ 将 flat 的 reward/response 按 prompt 重新分组，每组 G 条
        reward_groups: list[list[float]] = []
        response_groups: list[list[torch.Tensor]] = []
        offset = 0
        for _ in query_tensors:
            reward_groups.append(flat_rewards[offset : offset + cfg.num_generations])
            response_groups.append(responses[offset : offset + cfg.num_generations])
            offset += cfg.num_generations

        # ⑥ 组内归一化 reward → advantage，再执行 GRPO 更新
        advantage_groups = compute_group_advantages(reward_groups, cfg.advantage_eps)
        stats = grpo_step(model, optimizer, query_tensors, response_groups, advantage_groups, cfg)
        stats["step"] = step + 1
        stats["reward"] = sum(flat_rewards) / len(flat_rewards)
        stats["reward_max"] = max(flat_rewards)
        stats["reward_min"] = min(flat_rewards)
        # group_reward_std 越大，说明组内 completion 差异越明显，GRPO 学习信号越强
        group_stds = [
            math.sqrt(sum((r - sum(g) / len(g)) ** 2 for r in g) / len(g)) for g in reward_groups
        ]
        stats["group_reward_std"] = sum(group_stds) / len(group_stds) if group_stds else 0.0
        history.append(stats)

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")

        elapsed = time.time() - start
        eta_sec = elapsed / stats["step"] * (cfg.max_steps - stats["step"]) if stats["step"] else 0
        print(
            f"[step {stats['step']}/{cfg.max_steps}] reward={stats['reward']:.3f} "
            f"loss={stats['loss']:.3f} group_std={stats['group_reward_std']:.3f} "
            f"elapsed={elapsed/60:.1f}m eta={eta_sec/3600:.1f}h",
            flush=True,
        )

        if (step + 1) % cfg.logging_steps == 0:
            print(json.dumps(stats, ensure_ascii=False), flush=True)

        if (step + 1) % cfg.save_steps == 0:
            save_checkpoint(model, tokenizer, cfg.output_dir, step + 1)

    # 训练结束：保存最终 checkpoint 并发布到 output_dir 根目录
    save_checkpoint(model, tokenizer, cfg.output_dir, cfg.max_steps, publish_latest=True)
    summary = {
        "algorithm": "grpo",
        "steps": cfg.max_steps,
        "elapsed_sec": round(time.time() - start, 2),
        "avg_reward": round(sum(item["reward"] for item in history) / len(history), 4),
        "output_dir": str(cfg.output_dir),
    }
    (cfg.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
