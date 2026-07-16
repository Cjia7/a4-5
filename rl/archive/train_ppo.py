#!/usr/bin/env python3
"""独立 PPO 训练脚本：基于 HTTP reward server 的代码 RL 对齐。

技术栈：
  - TRL AutoModelForCausalLMWithValueHead（策略 + Critic）
  - PEFT LoRA 微调（仅训练 q_proj / v_proj）
  - 手写 PPO 更新逻辑

每个训练 step：采样 prompt → 生成代码 → HTTP 打分 → PPO 更新 LoRA + Value Head。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from trl import AutoModelForCausalLMWithValueHead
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
DEFAULT_OUTPUT = ASSIGNMENT_ROOT / "rl" / "outputs" / "train_lora_ppo"
DEFAULT_REWARD_URL = "http://127.0.0.1:8765/v1/reward"


@dataclass
class TrainConfig:
    """PPO 训练超参数配置。"""

    model_path: Path  # SFT 基座模型路径
    data_path: Path  # 训练 prompt 文件（code_rl_train.json）
    output_dir: Path  # checkpoint 与日志输出目录
    reward_url: str  # HTTP reward server 地址
    lora_rank: int = 8  # LoRA 秩
    lora_alpha: int = 16  # LoRA 缩放系数
    lora_dropout: float = 0.05
    learning_rate: float = 3e-6  # 较小学习率，保护 SFT 能力
    batch_size: int = 1  # 每步采样题目数
    mini_batch_size: int = 1  # 预留字段，当前未拆分 mini-batch
    ppo_epochs: int = 2  # 同一批 rollout 重复优化的轮数
    max_steps: int = 100  # 总训练步数
    max_new_tokens: int = 512  # 生成代码的最大 token 数
    cutoff_len: int = 1024  # prompt 截断长度
    cliprange: float = 0.2  # PPO clip 范围 [1-ε, 1+ε]
    vf_coef: float = 0.1  # Value function loss 权重
    kl_coef: float = 0.10  # KL 惩罚系数，约束不偏离 SFT base
    gamma: float = 1.0  # 折扣因子（当前实现未使用 GAE，仅保留配置）
    lam: float = 0.95  # GAE lambda（当前实现未使用）
    seed: int = 42
    save_steps: int = 50  # 每隔多少步保存 checkpoint
    logging_steps: int = 5  # 每隔多少步打印详细 stats
    temperature: float = 0.2  # 生成温度（较低，输出更稳定）
    top_p: float = 0.95  # nucleus sampling
    start_step: int = 0  # 断点续训起始步（不含）
    resume_from_checkpoint: Path | None = None  # LoRA checkpoint 路径


def parse_args() -> TrainConfig:
    """解析命令行 / YAML 配置并构造 TrainConfig。

    优先读取 `--config`；命令行参数覆盖 YAML 中的同名字段。
    """
    parser = argparse.ArgumentParser(description="PPO training with code reward API")
    parser.add_argument("--config", type=Path, default=None, help="YAML config under rl/configs/")
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--data_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--reward_url", default=None)
    parser.add_argument("--max_steps", type=int, default=None, help="0 表示由 num_epochs 推算")
    parser.add_argument("--num_epochs", type=float, default=None, help="max_steps=0 时，steps = epochs * ceil(n/batch)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=None)
    parser.add_argument("--ppo_epochs", type=int, default=None)
    parser.add_argument("--kl_coef", type=float, default=None)
    parser.add_argument("--cliprange", type=float, default=None)
    parser.add_argument("--vf_coef", type=float, default=None)
    parser.add_argument("--cutoff_len", type=int, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--start_step", type=int, default=None, help="断点续训时的全局步偏移")
    parser.add_argument("--resume_from_checkpoint", type=Path, default=None)
    args = parser.parse_args()

    yaml_cfg: dict[str, Any] = {}
    if args.config is not None:
        yaml_cfg = load_train_yaml(args.config)
        stage = str(yaml_cfg.get("stage", "ppo")).lower()
        if stage != "ppo":
            raise SystemExit(f"Config stage={stage!r} is not ppo: {args.config}")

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
        learning_rate=float(pick(args.learning_rate, "learning_rate", default=3e-6)),
        save_steps=int(pick(args.save_steps, "save_steps", default=50)),
        logging_steps=int(pick(args.logging_steps, "logging_steps", default=5)),
        ppo_epochs=int(pick(args.ppo_epochs, "ppo_epochs", default=2)),
        kl_coef=float(pick(args.kl_coef, "kl_coef", default=0.10)),
        cliprange=float(pick(args.cliprange, "cliprange", default=0.2)),
        vf_coef=float(pick(args.vf_coef, "vf_coef", default=0.1)),
        cutoff_len=int(pick(args.cutoff_len, "cutoff_len", default=1024)),
        lora_rank=int(pick(args.lora_rank, "lora_rank", default=8)),
        lora_alpha=int(pick(args.lora_alpha, "lora_alpha", default=16)),
        lora_dropout=float(pick(args.lora_dropout, "lora_dropout", default=0.05)),
        max_new_tokens=int(pick(args.max_new_tokens, "max_new_tokens", default=512)),
        temperature=float(pick(args.temperature, "temperature", default=0.2)),
        top_p=float(pick(args.top_p, "top_p", default=0.95)),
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
    cfg.start_step = int(pick(args.start_step, "start_step", default=0))
    # 从 checkpoint 路径自动推断 start_step，如 checkpoint-489 → start_step=489
    if cfg.start_step <= 0 and cfg.resume_from_checkpoint:
        match = re.search(r"checkpoint-(\d+)$", str(cfg.resume_from_checkpoint))
        if match:
            cfg.start_step = int(match.group(1))
    if cfg.resume_from_checkpoint and cfg.max_steps <= cfg.start_step:
        raise SystemExit(
            f"max_steps ({cfg.max_steps}) must be greater than start_step ({cfg.start_step}). "
            "Pass a larger --max_steps or set --num_epochs for additional training beyond the resume point."
        )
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
    """构建 PPO 模型：SFT base + LoRA + Value Head。

    - 新训练：从 model_path 加载 base，挂 LoRA
    - 续训：从 resume_from_checkpoint 直接加载已有 LoRA adapter
    """
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_path), trust_remote_code=True)
    tokenizer.padding_side = "left"  # 左 padding，生成时更自然
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if cfg.resume_from_checkpoint and cfg.resume_from_checkpoint.exists():
        # 续训：checkpoint 目录已含 LoRA 权重
        base = AutoModelForCausalLM.from_pretrained(
            str(cfg.resume_from_checkpoint),
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        print(f"Resumed LoRA weights from {cfg.resume_from_checkpoint}", flush=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(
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
        base = get_peft_model(base, lora_cfg)
    # 在 LM 顶部加 Value Head，供 PPO Critic 使用
    model = AutoModelForCausalLMWithValueHead.from_pretrained(base)
    model.to(device)
    model.train()
    return model, tokenizer


def generate_responses(
    model: Any,
    tokenizer: Any,
    query_tensors: list[torch.Tensor],
    cfg: TrainConfig,
) -> list[torch.Tensor]:
    """Rollout 阶段：用当前策略采样生成 response（代码）token 序列。"""
    device = model.pretrained_model.device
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
        output = model.pretrained_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )
    responses: list[torch.Tensor] = []
    for i, query in enumerate(query_tensors):
        # 只保留 query 之后的 token，即模型新生成的部分
        responses.append(output[i, query.size(0) :].detach().cpu())
    return responses


def forward_pass(
    model: Any,
    query: torch.Tensor,
    response: torch.Tensor,
    tokenizer: Any,
    *,
    use_ref: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """前向传播：计算 response 部分每个 token 的 log prob 和 value。

    Args:
        use_ref: True 时关闭 LoRA（disable_adapter），得到 reference 策略的 log prob；
                 False 时使用当前策略（LoRA 开启）。

    Returns:
        response_logprobs: 每个 response token 的 log 概率，shape [response_len]
        response_values: 每个 response token 的 value 估计，shape [response_len]
    """
    device = model.pretrained_model.device
    response = response.to(device)
    input_ids = torch.cat([query.to(device), response], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)

    pretrained = model.pretrained_model
    if use_ref and hasattr(pretrained, "disable_adapter"):
        # 关闭 LoRA → 等价于 reference model（SFT base 权重）
        ctx = pretrained.disable_adapter()
    else:
        ctx = nullcontext()
    with ctx:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits, _, values = outputs
    context_length = query.size(0)
    # logits[t] 预测 token[t+1]；取 response 对应的 logits 段
    response_logits = logits[:, context_length - 1 : -1, :]
    # 取出实际生成 token 的 log 概率
    response_logprobs = selective_log_softmax(response_logits, response.unsqueeze(0)).squeeze(0)
    response_values = values[0, context_length - 1 : context_length - 1 + response.size(0)]
    return response_logprobs, response_values


class nullcontext:
    """空上下文管理器，用于 use_ref=False 时替代 disable_adapter()。"""

    def __enter__(self):
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def ppo_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    queries: list[torch.Tensor], #prompt
    responses: list[torch.Tensor], #response
    rewards: list[float], #reward
    cfg: TrainConfig,
) -> dict[str, float]:#输出loss，pg_loss，vf_loss，kl，reward
    """执行一步 PPO 更新。

    Loss = pg_loss + vf_coef * vf_loss + kl_coef * kl
      - pg_loss: PPO clipped policy gradient
      - vf_loss: Critic 的 MSE(value, return)
      - kl: 当前策略与 reference 策略的 KL 惩罚

    """
    device = model.pretrained_model.device
    old_logprobs_list = []
    ref_logprobs_list = []
    values_list = []
    masks_list = []

    # 阶段 1：无梯度收集 rollout 时的 old log prob、ref log prob、value
    for query, response in zip(queries, responses):
        if response.numel() == 0:
            response = torch.tensor([model.pretrained_model.config.eos_token_id], dtype=torch.long)
        with torch.no_grad():
            old_lp, values = forward_pass(model, query, response, None, use_ref=False)
            ref_lp, _ = forward_pass(model, query, response, None, use_ref=True)
        old_logprobs_list.append(old_lp)
        ref_logprobs_list.append(ref_lp)
        values_list.append(values)
        masks_list.append(torch.ones_like(old_lp, dtype=torch.bool))

    total_loss = torch.tensor(0.0, device=device)
    total_pg = 0.0
    total_vf = 0.0
    total_kl = 0.0

    # 阶段 2：有梯度优化，对同一批数据重复 ppo_epochs 轮
    for idx, (query, response, reward, old_lp, ref_lp, values, mask) in enumerate(
        zip(queries, responses, rewards, old_logprobs_list, ref_logprobs_list, values_list, masks_list)
    ):
        # 简化版 advantage：整条 response 共享同一个标量 reward
        advantages = torch.full_like(old_lp, reward, dtype=torch.float32, device=device)
        returns = advantages

        for _ in range(cfg.ppo_epochs):
            new_lp, new_values = forward_pass(model, query, response, None, use_ref=False)
            # 策略比率 r(θ) = π_new / π_old = exp(new_lp - old_lp)
            ratio = torch.exp(new_lp - old_lp.to(device))
            # PPO clip: max(-A*r, -A*clip(r))
            pg_loss1 = -advantages * ratio
            pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - cfg.cliprange, 1.0 + cfg.cliprange)
            pg_loss = torch.max(pg_loss1, pg_loss2)[mask.to(device)].mean()

            vf_loss = F.mse_loss(new_values[mask.to(device)], returns[mask.to(device)])
            kl = (ref_lp.to(device) - new_lp)[mask.to(device)].mean()

            loss = pg_loss + cfg.vf_coef * vf_loss + cfg.kl_coef * kl
            total_loss = total_loss + loss
            total_pg += float(pg_loss.detach())
            total_vf += float(vf_loss.detach())
            total_kl += float(kl.detach())

    optimizer.zero_grad()
    (total_loss / len(queries)).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        "loss": float(total_loss.detach() / len(queries)),
        "pg_loss": total_pg / max(len(queries) * cfg.ppo_epochs, 1),
        "vf_loss": total_vf / max(len(queries) * cfg.ppo_epochs, 1),
        "kl": total_kl / max(len(queries) * cfg.ppo_epochs, 1),
        "reward": sum(rewards) / len(rewards),
    }


def save_checkpoint(model: Any, tokenizer: Any, output_dir: Path, step: int, *, publish_latest: bool = False) -> None:
    """保存 LoRA checkpoint 到 checkpoint-{step} 目录。

    publish_latest=True 时，将最新 adapter 复制到 output_dir 根目录，供评估脚本直接使用。
    """
    ckpt = output_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.pretrained_model.save_pretrained(ckpt)  # 仅保存 LoRA adapter，非全量权重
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
    """PPO 训练主循环：采样 → 生成 → 打分 → 更新。"""
    cfg = parse_args()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    # 保存训练配置快照
    (cfg.output_dir / "train_config.json").write_text(
        json.dumps(
            {
                "model_path": str(cfg.model_path),
                "data_path": str(cfg.data_path),
                "start_step": cfg.start_step,
                "max_steps": cfg.max_steps,
                "additional_steps": cfg.max_steps - cfg.start_step,
                "resume_from_checkpoint": str(cfg.resume_from_checkpoint) if cfg.resume_from_checkpoint else None,
                "batch_size": cfg.batch_size,
                "learning_rate": cfg.learning_rate,
                "ppo_epochs": cfg.ppo_epochs,
                "kl_coef": cfg.kl_coef,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "num_prompts": len(load_training_samples(cfg.data_path)),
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
                "start_step": cfg.start_step,
                "max_steps": cfg.max_steps,
                "num_prompts": len(samples),
                "temperature": cfg.temperature,
                "kl_coef": cfg.kl_coef,
                "resume_from_checkpoint": str(cfg.resume_from_checkpoint) if cfg.resume_from_checkpoint else None,
                "output_dir": str(cfg.output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    for step in range(cfg.start_step, cfg.max_steps):
        # ① 随机采样 batch，应用 chat 模板并 tokenize 为 query
        batch_samples = random.sample(samples, k=min(cfg.batch_size, len(samples)))
        rendered = [apply_chat_template(tokenizer, sample.instruction) for sample in batch_samples]
        query_tensors = [
            tokenizer(text, return_tensors="pt", truncation=True, max_length=cfg.cutoff_len)["input_ids"].squeeze(0)
            for text in rendered
        ]

        # ② Rollout：当前策略采样生成代码
        responses = generate_responses(model, tokenizer, query_tensors, cfg)

        # ③ 构造 reward 请求：decode(prompt+response)，附上隐藏 task_id
        messages = [
            build_reward_message(
                tokenizer.decode(torch.cat([q, r]), skip_special_tokens=False),
                sample.task_id,
            )
            for q, r, sample in zip(query_tensors, responses, batch_samples)
        ]
        rewards = fetch_rewards(cfg.reward_url, messages)

        # ④ PPO 更新
        stats = ppo_step(model, optimizer, query_tensors, responses, rewards, cfg)
        stats["step"] = step + 1
        history.append(stats)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")

        elapsed = time.time() - start
        steps_done = step + 1 - cfg.start_step
        steps_left = cfg.max_steps - step - 1
        eta_sec = (elapsed / steps_done * steps_left) if steps_done > 0 else 0
        print(
            f"[step {stats['step']}/{cfg.max_steps}] reward={stats['reward']:.3f} loss={stats['loss']:.3f} "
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
        "start_step": cfg.start_step,
        "steps": cfg.max_steps,
        "additional_steps": cfg.max_steps - cfg.start_step,
        "elapsed_sec": round(time.time() - start, 2),
        "avg_reward": round(sum(item["reward"] for item in history) / len(history), 4) if history else 0.0,
        "resume_from_checkpoint": str(cfg.resume_from_checkpoint) if cfg.resume_from_checkpoint else None,
        "output_dir": str(cfg.output_dir),
    }
    (cfg.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
