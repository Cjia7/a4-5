# 全模型训练成本与 MBPP 效果对比

> Base / Full DPO / LoRA DPO / SimPO / ORPO / KTO / GRPO / PPO / PPOv2  
> 偏好方法：`save_steps=400` 重跑，主结果取最优 ckpt（均为 **step 400**）  
> 数据：`dpo/outputs/eval_*_full/` · 生成 2026-07-14

---

## 1. 设置与口径

| | |
|--|--|
| 上游 | SFT `qwen15_sft_with_signature`，MBPP **11.67%**（30/257） |
| Base | 原始 `Qwen1.5-0.5B-Chat`，**0.39%**（1/257） |
| 评测 | MBPP sanitized test，257 题，zero-shot，pass@1 |
| 计时 | **到达评测 ckpt 的墙钟时间**（偏好方法取 `trainer_log` @400） |
| 硬件 | H200 NVL，23,552 MiB |

偏好方法若不早停、直接取 final（~3348），会严重低估真实能力——SimPO 甚至崩到 0%。

---

## 2. 主结果（一张表）

| 模型 | ckpt | pass@1 | 题数 | 至 ckpt 时长 | s/step | 峰值显存 |
|------|------|--------|------|-------------|--------|---------|
| **ORPO** | 400 | **13.62%** | 35 | **0:20:04** | 3.01 | **8.8 GB** |
| PPOv2 | 489 | 13.23% | 34 | 0:52:06 | 6.39 | **7.9 GB** |
| SimPO | 400 | 12.84% | 33 | 0:29:20 | 4.40 | 11.2 GB |
| PPO | 1304 | 12.45% | 32 | 2:04:44 | 5.74 | 14.3 GB |
| LoRA DPO | 400 | 12.06% | 31 | 0:25:39 | 3.85 | ~15 GB† |
| GRPO | 163 | 12.06% | 31 | 0:27:12 | 10.01 | 11.5 GB |
| KTO | 400 | 11.28% | 29 | 0:28:14 | 4.24 | 10.8 GB |
| SFT（参考） | — | 11.67% | 30 | — | — | — |
| Full DPO | 400 | 3.50% | 9 | 0:22:19 | 3.35 | 17.5 GB |
| Base | — | 0.39% | 1 | — | — | — |

† LoRA DPO 稳态约 15 GB，采样尖峰 16.7 GB。

![总览](comparison_overview.png)

**性价比（pass@1 % / 小时）**：ORPO 40.7 ≫ LoRA DPO / GRPO / SimPO ≈ 26–28 ≫ PPOv2 15 ≫ PPO 6。

---

## 3. 偏好方法：必须 early stop

![pass@1 vs step](dpo_checkpoint_curves.png)

| | 400 | 800 | 1200 | ≥1600 |
|--|-----|-----|------|-------|
| ORPO | **13.62** | 12.45 | — | — |
| SimPO | **12.84** | 8.17 | 2.72 | **0** |
| LoRA DPO | **12.06** | 9.73 | 8.56 | 剪枝 |
| KTO | **11.28** | 11.28 | — | — |
| Full DPO | **3.50** | 1.56 | 1.95 | ≤2 |

初版用 final ckpt 得到的 LoRA DPO 6.61% / ORPO 3.11% / SimPO 0% 均为**过训假象**；早停后三者均 ≥ SFT。

---

## 4. 方法要点（各写一次）

| 方法 | 要点 |
|------|------|
| **ORPO** | 无 ref · 最高分 · 最短高分耗时（20 min） |
| **SimPO** | 无 ref · 400 步可用；再训必崩，严禁用 final |
| **LoRA DPO** | 早停后略超 SFT；syntax 最高（87.9%） |
| **Full DPO** | 对齐最猛、下游最差；默认不推荐 |
| **KTO** | 接近 SFT，400→800 无增益 |
| **PPOv2** | RL 中最高分 + 最低显存 |
| **GRPO** | 163 步早停即 12.06%，单步贵但总时长短 |
| **PPO** | 稳定但至最优点需 ~2h |

Full vs LoRA、SimPO/ORPO 的资源细节见对应子报告，此处不重复。

---

## 5. 选型

| 目标 | 选 |
|------|----|
| 最高 pass@1 | **ORPO @400** |
| 最低显存且高分 | PPOv2 |
| 无 ref + 高分 | ORPO（或 SimPO，务必停在 ~400） |
| 避免 | Full DPO；任意偏好方法的 final ckpt |

---

## 产出

`analyze_all_models.py` · `comparison_data.json` · `comparison_overview.png` · `dpo_checkpoint_curves.png`

```bash
python comp/all/all/analyze_all_models.py
```
