# SimPO / ORPO vs 标准 DPO

> 本报告只回答两件事：**(1) 是否去掉 reference model？(2) 是否省显存/更快？**  
> MBPP 全场对比见 [全模型对比](../all/all/MODEL_COMPARISON_ANALYSIS.md)（主结果均取 **ckpt-400**）。

---

## 1. Reference model

| | DPO (sigmoid) | ORPO | SimPO |
|--|---------------|------|-------|
| 配置 / 日志加载 ref | **是**（policy+ref 各一份） | 否 | 否 |
| 权重加载次数 | 2 | 1 | 1 |

ORPO = SFT + odds-ratio；SimPO = length-normalized margin（`γ=0.5`）。二者目标函数本身不需要 ref。

```mermaid
flowchart LR
  subgraph DPO["DPO"]
    P1[Policy] --> L1[Loss]
    R1[Ref 冻结] --> L1
  end
  subgraph ORPO["ORPO"]
    P2[Policy] --> L2[SFT + Odds Ratio]
  end
  subgraph SimPO["SimPO"]
    P3[Policy] --> L3[Margin Loss]
  end
```

---

## 2. 显存与速度（资源侧，初版稳态采样）

| | DPO | ORPO | SimPO |
|--|-----|------|-------|
| 稳态峰值显存 | 11.3 GB | **8.8 GB** | **8.8 GB** |
| 相对 DPO | — | **−22%** | **−22%** |
| 完整训练时长 | 3:36 | 2:56（**+23%**） | 2:49（**+27%**） |

（ORPO 采样中写入 ckpt 的短暂尖峰已剔除，显存曲线与统计均按稳态训练口径。）

![显存](gpu_memory.png)

![Loss](loss_curve.png)

去掉 ref → 每步少一次完整前向，显存与速度收益同源。

---

## 3. 下游一句话（细节见总报告）

ckpt-400：**ORPO 13.62% > SimPO 12.84% > DPO 12.06% ≥ SFT 11.67%**。  
训满后三者全面下滑，SimPO ≥1600 崩到 0%。**无 ref 与高 MBPP 可兼得，前提是 early stop。**

---

## 结论

| 问题 | 答 |
|------|----|
| 减少 ref 依赖？ | **是**（ORPO / SimPO） |
| 降低显存？ | **是**（稳态约 −22%） |
| 附带 | 速度约 +20–27%；务必 400-step 级早停 |

```bash
python comp/simpo_orpo_vs_dpo/analyze_simpo_orpo_vs_dpo.py
```
