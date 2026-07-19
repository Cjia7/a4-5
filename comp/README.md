# comp/ — 实验对比 Dashboard

汇总 DPO / RL / TTS 的 pass@1、训练时长、显存等对比。**本目录仅保留前端与分析脚本**，JSON / CSV / 图表需本地生成。

## 启动 Dashboard

```bash
cd CJQ/comp
python -m http.server 8082
# 浏览器打开 http://localhost:8082/
```

## 生成对比数据

完成训练与 MBPP 评测后（产物在 `dpo/outputs/`、`rl/outputs/`、`a5/outputs/`，不入库），运行：

```bash
# 全模型对比 → comp/all/all/comparison_data.json
python comp/all/all/analyze_all_models.py

# Full vs LoRA
python comp/full_vs_lora/analyze.py

# SimPO / ORPO vs DPO
python comp/simpo_orpo_vs_dpo/analyze_simpo_orpo_vs_dpo.py
```

生成 JSON / Markdown / PNG 后刷新 Dashboard 即可查看。

## 目录说明

| 路径 | 内容 |
|------|------|
| `index.html`, `app.js`, `styles.css` | 对比页前端 |
| `all/all/analyze_all_models.py` | 汇总 Base / DPO / RL |
| `full_vs_lora/analyze.py` | Full vs LoRA 分析 |
| `simpo_orpo_vs_dpo/analyze_simpo_orpo_vs_dpo.py` | SimPO / ORPO 分析 |

实验报告用静态图可放在 `docs/figures/`（同样不入库，见根 README）。
