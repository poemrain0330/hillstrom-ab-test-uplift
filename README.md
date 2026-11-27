# 电商精准营销触达 A/B/n 实验评估与 Uplift 增量建模（Hillstrom 数据集）

本项目基于 Kevin Hillstrom（MineThatData）公开发布的 **64,000 条真实电商多组随机对照实验（RCT）数据**，严格按照互联网大厂线上实验 SOP，完整复现了从 **SQL 漏斗拆解 → 实验可信度检验（SRM & 协变量平衡性）→ 多重校正与 Bootstrap 检验 → CUPED/CUPAC 方差缩减 → 异质性交互回归（HTE）→ 5 折交叉验证 Uplift 增量建模与 IPW 无偏策略回测** 的全链路分析流程。

## 项目结构

```text
hillstrom-ab-test/
├── data/
│   └── hillstrom_email_abtest.csv      # 原始真实数据集（N = 64,000，12列）
├── sql/
│   └── hillstrom_ab_analysis.sql       # SQLite / ANSI SQL 核心指标与分群查询脚本
├── src/
│   ├── run_ab_analysis.py              # 统计检验、CUPED/CUPAC、HTE回归与Uplift建模主程序
│   └── generate_charts.py              # 4张300 DPI汇报级中文可视化图表生成脚本
└── outputs/
    ├── hillstrom.db                    # 自动生成的 SQLite 分析数据库
    ├── analysis_results.json           # 全量结构化统计检验与模拟结果
    ├── uplift_eval_oof.csv             # 5折样本外 Uplift 预测明细
    └── figures/                        # 4张高清分析图表
```

## 快速复现

环境依赖仅需基础数据科学栈（`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`）：

```bash
python src/run_ab_analysis.py
python src/generate_charts.py
```

## 核心发现摘要

1. **实验可信度**：SRM 卡方检验 `p = 0.9037`，11 项实验前协变量最大 `|SMD| = 0.0137`（远低于 0.10 阈值），随机分流高质量无偏。
2. **全链路转化显著提升**：男装邮件在进店率（`18.28% vs 10.62%`, `+72.1%`）、下单率（`1.253% vs 0.573%`, `+118.8%`）与人均消费 ARPU（`$1.42 vs $0.65`, `+117.9%`）均显著优于对照组和女装邮件（全部通过 Holm-Bonferroni 校正与 10,000 次 Bootstrap 校验）；AOV 客单价三组无显著差异（`$113.5~$121.9`, `p > 0.4`），证明增长核心驱动力在于**拉高进店流量**。
3. **方差缩减（CUPED vs CUPAC）**：单协变量 `history` 的 CUPED 对访问率方差仅缩减 `0.42%`，升级为全量实验前特征的 5 折交叉拟合 CUPAC 后方差缩减跃升至 `2.68%`（提升 6 倍+），并从 $\rho^2$ 原理揭示了短期稀疏转化指标（99.1% 为 0）下 CUPED 的理论边界。
4. **不对称品类错配洞察（HTE）**：计量交互项回归揭示显著异质性——给“仅买过男装”的用户错发女装邮件几乎完全失效（访问增量仅 `+1.11pp`，交互项 `p < 0.001`），而给“双品类老客”发男装邮件访问增量高达 `+13.44pp`（ARPU 净增 `+$1.83`）。
5. **Uplift 精准触达与 IPW 策略优化**：
   - **追求总 GMV 最大化（低触达成本）**：采用“纯女装客发女装、其余发男装”的品类规则分流，IPW 无偏回测 ARPU 达 `$1.4291`（总增量 GMV `+$49,687`），超过单一全量群发；
   - **追求防打扰与高 ROI（有触达/券成本）**：5 折样本外 T-Learner Uplift 模型排序在仅触达 **Top 50%** 高敏感人群时即可撬动 **63.7%** 的总增量访问；精准圈选 **Top 40%** 人群可在减少 **60%** 触达打扰的同时，将单封邮件增量 GMV 提升至 **`$1.0288`**（较全量男装 `+33.6%`，较全量女装 `+142.4%`）。
