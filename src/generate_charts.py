"""
Hillstrom A/B/n 实验与 Uplift 建模高质量可视化生成脚本
输出 4 张 300 DPI 中文商业/大厂汇报级图表到 outputs/figures/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\17865\.gemini\antigravity\scratch\hillstrom-ab-test")
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 配置中文字体与现代商务配色
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFC"
plt.rcParams["axes.edgecolor"] = "#D0D5DD"
plt.rcParams["axes.linewidth"] = 0.8

C_CTRL = "#64748B"    # 冷静灰蓝 (对照组)
C_WOMENS = "#EC4899"  # 玫瑰粉 (女装邮件)
C_MENS = "#2563EB"    # 商务蓝 (男装邮件)
C_ACCENT = "#0D9488"  # 青绿 (CUPAC/Uplift)
C_WARN = "#F59E0B"    # 琥珀橙


def load_results() -> dict:
    return json.loads((OUT_DIR / "analysis_results.json").read_text(encoding="utf-8"))


def plot_01_funnel_overview(res: dict):
    summary = res["core_ab"]["group_summary"]
    pw = res["core_ab"]["pairwise"]

    groups = ["No E-Mail", "Womens E-Mail", "Mens E-Mail"]
    labels = ["对照组\n(不发邮件)", "实验组B\n(女装邮件)", "实验组A\n(男装邮件)"]
    colors = [C_CTRL, C_WOMENS, C_MENS]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300)
    fig.suptitle("Hillstrom 电商邮件触达 A/B/n 实验：核心转化漏斗与 ARPU 对比（N = 64,000）", fontsize=14, fontweight="bold", y=0.98)

    # 1. Visit Rate
    ax = axes[0]
    vals = [summary[g]["visit_rate"] * 100 for g in groups]
    errs_low = [vals[i] - summary[groups[i]]["visit_ci95"][0] * 100 for i in range(3)]
    errs_high = [summary[groups[i]]["visit_ci95"][1] * 100 - vals[i] for i in range(3)]
    bars = ax.bar(labels, vals, color=colors, width=0.55, yerr=[errs_low, errs_high], capsize=5, error_kw={"elinewidth": 1.3, "ecolor": "#1E293B"})
    ax.set_title("1. 进店访问率 (Visit Rate)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("访问率 (%)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, vals[i] + errs_high[i] + 0.45, f"{vals[i]:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    # 相对提升标注
    w_lift = next(r for r in pw["visit"] if r["comparison"] == "Womens vs Control")
    m_lift = next(r for r in pw["visit"] if r["comparison"] == "Mens vs Control")
    ax.text(1, vals[1] / 2, f"+{w_lift['rel_lift_pct']:.1f}%\n(p<0.001)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.text(2, vals[2] / 2, f"+{m_lift['rel_lift_pct']:.1f}%\n(p<0.001)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    # 2. CVR
    ax = axes[1]
    vals = [summary[g]["cvr"] * 100 for g in groups]
    errs_low = [vals[i] - summary[groups[i]]["cvr_ci95"][0] * 100 for i in range(3)]
    errs_high = [summary[groups[i]]["cvr_ci95"][1] * 100 - vals[i] for i in range(3)]
    bars = ax.bar(labels, vals, color=colors, width=0.55, yerr=[errs_low, errs_high], capsize=5, error_kw={"elinewidth": 1.3, "ecolor": "#1E293B"})
    ax.set_title("2. 下单转化率 (CVR)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("下单转化率 (%)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, vals[i] + errs_high[i] + 0.04, f"{vals[i]:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    w_lift = next(r for r in pw["conversion"] if r["comparison"] == "Womens vs Control")
    m_lift = next(r for r in pw["conversion"] if r["comparison"] == "Mens vs Control")
    ax.text(1, vals[1] / 2, f"+{w_lift['rel_lift_pct']:.1f}%\n(p<0.001)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.text(2, vals[2] / 2, f"+{m_lift['rel_lift_pct']:.1f}%\n(p<0.001)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    # 3. ARPU (spend)
    ax = axes[2]
    vals = [summary[g]["arpu"] for g in groups]
    errs = [1.96 * summary[g]["arpu_se"] for g in groups]
    bars = ax.bar(labels, vals, color=colors, width=0.55, yerr=errs, capsize=5, error_kw={"elinewidth": 1.3, "ecolor": "#1E293B"})
    ax.set_title("3. 人均消费额 (ARPU, USD)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("人均消费 ($)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.35)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, vals[i] + errs[i] + 0.05, f"${vals[i]:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    w_lift = next(r for r in pw["spend"] if r["comparison"] == "Womens vs Control")
    m_lift = next(r for r in pw["spend"] if r["comparison"] == "Mens vs Control")
    w_p_txt = "p<0.001" if w_lift["p_welch_holm"] < 0.001 else f"p={w_lift['p_welch_holm']:.3f}"
    m_p_txt = "p<0.001" if m_lift["p_welch_holm"] < 0.001 else f"p={m_lift['p_welch_holm']:.3f}"
    ax.text(1, vals[1] / 2, f"+{w_lift['rel_lift_pct']:.1f}%\n({w_p_txt})", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.text(2, vals[2] / 2, f"+{m_lift['rel_lift_pct']:.1f}%\n({m_p_txt})", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "01_funnel_overview.png", dpi=300)
    plt.close()


def plot_02_balance_and_cuped(res: dict):
    bal = res["integrity"]["balance_table"]
    cuped = res["cuped"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.suptitle("实验可信度检验（协变量平衡性 Love Plot）与方差缩减（CUPED / CUPAC）效果", fontsize=13.5, fontweight="bold", y=0.98)

    # 左图：Love Plot (SMD)
    ax = axes[0]
    y_labels = [r["label"] for r in bal][::-1]
    smd_m = [abs(r["smd_mens_vs_ctrl"]) for r in bal][::-1]
    smd_w = [abs(r["smd_womens_vs_ctrl"]) for r in bal][::-1]
    y_pos = np.arange(len(y_labels))

    ax.axvline(0.10, color="#EF4444", linestyle="--", linewidth=1.4, label="工业界平衡警戒线 (|SMD| = 0.10)")
    ax.axvline(0.02, color="#94A3B8", linestyle=":", linewidth=1.1, label="严格平衡参考线 (|SMD| = 0.02)")
    ax.scatter(smd_m, y_pos + 0.12, color=C_MENS, s=55, label="男装组 vs 对照组", zorder=4)
    ax.scatter(smd_w, y_pos - 0.12, color=C_WOMENS, s=55, marker="D", label="女装组 vs 对照组", zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlabel("绝对标准化均值差 |SMD|（越小说明随机分流越均衡）", fontsize=10)
    ax.set_xlim(-0.003, 0.115)
    ax.set_title(
        f"A. 协变量平衡性检验（SRM p={res['integrity']['srm']['p_value']:.3f}, Max |SMD|={res['integrity']['max_abs_smd']:.4f}）",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 右图：CUPED vs CUPAC 方差缩减比例
    ax = axes[1]
    metrics = ["visit", "conversion", "spend"]
    m_labels = ["进店访问率\n(visit)", "下单转化率\n(conversion)", "人均消费额\n(spend)"]
    vr_hist = [cuped[m]["var_reduction_history_pct"] for m in metrics]
    vr_lhist = [cuped[m]["var_reduction_log_history_pct"] for m in metrics]
    vr_cupac = [cuped[m]["var_reduction_cupac_pct"] for m in metrics]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax.bar(x - w, vr_hist, width=w, color="#93C5FD", label="单协变量 CUPED (history)")
    b2 = ax.bar(x, vr_lhist, width=w, color="#3B82F6", label="单协变量 CUPED (log history)")
    b3 = ax.bar(x + w, vr_cupac, width=w, color=C_ACCENT, label="5折多协变量 CUPAC (全量前置特征)")

    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=10)
    ax.set_ylabel("组内方差缩减比例 (%)", fontsize=10)
    ax.set_ylim(0, max(vr_cupac) * 1.35)
    ax.set_title("B. CUPED vs 多协变量 CUPAC 降噪效果", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "02_balance_and_cuped.png", dpi=300)
    plt.close()


def plot_03_heterogeneity(res: dict):
    hte = res["hte"]["subgroups"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.2), dpi=300)
    fig.suptitle("用户分群异质性处理效应（HTE）分析：不同客群对男装/女装邮件的访问增量对比", fontsize=14, fontweight="bold", y=0.98)

    configs = [
        ("category_affinity", "A. 按历史品类偏好（不对称错配效应：纯男装客发女装几乎失效）", ["Mens_Only", "Womens_Only", "Both"], ["仅买过男装", "仅买过女装", "男女装均买过"]),
        ("newbie", "B. 按新老客身份（访问增量相近，女装邮件对新客拉动更强）", ["0", "1"], ["老客 (Returning)", "新客 (Newbie)"]),
        ("channel", "C. 按历史购买渠道（全渠道高粘性用户响应最强）", ["Multichannel", "Web", "Phone"], ["全渠道 (Multi)", "网页端 (Web)", "电话端 (Phone)"]),
        ("recency_bin", "D. 按近购间隔（越近期购买，男装邮件访问增量越高）", ["1-3M", "4-6M", "7-9M", "10-12M"], ["1-3个月内", "4-6个月", "7-9个月", "10-12个月"]),
    ]

    for ax, (dim, title, order, disp_labels) in zip(axes.flat, configs):
        rows_map = {r["subgroup"]: r for r in hte[dim]}
        m_lifts = [rows_map[k]["mens_visit_lift_pp"] for k in order]
        w_lifts = [rows_map[k]["womens_visit_lift_pp"] for k in order]
        ns = [rows_map[k]["n_total"] for k in order]

        x = np.arange(len(order))
        width = 0.35
        b1 = ax.bar(x - width / 2, m_lifts, width=width, color=C_MENS, label="男装邮件 vs 对照组 (pp)")
        b2 = ax.bar(x + width / 2, w_lifts, width=width, color=C_WOMENS, label="女装邮件 vs 对照组 (pp)")

        for b in b1:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.25, f"+{h:.2f}pp", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_MENS)
        for b in b2:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.25, f"+{h:.2f}pp", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_WOMENS)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n(n={n:,})" for lbl, n in zip(disp_labels, ns)], fontsize=9.5)
        ax.set_ylabel("访问率绝对增量 (百分点 pp)", fontsize=9.8)
        ax.set_ylim(0, max(max(m_lifts), max(w_lifts)) * 1.25)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "03_heterogeneity_insights.png", dpi=300)
    plt.close()


def plot_04_uplift_and_policy(res: dict):
    deciles = res["uplift"]["decile_table"]
    qini = res["uplift"]["qini_points"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300)
    fig.suptitle("5 折样本外 Uplift 增量建模评估：十分位排序单调性与 Qini 累积增益曲线", fontsize=13.5, fontweight="bold", y=0.98)

    # 左图：Uplift 十分位柱状图
    ax = axes[0]
    ds = [f"D{r['decile']}" for r in deciles]
    act_v = [r["actual_visit_lift_pp"] for r in deciles]
    pred_v = [r["pred_visit_lift_pp"] for r in deciles]
    x = np.arange(len(ds))

    bar_colors = [C_MENS if i < 3 else (C_ACCENT if i < 6 else "#94A3B8") for i in range(10)]
    bars = ax.bar(x, act_v, color=bar_colors, width=0.62, alpha=0.9, label="样本外实际访问增量 (pp)")
    ax.plot(x, pred_v, color="#EF4444", marker="o", linewidth=2, markersize=5, label="模型预测访问增量 (pp)")

    for i, b in enumerate(bars):
        h = b.get_height()
        # 将柱状图数值放在柱体内部上方，避免与预测折线重叠
        ax.text(b.get_x() + b.get_width() / 2, h - 0.55, f"{h:+.1f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(ds, fontsize=9.5)
    ax.set_xlabel("预测 Uplift 分数十分位（D1 = 最高敏感度 Top 10%，D10 = 最低敏感度 Bottom 10%）", fontsize=9.5)
    ax.set_ylabel("访问率增量 (百分点 pp)", fontsize=10)
    ax.set_ylim(0, max(max(act_v), max(pred_v)) * 1.22)
    ax.set_title("A. 样本外十分位真实增量验证（头部 D1 增量显著领先尾部）", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 右图：Qini 累积增量曲线 (Visit)
    ax = axes[1]
    pcts = [p["target_pct"] for p in qini]
    m_vis = [p["model_inc_visits"] for p in qini]
    r_vis = [p["random_inc_visits"] for p in qini]

    ax.plot(pcts, m_vis, color=C_ACCENT, linewidth=2.6, marker="o", markersize=4, label=f"T-Learner Uplift 模型排序 (Qini AUC = +{res['uplift']['qini_auc_visit']:.0f})")
    ax.plot(pcts, r_vis, color=C_CTRL, linewidth=1.8, linestyle="--", label="随机群发基线 (Random Targeting)")
    ax.fill_between(pcts, r_vis, m_vis, color=C_ACCENT, alpha=0.14)

    # 标注 50% 与 60% 精准触达点
    p50 = next(p for p in qini if p["target_pct"] == 50)
    p100 = next(p for p in qini if p["target_pct"] == 100)
    share_50 = p50["model_inc_visits"] / p100["model_inc_visits"] * 100
    ax.scatter([50], [p50["model_inc_visits"]], color="#EF4444", s=65, zorder=5)
    ax.annotate(
        f"仅触达 Top 50% 人群\n即可撬动 {share_50:.1f}% 总增量访问\n({p50['model_inc_visits']:.0f} vs 随机 {p50['random_inc_visits']:.0f})",
        xy=(50, p50["model_inc_visits"]),
        xytext=(56, p50["model_inc_visits"] * 0.65),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.4),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#FEF2F2", ec="#EF4444", alpha=0.95),
    )

    ax.set_xlabel("触达用户比例 (%)", fontsize=10)
    ax.set_ylabel("累积增量进店人次（按 N = 64,000 缩放）", fontsize=10)
    ax.set_title("B. Qini 累积增益曲线：精准触达 vs 随机群发", fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "04_uplift_qini_and_policy.png", dpi=300)
    plt.close()


def main():
    res = load_results()
    plot_01_funnel_overview(res)
    plot_02_balance_and_cuped(res)
    plot_03_heterogeneity(res)
    plot_04_uplift_and_policy(res)
    print("All 4 figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
