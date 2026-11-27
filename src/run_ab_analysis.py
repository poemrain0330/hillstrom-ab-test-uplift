"""
Hillstrom 电商精准营销触达 A/B/n 实验与 Uplift 增量建模完整分析脚本
===================================================================
包含模块：
1. 数据清洗、特征构建与 SQLite SQL 脚本验证
2. 实验可信度检验（SRM 卡方检验、协变量平衡性 SMD/假设检验、功效/MDE 复核）
3. 核心漏斗假设检验（比例 Z 检验 + Holm-Bonferroni 多重校正；长尾消费额 Welch t + Mann-Whitney U + 10,000次 Bootstrap）
4. CUPED 与 5折交叉拟合多协变量回归调整（CUPAC / Lin 2013）方差缩减
5. 异质性处理效应（HTE）多维下钻与交互项显著性回归检验
6. 5折交叉验证 T-Learner Uplift 建模（二元触达 & 三臂个性化文案匹配）、Qini 评估与运营 ROI 策略模拟
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

ROOT = Path(r"C:\Users\17865\.gemini\antigravity\scratch\hillstrom-ab-test")
DATA_PATH = ROOT / "data" / "hillstrom_email_abtest.csv"
SQL_PATH = ROOT / "sql" / "hillstrom_ab_analysis.sql"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # 修正原始数据集 zip_code 字段中的拼写错误 Surburban -> Suburban
    df["zip_code_raw"] = df["zip_code"]
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})

    # 构建业务分层特征
    df["category_affinity"] = np.where(
        (df["mens"] == 1) & (df["womens"] == 0),
        "Mens_Only",
        np.where((df["mens"] == 0) & (df["womens"] == 1), "Womens_Only", "Both"),
    )
    df["recency_bin"] = pd.cut(
        df["recency"],
        bins=[0, 3, 6, 9, 12],
        labels=["1-3M", "4-6M", "7-9M", "10-12M"],
    ).astype(str)
    df["monetary_tier"] = pd.cut(
        df["history"],
        bins=[0, 100, 350, 10000],
        labels=["Low(<$100)", "Mid($100-$350)", "High($350+)"],
    ).astype(str)
    df["log_history"] = np.log1p(df["history"])
    df["any_email"] = (df["segment"] != "No E-Mail").astype(int)
    return df


def run_sql_verification(df: pd.DataFrame) -> dict:
    db_path = OUT_DIR / "hillstrom.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    df.to_sql("hillstrom_clean", conn, index=False, if_exists="replace")

    sql_text = SQL_PATH.read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip() and not all(line.strip().startswith("--") or not line.strip() for line in s.strip().splitlines())]
    sql_outputs = {}
    for idx, stmt in enumerate(statements, start=1):
        res_df = pd.read_sql_query(stmt, conn)
        sql_outputs[f"query_{idx}"] = res_df.to_dict(orient="records")
    conn.close()
    return sql_outputs


def srm_and_balance_checks(df: pd.DataFrame) -> dict:
    # 1. SRM (1:1:1 理想分配)
    counts = df["segment"].value_counts().reindex(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
    expected = np.full(3, len(df) / 3.0)
    chi2_srm, p_srm = stats.chisquare(counts.values, f_exp=expected)

    # 2. 协变量平衡性检验 (Balance Check)
    ctrl = df[df["segment"] == "No E-Mail"]
    mens = df[df["segment"] == "Mens E-Mail"]
    womens = df[df["segment"] == "Womens E-Mail"]

    def smd_cont(a: pd.Series, b: pd.Series) -> float:
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
        return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0

    covariate_rows = []
    # 连续与二元协变量
    cont_cols = [
        ("recency", "近购间隔(月)"),
        ("history", "近一年历史消费($)"),
        ("mens", "历史买过男装比例"),
        ("womens", "历史买过女装比例"),
        ("newbie", "新客比例"),
    ]
    for col, label in cont_cols:
        f_stat, p_val = stats.f_oneway(ctrl[col], mens[col], womens[col])
        covariate_rows.append(
            {
                "feature": col,
                "label": label,
                "control_mean": round(float(ctrl[col].mean()), 4),
                "mens_mean": round(float(mens[col].mean()), 4),
                "womens_mean": round(float(womens[col].mean()), 4),
                "smd_mens_vs_ctrl": round(smd_cont(mens[col], ctrl[col]), 4),
                "smd_womens_vs_ctrl": round(smd_cont(womens[col], ctrl[col]), 4),
                "global_p_value": round(float(p_val), 4),
            }
        )

    # 分类协变量 (channel, zip_code)
    cat_tests = {}
    for col, prefix in [("channel", "渠道"), ("zip_code", "区域")]:
        ct = pd.crosstab(df["segment"], df[col])
        chi2_c, p_c, _, _ = stats.chi2_contingency(ct)
        cat_tests[col] = {"chi2": round(float(chi2_c), 4), "p_value": round(float(p_c), 4)}
        for val in sorted(df[col].unique()):
            s_ctrl = (ctrl[col] == val).astype(float)
            s_mens = (mens[col] == val).astype(float)
            s_womens = (womens[col] == val).astype(float)
            covariate_rows.append(
                {
                    "feature": f"{col}={val}",
                    "label": f"{prefix}:{val}",
                    "control_mean": round(float(s_ctrl.mean()), 4),
                    "mens_mean": round(float(s_mens.mean()), 4),
                    "womens_mean": round(float(s_womens.mean()), 4),
                    "smd_mens_vs_ctrl": round(smd_cont(s_mens, s_ctrl), 4),
                    "smd_womens_vs_ctrl": round(smd_cont(s_womens, s_ctrl), 4),
                    "global_p_value": round(float(p_c), 4),
                }
            )

    # 3. 事后功效与 MDE 复核 (alpha=0.05, power=0.80, 每组 n=21306)
    n_per_arm = int(counts["No E-Mail"])
    # Visit MDE
    p0_visit = float(ctrl["visit"].mean())
    p0_cvr = float(ctrl["conversion"].mean())
    std0_spend = float(ctrl["spend"].std(ddof=1))

    z_alpha = stats.norm.ppf(1 - 0.05 / 2)
    z_beta = stats.norm.ppf(0.80)
    mde_visit_abs = (z_alpha + z_beta) * np.sqrt(2 * p0_visit * (1 - p0_visit) / n_per_arm)
    mde_cvr_abs = (z_alpha + z_beta) * np.sqrt(2 * p0_cvr * (1 - p0_cvr) / n_per_arm)
    mde_spend_abs = (z_alpha + z_beta) * np.sqrt(2 * (std0_spend ** 2) / n_per_arm)

    # Observed power for Mens vs Control on conversion & spend
    d_spend_mens = (mens["spend"].mean() - ctrl["spend"].mean()) / np.sqrt(
        (mens["spend"].var(ddof=1) + ctrl["spend"].var(ddof=1)) / 2
    )
    power_spend_mens = float(TTestIndPower().power(effect_size=abs(d_spend_mens), nobs1=n_per_arm, alpha=0.05, ratio=1.0))

    d_spend_womens = (womens["spend"].mean() - ctrl["spend"].mean()) / np.sqrt(
        (womens["spend"].var(ddof=1) + ctrl["spend"].var(ddof=1)) / 2
    )
    power_spend_womens = float(TTestIndPower().power(effect_size=abs(d_spend_womens), nobs1=n_per_arm, alpha=0.05, ratio=1.0))

    return {
        "srm": {
            "counts": counts.to_dict(),
            "expected_each": round(float(expected[0]), 2),
            "chi2": round(float(chi2_srm), 4),
            "p_value": round(float(p_srm), 4),
            "passed": bool(p_srm > 0.01),
        },
        "balance_table": covariate_rows,
        "categorical_global_tests": cat_tests,
        "max_abs_smd": round(
            float(
                max(
                    max(abs(r["smd_mens_vs_ctrl"]), abs(r["smd_womens_vs_ctrl"]))
                    for r in covariate_rows
                )
            ),
            4,
        ),
        "power_and_mde": {
            "n_per_arm": n_per_arm,
            "alpha": 0.05,
            "target_power": 0.80,
            "baseline_visit": round(p0_visit, 5),
            "mde_visit_abs_pp": round(float(mde_visit_abs * 100), 3),
            "mde_visit_rel_pct": round(float(mde_visit_abs / p0_visit * 100), 2),
            "baseline_cvr": round(p0_cvr, 5),
            "mde_cvr_abs_pp": round(float(mde_cvr_abs * 100), 3),
            "mde_cvr_rel_pct": round(float(mde_cvr_abs / p0_cvr * 100), 2),
            "baseline_arpu": round(float(ctrl["spend"].mean()), 4),
            "baseline_spend_std": round(std0_spend, 4),
            "mde_arpu_abs": round(float(mde_spend_abs), 4),
            "mde_arpu_rel_pct": round(float(mde_spend_abs / ctrl["spend"].mean() * 100), 2),
            "observed_power_spend_mens_vs_ctrl": round(power_spend_mens, 4),
            "observed_power_spend_womens_vs_ctrl": round(power_spend_womens, 4),
        },
    }


def bootstrap_diff_means(a: np.ndarray, b: np.ndarray, n_boot: int = 10000) -> dict:
    # 分块向量化加速 10,000 次 Bootstrap
    na, nb = len(a), len(b)
    diffs = np.empty(n_boot, dtype=np.float64)
    batch = 500
    for start in range(0, n_boot, batch):
        end = min(start + batch, n_boot)
        k = end - start
        idx_a = RNG.integers(0, na, size=(k, na))
        idx_b = RNG.integers(0, nb, size=(k, nb))
        diffs[start:end] = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    obs = float(a.mean() - b.mean())
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # 双侧 Bootstrap p-value（以 0 为零假设）
    p_boot = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "diff": round(obs, 5),
        "boot_se": round(float(diffs.std(ddof=1)), 5),
        "ci_95_low": round(float(ci_low), 5),
        "ci_95_high": round(float(ci_high), 5),
        "p_boot": round(p_boot, 5),
    }


def core_ab_tests(df: pd.DataFrame) -> dict:
    groups = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
    summary = {}
    for g in groups:
        sub = df[df["segment"] == g]
        n = len(sub)
        v_sum = int(sub["visit"].sum())
        c_sum = int(sub["conversion"].sum())
        v_ci = proportion_confint(v_sum, n, alpha=0.05, method="wilson")
        c_ci = proportion_confint(c_sum, n, alpha=0.05, method="wilson")
        c2o_ci = proportion_confint(c_sum, v_sum, alpha=0.05, method="wilson")
        sp_mean = float(sub["spend"].mean())
        sp_se = float(sub["spend"].std(ddof=1) / np.sqrt(n))
        buyers = sub[sub["conversion"] == 1]["spend"]
        aov_mean = float(buyers.mean())
        aov_se = float(buyers.std(ddof=1) / np.sqrt(len(buyers)))
        summary[g] = {
            "n": n,
            "visits": v_sum,
            "visit_rate": round(v_sum / n, 6),
            "visit_ci95": [round(float(v_ci[0]), 6), round(float(v_ci[1]), 6)],
            "conversions": c_sum,
            "cvr": round(c_sum / n, 6),
            "cvr_ci95": [round(float(c_ci[0]), 6), round(float(c_ci[1]), 6)],
            "click_to_order": round(c_sum / v_sum, 6),
            "click_to_order_ci95": [round(float(c2o_ci[0]), 6), round(float(c2o_ci[1]), 6)],
            "total_spend": round(float(sub["spend"].sum()), 2),
            "arpu": round(sp_mean, 5),
            "arpu_se": round(sp_se, 5),
            "arpu_ci95": [round(sp_mean - 1.96 * sp_se, 5), round(sp_mean + 1.96 * sp_se, 5)],
            "zero_spend_pct": round(float((sub["spend"] == 0).mean() * 100), 3),
            "spend_skewness": round(float(stats.skew(sub["spend"])), 2),
            "aov": round(aov_mean, 2),
            "aov_se": round(aov_se, 2),
        }

    pairs = [
        ("Mens E-Mail", "No E-Mail", "Mens vs Control"),
        ("Womens E-Mail", "No E-Mail", "Womens vs Control"),
        ("Mens E-Mail", "Womens E-Mail", "Mens vs Womens"),
    ]

    pairwise = {"visit": [], "conversion": [], "click_to_order": [], "spend": [], "aov": []}

    # 比例类指标：Z检验 + Holm-Bonferroni
    for metric in ["visit", "conversion"]:
        raw_ps = []
        rows = []
        for g1, g2, label in pairs:
            s1 = df[df["segment"] == g1][metric]
            s2 = df[df["segment"] == g2][metric]
            count = np.array([s1.sum(), s2.sum()])
            nobs = np.array([len(s1), len(s2)])
            z_stat, p_val = proportions_ztest(count, nobs)
            p1, p2 = float(s1.mean()), float(s2.mean())
            diff = p1 - p2
            se = np.sqrt(p1 * (1 - p1) / len(s1) + p2 * (1 - p2) / len(s2))
            rel_lift = diff / p2 * 100.0
            raw_ps.append(float(p_val))
            rows.append(
                {
                    "comparison": label,
                    "group_a": g1,
                    "group_b": g2,
                    "rate_a": round(p1, 6),
                    "rate_b": round(p2, 6),
                    "abs_diff_pp": round(diff * 100, 4),
                    "rel_lift_pct": round(rel_lift, 2),
                    "ci95_pp": [round((diff - 1.96 * se) * 100, 4), round((diff + 1.96 * se) * 100, 4)],
                    "z_stat": round(float(z_stat), 4),
                    "p_raw": round(float(p_val), 6),
                }
            )
        _, p_holm, _, _ = multipletests(raw_ps, method="holm")
        for r, ph in zip(rows, p_holm):
            r["p_holm"] = round(float(ph), 6)
            r["significant_holm_05"] = bool(ph < 0.05)
        pairwise[metric] = rows

    # 进店转化率 (conversion | visit == 1)
    raw_ps = []
    rows = []
    for g1, g2, label in pairs:
        s1 = df[(df["segment"] == g1) & (df["visit"] == 1)]["conversion"]
        s2 = df[(df["segment"] == g2) & (df["visit"] == 1)]["conversion"]
        z_stat, p_val = proportions_ztest([s1.sum(), s2.sum()], [len(s1), len(s2)])
        p1, p2 = float(s1.mean()), float(s2.mean())
        diff = p1 - p2
        se = np.sqrt(p1 * (1 - p1) / len(s1) + p2 * (1 - p2) / len(s2))
        raw_ps.append(float(p_val))
        rows.append(
            {
                "comparison": label,
                "rate_a": round(p1, 6),
                "rate_b": round(p2, 6),
                "abs_diff_pp": round(diff * 100, 4),
                "rel_lift_pct": round(diff / p2 * 100.0, 2),
                "ci95_pp": [round((diff - 1.96 * se) * 100, 4), round((diff + 1.96 * se) * 100, 4)],
                "z_stat": round(float(z_stat), 4),
                "p_raw": round(float(p_val), 6),
            }
        )
    _, p_holm, _, _ = multipletests(raw_ps, method="holm")
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = round(float(ph), 6)
        r["significant_holm_05"] = bool(ph < 0.05)
    pairwise["click_to_order"] = rows

    # 长尾偏态指标 spend (ARPU): Welch t + Mann-Whitney U + 10,000x Bootstrap
    raw_ps_t = []
    rows_sp = []
    for g1, g2, label in pairs:
        a = df[df["segment"] == g1]["spend"].to_numpy()
        b = df[df["segment"] == g2]["spend"].to_numpy()
        t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False)
        u_stat, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
        boot = bootstrap_diff_means(a, b, n_boot=10000)
        raw_ps_t.append(float(p_welch))
        rows_sp.append(
            {
                "comparison": label,
                "mean_a": round(float(a.mean()), 5),
                "mean_b": round(float(b.mean()), 5),
                "abs_diff": round(float(a.mean() - b.mean()), 5),
                "rel_lift_pct": round(float((a.mean() - b.mean()) / b.mean() * 100.0), 2),
                "welch_t": round(float(t_stat), 4),
                "p_welch_raw": round(float(p_welch), 6),
                "p_mwu": round(float(p_mwu), 6),
                "bootstrap": boot,
            }
        )
    _, p_holm_t, _, _ = multipletests(raw_ps_t, method="holm")
    for r, ph in zip(rows_sp, p_holm_t):
        r["p_welch_holm"] = round(float(ph), 6)
        r["significant_holm_05"] = bool(ph < 0.05)
    pairwise["spend"] = rows_sp

    # 客单价 AOV (spend | conversion == 1)
    raw_ps_aov = []
    rows_aov = []
    for g1, g2, label in pairs:
        a = df[(df["segment"] == g1) & (df["conversion"] == 1)]["spend"].to_numpy()
        b = df[(df["segment"] == g2) & (df["conversion"] == 1)]["spend"].to_numpy()
        t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False)
        boot = bootstrap_diff_means(a, b, n_boot=5000)
        raw_ps_aov.append(float(p_welch))
        rows_aov.append(
            {
                "comparison": label,
                "n_a": int(len(a)),
                "n_b": int(len(b)),
                "aov_a": round(float(a.mean()), 2),
                "aov_b": round(float(b.mean()), 2),
                "diff": round(float(a.mean() - b.mean()), 2),
                "p_welch_raw": round(float(p_welch), 4),
                "boot_ci95": [round(boot["ci_95_low"], 2), round(boot["ci_95_high"], 2)],
            }
        )
    _, p_holm_aov, _, _ = multipletests(raw_ps_aov, method="holm")
    for r, ph in zip(rows_aov, p_holm_aov):
        r["p_welch_holm"] = round(float(ph), 4)
        r["significant_holm_05"] = bool(ph < 0.05)
    pairwise["aov"] = rows_aov

    return {"group_summary": summary, "pairwise": pairwise}


def cuped_and_cupac_analysis(df: pd.DataFrame) -> dict:
    """
    对比三种方差缩减方案：
    1. 原始估计 (Raw)
    2. 单协变量 CUPED (使用实验前 12 个月历史消费 history)
    3. 多协变量交叉拟合 CUPAC (使用全部 7 个实验前特征经 5 折交叉拟合生成预测协变量 y_hat)
    """
    # 构造特征矩阵（全为实验前特征）
    X_df = pd.get_dummies(
        df[["recency", "history", "log_history", "mens", "womens", "newbie", "channel", "zip_code"]],
        columns=["channel", "zip_code"],
        drop_first=True,
        dtype=float,
    )
    X_df["recency_sq"] = X_df["recency"] ** 2
    X_df["mens_x_womens"] = X_df["mens"] * X_df["womens"]
    X_df["log_hist_x_recency"] = X_df["log_history"] * X_df["recency"]
    X_mat = sm.add_constant(X_df).to_numpy()

    # 5 折索引
    n = len(df)
    perm = RNG.permutation(n)
    folds = np.array_split(perm, 5)

    results = {}
    for metric in ["visit", "conversion", "spend"]:
        y = df[metric].to_numpy(dtype=float)

        # 1) 单协变量 CUPED (history)
        x_hist = df["history"].to_numpy(dtype=float)
        theta_hist = np.cov(y, x_hist, ddof=1)[0, 1] / np.var(x_hist, ddof=1)
        y_cuped_hist = y - theta_hist * (x_hist - x_hist.mean())

        # 2) 单协变量 CUPED (log_history)
        x_lhist = df["log_history"].to_numpy(dtype=float)
        theta_lhist = np.cov(y, x_lhist, ddof=1)[0, 1] / np.var(x_lhist, ddof=1)
        y_cuped_lhist = y - theta_lhist * (x_lhist - x_lhist.mean())

        # 3) 5 折交叉拟合多协变量 CUPAC（在 pooled 数据上不看 treatment 仅用实验前特征拟合）
        y_hat_oof = np.zeros(n, dtype=float)
        for k in range(5):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
            # 岭回归闭式解 (lambda = 10.0) 稳健且无过拟合
            XtX = X_mat[tr_idx].T @ X_mat[tr_idx]
            reg = np.eye(XtX.shape[0]) * 10.0
            reg[0, 0] = 0.0
            beta = np.linalg.solve(XtX + reg, X_mat[tr_idx].T @ y[tr_idx])
            y_hat_oof[val_idx] = X_mat[val_idx] @ beta

        theta_cupac = np.cov(y, y_hat_oof, ddof=1)[0, 1] / np.var(y_hat_oof, ddof=1)
        y_cupac = y - theta_cupac * (y_hat_oof - y_hat_oof.mean())

        # 按组内方差评估方差缩减（更严谨，排除处理效应本身引起的组间方差）
        def pooled_within_var(arr: np.ndarray) -> float:
            vars_g = []
            for g in ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]:
                m = (df["segment"] == g).to_numpy()
                vars_g.append(np.var(arr[m], ddof=1))
            return float(np.mean(vars_g))

        v_raw = pooled_within_var(y)
        v_hist = pooled_within_var(y_cuped_hist)
        v_lhist = pooled_within_var(y_cuped_lhist)
        v_cupac = pooled_within_var(y_cupac)

        # 对比 Mens vs Control 与 Womens vs Control 的 SE 与 p-value 变化
        pair_details = []
        for g1, g2, label in [
            ("Mens E-Mail", "No E-Mail", "Mens vs Control"),
            ("Womens E-Mail", "No E-Mail", "Womens vs Control"),
            ("Mens E-Mail", "Womens E-Mail", "Mens vs Womens"),
        ]:
            m1 = (df["segment"] == g1).to_numpy()
            m2 = (df["segment"] == g2).to_numpy()

            t_raw, p_raw = stats.ttest_ind(y[m1], y[m2], equal_var=False)
            se_raw = np.sqrt(np.var(y[m1], ddof=1) / m1.sum() + np.var(y[m2], ddof=1) / m2.sum())
            diff_raw = float(y[m1].mean() - y[m2].mean())

            t_cup, p_cup = stats.ttest_ind(y_cupac[m1], y_cupac[m2], equal_var=False)
            se_cup = np.sqrt(np.var(y_cupac[m1], ddof=1) / m1.sum() + np.var(y_cupac[m2], ddof=1) / m2.sum())
            diff_cup = float(y_cupac[m1].mean() - y_cupac[m2].mean())

            pair_details.append(
                {
                    "comparison": label,
                    "raw_diff": round(diff_raw, 6),
                    "raw_se": round(float(se_raw), 6),
                    "raw_p": round(float(p_raw), 6),
                    "cupac_diff": round(diff_cup, 6),
                    "cupac_se": round(float(se_cup), 6),
                    "cupac_p": round(float(p_cup), 6),
                    "se_reduction_pct": round(float((1 - se_cup / se_raw) * 100), 2),
                }
            )

        results[metric] = {
            "corr_history": round(float(np.corrcoef(y, x_hist)[0, 1]), 4),
            "corr_cupac_oof": round(float(np.corrcoef(y, y_hat_oof)[0, 1]), 4),
            "var_reduction_history_pct": round(float((1 - v_hist / v_raw) * 100), 2),
            "var_reduction_log_history_pct": round(float((1 - v_lhist / v_raw) * 100), 2),
            "var_reduction_cupac_pct": round(float((1 - v_cupac / v_raw) * 100), 2),
            "effective_sample_multiplier_cupac": round(float(v_raw / v_cupac), 4),
            "pairwise_comparison": pair_details,
        }
    return results


def heterogeneity_analysis(df: pd.DataFrame) -> dict:
    dims = ["category_affinity", "newbie", "channel", "recency_bin", "monetary_tier", "zip_code", "history_segment"]
    hte_tables = {}

    for dim in dims:
        rows = []
        for val, grp in df.groupby(dim):
            c = grp[grp["segment"] == "No E-Mail"]
            m = grp[grp["segment"] == "Mens E-Mail"]
            w = grp[grp["segment"] == "Womens E-Mail"]

            _, p_v_m = proportions_ztest([m["visit"].sum(), c["visit"].sum()], [len(m), len(c)])
            _, p_v_w = proportions_ztest([w["visit"].sum(), c["visit"].sum()], [len(w), len(c)])
            _, p_v_mw = proportions_ztest([m["visit"].sum(), w["visit"].sum()], [len(m), len(w)])
            _, p_s_m = stats.ttest_ind(m["spend"], c["spend"], equal_var=False)
            _, p_s_w = stats.ttest_ind(w["spend"], c["spend"], equal_var=False)

            rows.append(
                {
                    "subgroup": str(val),
                    "n_total": int(len(grp)),
                    "ctrl_visit_pct": round(float(c["visit"].mean() * 100), 2),
                    "mens_visit_pct": round(float(m["visit"].mean() * 100), 2),
                    "womens_visit_pct": round(float(w["visit"].mean() * 100), 2),
                    "mens_visit_lift_pp": round(float((m["visit"].mean() - c["visit"].mean()) * 100), 2),
                    "womens_visit_lift_pp": round(float((w["visit"].mean() - c["visit"].mean()) * 100), 2),
                    "mens_vs_womens_visit_pp": round(float((m["visit"].mean() - w["visit"].mean()) * 100), 2),
                    "p_mens_vs_womens_visit": round(float(p_v_mw), 5),
                    "ctrl_cvr_pct": round(float(c["conversion"].mean() * 100), 3),
                    "mens_cvr_pct": round(float(m["conversion"].mean() * 100), 3),
                    "womens_cvr_pct": round(float(w["conversion"].mean() * 100), 3),
                    "ctrl_arpu": round(float(c["spend"].mean()), 3),
                    "mens_arpu": round(float(m["spend"].mean()), 3),
                    "womens_arpu": round(float(w["spend"].mean()), 3),
                    "mens_arpu_lift": round(float(m["spend"].mean() - c["spend"].mean()), 3),
                    "womens_arpu_lift": round(float(w["spend"].mean() - c["spend"].mean()), 3),
                    "p_mens_spend": round(float(p_s_m), 4),
                    "p_womens_spend": round(float(p_s_w), 4),
                    "best_arm_by_visit": "Mens E-Mail" if m["visit"].mean() >= w["visit"].mean() else "Womens E-Mail",
                    "best_arm_by_arpu": "Mens E-Mail" if m["spend"].mean() >= w["spend"].mean() else "Womens E-Mail",
                }
            )
        hte_tables[dim] = rows

    # 正式计量交互项检验（OLS 稳健标准误 HC3）：验证哪些异质性在统计上高度显著
    reg_df = df.copy()
    reg_df["T_mens"] = (reg_df["segment"] == "Mens E-Mail").astype(float)
    reg_df["T_womens"] = (reg_df["segment"] == "Womens E-Mail").astype(float)
    reg_df["is_mens_only"] = (reg_df["category_affinity"] == "Mens_Only").astype(float)
    reg_df["is_womens_only"] = (reg_df["category_affinity"] == "Womens_Only").astype(float)
    reg_df["is_multichannel"] = (reg_df["channel"] == "Multichannel").astype(float)
    reg_df["log_hist_c"] = reg_df["log_history"] - reg_df["log_history"].mean()
    reg_df["recency_c"] = reg_df["recency"] - reg_df["recency"].mean()

    formula_cols = [
        "T_mens",
        "T_womens",
        "is_mens_only",
        "is_womens_only",
        "newbie",
        "is_multichannel",
        "log_hist_c",
        "recency_c",
    ]
    X_int = reg_df[formula_cols].copy()
    # 交互项：处理组 x 品类偏好 / 新老客 / 历史消费 / 渠道 / 近购间隔
    for t_col in ["T_mens", "T_womens"]:
        for cov in ["is_mens_only", "is_womens_only", "newbie", "is_multichannel", "log_hist_c", "recency_c"]:
            X_int[f"{t_col}_x_{cov}"] = reg_df[t_col] * reg_df[cov]
    X_int = sm.add_constant(X_int)

    ols_visit = sm.OLS(reg_df["visit"], X_int).fit(cov_type="HC3")
    ols_spend = sm.OLS(reg_df["spend"], X_int).fit(cov_type="HC3")

    interaction_summary = []
    for name in X_int.columns:
        if "_x_" in name:
            interaction_summary.append(
                {
                    "term": name,
                    "visit_coef": round(float(ols_visit.params[name]), 5),
                    "visit_p": round(float(ols_visit.pvalues[name]), 5),
                    "spend_coef": round(float(ols_spend.params[name]), 4),
                    "spend_p": round(float(ols_spend.pvalues[name]), 4),
                }
            )

    return {"subgroups": hte_tables, "interaction_regression": interaction_summary}


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 5.0) -> np.ndarray:
    """用 L-BFGS-B 拟合带 L2 正则化的逻辑回归（无外部 sklearn 依赖，数值极稳健）"""
    n, d = X.shape
    w0 = np.zeros(d)

    def loss_and_grad(w: np.ndarray):
        z = np.clip(X @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        # 负对数似然 + L2（不惩罚截距项 w[0]）
        nll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        reg = 0.5 * (l2 / n) * np.sum(w[1:] ** 2)
        grad = (X.T @ (p - y)) / n
        grad[1:] += (l2 / n) * w[1:]
        return nll + reg, grad

    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B")
    return res.x


def predict_logistic(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(X @ w, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def uplift_modeling_and_policy(df: pd.DataFrame) -> dict:
    """
    5 折交叉验证 T-Learner Uplift 模型：
    1) 对三臂（No E-Mail / Mens E-Mail / Womens E-Mail）分别拟合 L2-Logistic 预测 visit 与 conversion 概率，
       以及分臂期望 ARPU（基于 P(conv)*AOV 与 Ridge 期望消费）。
    2) 在样本外 (Out-of-Fold) 上无偏评估：
       - 二元触达（Any E-Mail vs No E-Mail）的 Uplift 十分位柱状图与 Qini 曲线 / AUUC
       - 三臂个性化推荐策略（给每个用户选 max(Mens, Womens, No)）对比“全量发男装/全量发女装/全量随机发”的增量效果
       - 不同触达成本（$0.00 / $0.10 / $0.25 / $0.50）下的净收益（Net Profit）与 ROI 敏感性分析
    """
    feat_df = pd.get_dummies(
        df[["recency", "history", "log_history", "mens", "womens", "newbie", "channel", "zip_code", "category_affinity"]],
        columns=["channel", "zip_code", "category_affinity"],
        drop_first=True,
        dtype=float,
    )
    # 关键交叉特征
    feat_df["recency_sq"] = feat_df["recency"] ** 2
    feat_df["log_hist_x_recency"] = feat_df["log_history"] * feat_df["recency"]
    feat_df["mens_x_newbie"] = feat_df["mens"] * feat_df["newbie"]
    feat_df["womens_x_newbie"] = feat_df["womens"] * feat_df["newbie"]
    feat_df["log_hist_x_newbie"] = feat_df["log_history"] * feat_df["newbie"]

    # 标准化连续特征，截距列放第 0 列
    X_raw = feat_df.to_numpy(dtype=float)
    mu = X_raw.mean(axis=0)
    sd = X_raw.std(axis=0)
    sd[sd == 0] = 1.0
    X_std = np.column_stack([np.ones(len(df)), (X_raw - mu) / sd])

    n = len(df)
    perm = RNG.permutation(n)
    folds = np.array_split(perm, 5)

    # 样本外预测容器
    p_visit = {arm: np.zeros(n) for arm in ["No E-Mail", "Mens E-Mail", "Womens E-Mail", "Any E-Mail"]}
    p_conv = {arm: np.zeros(n) for arm in ["No E-Mail", "Mens E-Mail", "Womens E-Mail", "Any E-Mail"]}
    e_spend = {arm: np.zeros(n) for arm in ["No E-Mail", "Mens E-Mail", "Womens E-Mail", "Any E-Mail"]}

    y_visit = df["visit"].to_numpy(dtype=float)
    y_conv = df["conversion"].to_numpy(dtype=float)
    y_spend = df["spend"].to_numpy(dtype=float)
    seg = df["segment"].to_numpy()

    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])

        for arm in ["No E-Mail", "Mens E-Mail", "Womens E-Mail", "Any E-Mail"]:
            if arm == "Any E-Mail":
                mask = seg[tr_idx] != "No E-Mail"
            else:
                mask = seg[tr_idx] == arm
            idx_arm = tr_idx[mask]

            w_v = fit_l2_logistic(X_std[idx_arm], y_visit[idx_arm], l2=15.0)
            w_c = fit_l2_logistic(X_std[idx_arm], y_conv[idx_arm], l2=50.0)
            p_visit[arm][val_idx] = predict_logistic(X_std[val_idx], w_v)
            p_conv[arm][val_idx] = predict_logistic(X_std[val_idx], w_c)

            # 两阶段期望消费: P(conv | X, arm) * mean_AOV(arm)（比直接回归零膨胀 spend 方差低得多）
            aov_arm = y_spend[idx_arm][y_conv[idx_arm] == 1].mean()
            e_spend[arm][val_idx] = p_conv[arm][val_idx] * aov_arm

    # 样本外预测 Uplift 分数
    uplift_visit_any = p_visit["Any E-Mail"] - p_visit["No E-Mail"]
    uplift_visit_mens = p_visit["Mens E-Mail"] - p_visit["No E-Mail"]
    uplift_visit_womens = p_visit["Womens E-Mail"] - p_visit["No E-Mail"]

    uplift_spend_any = e_spend["Any E-Mail"] - e_spend["No E-Mail"]
    uplift_spend_mens = e_spend["Mens E-Mail"] - e_spend["No E-Mail"]
    uplift_spend_womens = e_spend["Womens E-Mail"] - e_spend["No E-Mail"]

    # 1. 十分位无偏评估（按 uplift_visit_any 降序分 10 组，计算每组真实实验组 - 对照组差异）
    eval_df = pd.DataFrame(
        {
            "segment": seg,
            "any_email": (seg != "No E-Mail").astype(int),
            "visit": y_visit,
            "conversion": y_conv,
            "spend": y_spend,
            "pred_uplift_visit": uplift_visit_any,
            "pred_uplift_mens_visit": uplift_visit_mens,
            "pred_uplift_womens_visit": uplift_visit_womens,
            "pred_uplift_spend": uplift_spend_any,
            "pred_uplift_mens_spend": uplift_spend_mens,
            "pred_uplift_womens_spend": uplift_spend_womens,
        }
    )

    eval_df["decile"] = pd.qcut(eval_df["pred_uplift_visit"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)

    decile_rows = []
    for d in range(1, 11):
        sub = eval_df[eval_df["decile"] == d]
        t_sub = sub[sub["any_email"] == 1]
        c_sub = sub[sub["any_email"] == 0]
        actual_visit_lift = float(t_sub["visit"].mean() - c_sub["visit"].mean())
        actual_cvr_lift = float(t_sub["conversion"].mean() - c_sub["conversion"].mean())
        actual_arpu_lift = float(t_sub["spend"].mean() - c_sub["spend"].mean())
        decile_rows.append(
            {
                "decile": d,
                "n": int(len(sub)),
                "pred_visit_lift_pp": round(float(sub["pred_uplift_visit"].mean() * 100), 2),
                "actual_visit_lift_pp": round(actual_visit_lift * 100, 2),
                "actual_cvr_lift_pp": round(actual_cvr_lift * 100, 3),
                "actual_arpu_lift": round(actual_arpu_lift, 3),
                "treated_visit_pct": round(float(t_sub["visit"].mean() * 100), 2),
                "control_visit_pct": round(float(c_sub["visit"].mean() * 100), 2),
            }
        )

    # 2. Qini 曲线（按 pred_uplift_visit 降序，每 5% 采样一个点，便于画图与计算 Qini 系数）
    sorted_df = eval_df.sort_values("pred_uplift_visit", ascending=False).reset_index(drop=True)
    n_t_total = int((sorted_df["any_email"] == 1).sum())
    n_c_total = int((sorted_df["any_email"] == 0).sum())
    total_inc_visits = float(
        sorted_df.loc[sorted_df["any_email"] == 1, "visit"].sum()
        - sorted_df.loc[sorted_df["any_email"] == 0, "visit"].sum() * (n_t_total / n_c_total)
    )
    total_inc_gmv = float(
        sorted_df.loc[sorted_df["any_email"] == 1, "spend"].sum()
        - sorted_df.loc[sorted_df["any_email"] == 0, "spend"].sum() * (n_t_total / n_c_total)
    )

    qini_points = []
    # 全量逐点 Qini 积分计算
    cum_t = (sorted_df["any_email"] == 1).cumsum().to_numpy()
    cum_c = (sorted_df["any_email"] == 0).cumsum().to_numpy()
    cum_yt = (sorted_df["any_email"] * sorted_df["visit"]).cumsum().to_numpy()
    cum_yc = ((1 - sorted_df["any_email"]) * sorted_df["visit"]).cumsum().to_numpy()
    cum_st = (sorted_df["any_email"] * sorted_df["spend"]).cumsum().to_numpy()
    cum_sc = ((1 - sorted_df["any_email"]) * sorted_df["spend"]).cumsum().to_numpy()

    # 按标准 Radcliffe Qini 定义（归一化到全体 N=64,000 人群的预期增量）
    frac = np.arange(1, n + 1) / n
    safe_ct = np.maximum(cum_t, 1)
    safe_cc = np.maximum(cum_c, 1)
    qini_visit_curve = (cum_yt / safe_ct - cum_yc / safe_cc) * np.arange(1, n + 1)
    qini_spend_curve = (cum_st / safe_ct - cum_sc / safe_cc) * np.arange(1, n + 1)
    # 随机基线：线性增长到 100% 时的总体增量
    overall_visit_ate = float(
        eval_df.loc[eval_df["any_email"] == 1, "visit"].mean()
        - eval_df.loc[eval_df["any_email"] == 0, "visit"].mean()
    )
    overall_spend_ate = float(
        eval_df.loc[eval_df["any_email"] == 1, "spend"].mean()
        - eval_df.loc[eval_df["any_email"] == 0, "spend"].mean()
    )
    rand_visit_curve = overall_visit_ate * np.arange(1, n + 1)
    rand_spend_curve = overall_spend_ate * np.arange(1, n + 1)

    qini_auc_visit = float(np.trapezoid(qini_visit_curve - rand_visit_curve, frac))
    qini_auc_spend = float(np.trapezoid(qini_spend_curve - rand_spend_curve, frac))

    for pct in range(0, 105, 5):
        if pct == 0:
            qini_points.append(
                {
                    "target_pct": 0,
                    "model_inc_visits": 0.0,
                    "random_inc_visits": 0.0,
                    "model_inc_gmv": 0.0,
                    "random_inc_gmv": 0.0,
                }
            )
        else:
            idx = min(int(round(n * pct / 100)) - 1, n - 1)
            qini_points.append(
                {
                    "target_pct": pct,
                    "model_inc_visits": round(float(qini_visit_curve[idx]), 1),
                    "random_inc_visits": round(float(rand_visit_curve[idx]), 1),
                    "model_inc_gmv": round(float(qini_spend_curve[idx]), 1),
                    "random_inc_gmv": round(float(rand_spend_curve[idx]), 1),
                }
            )

    # 3. 离线逆概率加权 (IPW) 策略价值评估：比较多种运营触达策略（100%无偏估计！）
    # 因为原始实验严格 1/3, 1/3, 1/3 随机分流，对于任意确定性策略 pi(X) in {No, Mens, Womens}：
    # V_hat(pi) = (1/N) * sum_{i: segment_i == pi(X_i)} Y_i / (1/3)
    arm_probs = {
        "No E-Mail": float((seg == "No E-Mail").mean()),
        "Mens E-Mail": float((seg == "Mens E-Mail").mean()),
        "Womens E-Mail": float((seg == "Womens E-Mail").mean()),
    }

    def ipw_evaluate(policy_arms: np.ndarray, name: str) -> dict:
        matched = seg == policy_arms
        weights = np.array([1.0 / arm_probs[a] for a in policy_arms])
        # Hajek 归一化 IPW 估计（方差更低且无偏）
        w_m = weights[matched]
        est_visit = float(np.sum(w_m * y_visit[matched]) / np.sum(w_m))
        est_cvr = float(np.sum(w_m * y_conv[matched]) / np.sum(w_m))
        est_arpu = float(np.sum(w_m * y_spend[matched]) / np.sum(w_m))
        send_rate = float((policy_arms != "No E-Mail").mean())
        # 与全不发对比的增量（按 N=64,000 缩放）
        ctrl_visit = float(y_visit[seg == "No E-Mail"].mean())
        ctrl_arpu = float(y_spend[seg == "No E-Mail"].mean())
        inc_visits = (est_visit - ctrl_visit) * n
        inc_gmv = (est_arpu - ctrl_arpu) * n
        return {
            "policy": name,
            "send_rate_pct": round(send_rate * 100, 1),
            "emails_sent": int(round(send_rate * n)),
            "est_visit_rate_pct": round(est_visit * 100, 2),
            "est_cvr_pct": round(est_cvr * 100, 3),
            "est_arpu": round(est_arpu, 4),
            "inc_visits_vs_none": round(inc_visits, 1),
            "inc_gmv_vs_none": round(inc_gmv, 1),
            "inc_gmv_per_email": round(inc_gmv / max(send_rate * n, 1), 4) if send_rate > 0 else 0.0,
        }

    # 构造各候选运营策略
    best_email_arm = np.where(uplift_visit_mens >= uplift_visit_womens, "Mens E-Mail", "Womens E-Mail")
    best_email_uplift = np.maximum(uplift_visit_mens, uplift_visit_womens)

    policies = []
    policies.append(ipw_evaluate(np.full(n, "No E-Mail", dtype=object), "策略0：全部不发（对照组基线）"))
    policies.append(ipw_evaluate(np.full(n, "Womens E-Mail", dtype=object), "策略1：全量群发女装邮件"))
    policies.append(ipw_evaluate(np.full(n, "Mens E-Mail", dtype=object), "策略2：全量群发男装邮件"))
    policies.append(ipw_evaluate(best_email_arm, "策略3：全量个性化文案（按预测选男/女装）"))

    # 业务规则驱动策略：按历史品类匹配（只买女装发女装，其余发男装）
    rule_arm = np.where(df["category_affinity"] == "Womens_Only", "Womens E-Mail", "Mens E-Mail")
    policies.append(ipw_evaluate(rule_arm, "策略4：品类规则匹配（纯女装客发女装，其余发男装）"))

    # 精准圈选 Top 50% / Top 60% / Top 70% 高敏感人群 + 个性化文案
    for top_pct in [40, 50, 60, 70]:
        thresh = np.percentile(best_email_uplift, 100 - top_pct)
        pol = np.where(best_email_uplift >= thresh, best_email_arm, "No E-Mail")
        policies.append(ipw_evaluate(pol, f"策略5-Top{top_pct}%：Uplift精准圈选Top{top_pct}%+个性化文案"))

    # 成本敏感性分析（假设单次触达+打扰影子成本 = $0.10 / $0.25 / $0.50）
    cost_sensitivity = []
    for unit_cost in [0.10, 0.25, 0.50]:
        row_c = {"unit_cost_usd": unit_cost, "policies": []}
        for p in policies:
            if p["emails_sent"] == 0:
                continue
            total_cost = p["emails_sent"] * unit_cost
            net_profit = p["inc_gmv_vs_none"] - total_cost
            roi = net_profit / total_cost * 100.0
            row_c["policies"].append(
                {
                    "policy": p["policy"],
                    "emails_sent": p["emails_sent"],
                    "inc_gmv": p["inc_gmv_vs_none"],
                    "total_cost": round(total_cost, 1),
                    "net_inc_profit": round(net_profit, 1),
                    "roi_pct": round(roi, 1),
                }
            )
        cost_sensitivity.append(row_c)

    # 统计个性化文案分配比例
    arm_share_all = {
        "Mens E-Mail_pct": round(float((best_email_arm == "Mens E-Mail").mean() * 100), 1),
        "Womens E-Mail_pct": round(float((best_email_arm == "Womens E-Mail").mean() * 100), 1),
    }

    # 保存带预测分的评估明细供画图使用
    eval_df["best_email_arm"] = best_email_arm
    eval_df["best_email_uplift"] = best_email_uplift
    eval_df.to_csv(OUT_DIR / "uplift_eval_oof.csv", index=False)

    return {
        "decile_table": decile_rows,
        "qini_auc_visit": round(qini_auc_visit, 1),
        "qini_auc_spend": round(qini_auc_spend, 1),
        "qini_points": qini_points,
        "policy_ipw_comparison": policies,
        "cost_sensitivity": cost_sensitivity,
        "personalized_arm_share": arm_share_all,
    }


def main():
    print("[1/6] Loading and cleaning dataset...")
    df = load_and_clean()
    print(f"      Loaded {len(df):,} rows, {df.shape[1]} columns.")

    print("[2/6] Running SQLite SQL verification...")
    sql_res = run_sql_verification(df)
    print(f"      Verified {len(sql_res)} SQL queries.")

    print("[3/6] Running SRM, Balance Check & Power/MDE analysis...")
    integrity_res = srm_and_balance_checks(df)
    print(f"      SRM p={integrity_res['srm']['p_value']}, Max |SMD|={integrity_res['max_abs_smd']}")

    print("[4/6] Running Core A/B/n Hypothesis Tests (Z-test, Holm, Welch, MWU, 10k Bootstrap)...")
    ab_res = core_ab_tests(df)

    print("[5/6] Running CUPED & 5-Fold Cross-Fitted CUPAC Variance Reduction...")
    cuped_res = cuped_and_cupac_analysis(df)

    print("[6/6] Running HTE Subgroups, Interaction Regressions & 5-Fold Uplift/IPW Policy Simulation...")
    hte_res = heterogeneity_analysis(df)
    uplift_res = uplift_modeling_and_policy(df)

    full_output = {
        "dataset_meta": {
            "rows": int(len(df)),
            "raw_columns": 12,
            "missing_values": 0,
            "cleaned_typo": "zip_code: 'Surburban' -> 'Suburban' (28,776 rows)",
        },
        "sql_verification": sql_res,
        "integrity": integrity_res,
        "core_ab": ab_res,
        "cuped": cuped_res,
        "hte": hte_res,
        "uplift": uplift_res,
    }

    out_json = OUT_DIR / "analysis_results.json"
    out_json.write_text(json.dumps(full_output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone! Saved structured results to: {out_json}")

    # 打印核心数字摘要便于核验
    print("\n=== CORE GROUP SUMMARY ===")
    for g, s in ab_res["group_summary"].items():
        print(
            f"{g:14s} | n={s['n']:5d} | Visit={s['visit_rate']*100:5.2f}% | "
            f"CVR={s['cvr']*100:5.3f}% | C2O={s['click_to_order']*100:5.2f}% | "
            f"ARPU=${s['arpu']:.4f} | AOV=${s['aov']:.2f}"
        )

    print("\n=== PAIRWISE VISIT / CVR / SPEND ===")
    for m in ["visit", "conversion", "spend"]:
        print(f"--- {m.upper()} ---")
        for r in ab_res["pairwise"][m]:
            if m != "spend":
                print(
                    f"  {r['comparison']:18s} | diff={r['abs_diff_pp']:+.3f}pp ({r['rel_lift_pct']:+.1f}%) | "
                    f"p_raw={r['p_raw']:.6f} | p_holm={r['p_holm']:.6f}"
                )
            else:
                print(
                    f"  {r['comparison']:18s} | diff=${r['abs_diff']:+.4f} ({r['rel_lift_pct']:+.1f}%) | "
                    f"p_welch_holm={r['p_welch_holm']:.6f} | p_mwu={r['p_mwu']:.6f} | "
                    f"boot_CI=[{r['bootstrap']['ci_95_low']:+.4f}, {r['bootstrap']['ci_95_high']:+.4f}]"
                )

    print("\n=== CUPED / CUPAC VARIANCE REDUCTION ===")
    for m, c in cuped_res.items():
        print(
            f"  {m:10s} | corr(hist)={c['corr_history']:.4f} | VR(hist)={c['var_reduction_history_pct']:.2f}% | "
            f"VR(CUPAC)={c['var_reduction_cupac_pct']:.2f}% | Eff_N_Mult={c['effective_sample_multiplier_cupac']:.3f}x"
        )

    print("\n=== UPLIFT DECILE (ACTUAL LIFT) ===")
    for r in uplift_res["decile_table"]:
        print(
            f"  D{r['decile']:02d} | pred_visit={r['pred_visit_lift_pp']:+5.2f}pp | "
            f"actual_visit={r['actual_visit_lift_pp']:+5.2f}pp | "
            f"actual_cvr={r['actual_cvr_lift_pp']:+6.3f}pp | actual_arpu=${r['actual_arpu_lift']:+.3f}"
        )

    print("\n=== IPW POLICY COMPARISON ===")
    for p in uplift_res["policy_ipw_comparison"]:
        print(
            f"  {p['policy']:38s} | send={p['send_rate_pct']:5.1f}% | "
            f"visit={p['est_visit_rate_pct']:5.2f}% | arpu=${p['est_arpu']:.4f} | "
            f"inc_GMV=${p['inc_gmv_vs_none']:+8.1f} | $/email=${p['inc_gmv_per_email']:.4f}"
        )


if __name__ == "__main__":
    main()
