"""Statistical analysis utilities using NumPy, Pandas, and SciPy.

All methods document assumptions and return structured results suitable for
both Jupyter notebooks and the Streamlit dashboard.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def descriptive_summary(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for numeric columns."""
    rows = []
    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        rows.append(
            {
                "Feature": col,
                "Count": int(len(s)),
                "Mean": round(float(s.mean()), 3),
                "Median": round(float(s.median()), 3),
                "Mode": round(mode_val, 3),
                "Std Dev": round(float(s.std(ddof=1)), 3),
                "Variance": round(float(s.var(ddof=1)), 3),
                "Min": round(float(s.min()), 3),
                "P25 (Q1)": round(q1, 3),
                "P75 (Q3)": round(q3, 3),
                "IQR": round(q3 - q1, 3),
                "P90": round(float(s.quantile(0.90)), 3),
                "Max": round(float(s.max()), 3),
                "Skewness": round(float(s.skew()), 3),
                "Kurtosis": round(float(s.kurt()), 3),
            }
        )
    return pd.DataFrame(rows)


def zscore_outliers(series: pd.Series, threshold: float = 3.0) -> Dict[str, object]:
    """Identify outliers using standardized Z-scores (|z| > threshold)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty or s.std(ddof=1) == 0:
        return {"threshold": threshold, "count": 0, "pct": 0.0, "indices": []}
    z = (s - s.mean()) / s.std(ddof=1)
    mask = z.abs() > threshold
    return {
        "threshold": threshold,
        "count": int(mask.sum()),
        "pct": round(100.0 * int(mask.sum()) / len(s), 2),
        "indices": s[mask].index.tolist()[:25],
    }


def normality_check(series: pd.Series, max_n: int = 5000) -> Dict[str, object]:
    """Run Shapiro-Wilk (for n<=5000) or D'Agostino-Pearson normality test."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 8:
        return {"test": "insufficient_n", "stat": np.nan, "p_value": np.nan, "is_normal_05": None}
    if len(s) <= max_n:
        stat, p = stats.shapiro(s)
        test_name = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(s)
        test_name = "D'Agostino-Pearson"
    return {
        "test": test_name,
        "n": int(len(s)),
        "stat": round(float(stat), 4),
        "p_value": float(p),
        "is_normal_05": bool(p >= 0.05),
    }


def correlation_with_target(
    df: pd.DataFrame, target: str, features: List[str] | None = None
) -> pd.DataFrame:
    """Calculate both Pearson and Spearman correlations (with p-values) vs target."""
    if features is None:
        features = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
    rows = []
    for col in features:
        pair = df[[col, target]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 3 or pair[col].nunique() < 2:
            continue
        pr, pp = stats.pearsonr(pair[col], pair[target])
        sr, sp = stats.spearmanr(pair[col], pair[target])
        abs_r = abs(pr)
        strength = (
            "Very Strong" if abs_r >= 0.7 else
            "Strong" if abs_r >= 0.5 else
            "Moderate" if abs_r >= 0.3 else
            "Weak" if abs_r >= 0.1 else
            "Negligible"
        )
        rows.append(
            {
                "Feature": col,
                "Pearson_r": round(float(pr), 4),
                "Pearson_p": float(pp),
                "Spearman_rho": round(float(sr), 4),
                "Spearman_p": float(sp),
                "Strength": strength,
                "Significant_05": bool(pp < 0.05),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.reindex(out["Pearson_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out


def two_group_comparison(
    df: pd.DataFrame, group_col: str, target_col: str, group_a: str, group_b: str
) -> Dict[str, object]:
    """Compare two independent groups using Welch's t-test, Mann-Whitney U, and Cohen's d."""
    a = pd.to_numeric(df.loc[df[group_col] == group_a, target_col], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[df[group_col] == group_b, target_col], errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"Insufficient observations to compare {group_a} vs {group_b}.")

    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")

    # Pooled SD for Cohen's d
    pooled_var = (((len(a) - 1) * a.var(ddof=1)) + ((len(b) - 1) * b.var(ddof=1))) / (len(a) + len(b) - 2)
    cohens_d = (a.mean() - b.mean()) / np.sqrt(pooled_var) if pooled_var > 0 else 0.0

    return {
        "group_col": group_col,
        "target_col": target_col,
        "group_a": group_a,
        "n_a": int(len(a)),
        "mean_a": round(float(a.mean()), 3),
        "median_a": round(float(a.median()), 3),
        "group_b": group_b,
        "n_b": int(len(b)),
        "mean_b": round(float(b.mean()), 3),
        "median_b": round(float(b.median()), 3),
        "diff_mean": round(float(a.mean() - b.mean()), 3),
        "welch_t": round(float(t_stat), 4),
        "welch_p": float(t_p),
        "mann_whitney_u": round(float(u_stat), 2),
        "mann_whitney_p": float(u_p),
        "cohens_d": round(float(cohens_d), 4),
        "significant_05": bool(t_p < 0.05 and u_p < 0.05),
    }


def multi_group_test(df: pd.DataFrame, group_col: str, target_col: str) -> Dict[str, object]:
    """Compare 3+ independent groups using one-way ANOVA and Kruskal-Wallis."""
    groups = []
    labels = []
    group_stats = {}
    for label, sub in df.groupby(group_col, observed=False):
        vals = pd.to_numeric(sub[target_col], errors="coerce").dropna()
        if len(vals) >= 2:
            groups.append(vals.values)
            labels.append(str(label))
            group_stats[str(label)] = {
                "n": int(len(vals)),
                "mean": round(float(vals.mean()), 3),
                "median": round(float(vals.median()), 3),
                "std": round(float(vals.std(ddof=1)), 3),
            }
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 valid groups in '{group_col}'.")

    f_stat, anova_p = stats.f_oneway(*groups)
    kw_stat, kw_p = stats.kruskal(*groups)

    # Eta-squared effect size for ANOVA
    all_vals = np.concatenate(groups)
    grand_mean = all_vals.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = np.sum((all_vals - grand_mean) ** 2)
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

    return {
        "group_col": group_col,
        "target_col": target_col,
        "groups": labels,
        "group_stats": group_stats,
        "anova_f": round(float(f_stat), 4),
        "anova_p": float(anova_p),
        "eta_squared": round(eta_sq, 4),
        "kruskal_h": round(float(kw_stat), 4),
        "kruskal_p": float(kw_p),
        "significant_05": bool(anova_p < 0.05 and kw_p < 0.05),
    }


def paired_subject_test(paired_df: pd.DataFrame, col_a: str = "G3_math", col_b: str = "G3_por") -> Dict[str, object]:
    """Run paired t-test and Wilcoxon signed-rank test on the 382 matched UCI students."""
    pair = paired_df[[col_a, col_b]].apply(pd.to_numeric, errors="coerce").dropna()
    diff = pair[col_b] - pair[col_a]
    t_stat, t_p = stats.ttest_rel(pair[col_a], pair[col_b])
    w_stat, w_p = stats.wilcoxon(pair[col_a], pair[col_b])
    d_z = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
    return {
        "n_paired": int(len(pair)),
        "mean_math": round(float(pair[col_a].mean()), 3),
        "mean_por": round(float(pair[col_b].mean()), 3),
        "mean_diff_por_minus_math": round(float(diff.mean()), 3),
        "median_diff": round(float(diff.median()), 3),
        "paired_t": round(float(t_stat), 4),
        "paired_p": float(t_p),
        "wilcoxon_w": round(float(w_stat), 2),
        "wilcoxon_p": float(w_p),
        "cohens_dz": round(d_z, 4),
        "significant_05": bool(t_p < 0.05 and w_p < 0.05),
    }


def chi_square_independence(df: pd.DataFrame, col_a: str, col_b: str) -> Dict[str, object]:
    """Test independence between two categorical variables using Chi-square + Cramer's V."""
    table = pd.crosstab(df[col_a], df[col_b])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.values.sum()
    min_dim = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
    return {
        "col_a": col_a,
        "col_b": col_b,
        "chi2": round(float(chi2), 4),
        "dof": int(dof),
        "p_value": float(p),
        "cramers_v": round(cramers_v, 4),
        "significant_05": bool(p < 0.05),
    }
