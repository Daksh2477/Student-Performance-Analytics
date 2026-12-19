"""Reusable Matplotlib and Seaborn visualization helpers.

All functions return a Matplotlib Figure object so they can be used identically
in Jupyter notebooks, saved to assets/figures/, and rendered in Streamlit.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PALETTE

# Clean global styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFCFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.family": "sans-serif",
    }
)


def plot_distribution(
    series: pd.Series,
    title: str,
    xlabel: str,
    color: str | None = None,
    bins: int = 20,
    caption: str = "",
) -> plt.Figure:
    """Plot histogram + KDE with mean and median vertical markers."""
    color = color or PALETTE["primary"]
    s = pd.to_numeric(series, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.histplot(s, bins=bins, kde=True, color=color, alpha=0.65, edgecolor="white", ax=ax)
    mean_val = float(s.mean())
    median_val = float(s.median())
    ax.axvline(mean_val, color=PALETTE["danger"], linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color=PALETTE["accent"], linestyle="-.", linewidth=2, label=f"Median: {median_val:.2f}")
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of Students")
    ax.legend(frameon=True, facecolor="white")
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_scatter_trend(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    hue: str | None = None,
    color: str | None = None,
    caption: str = "",
) -> plt.Figure:
    """Plot scatter plot with linear trend line (and optional hue)."""
    color = color or PALETTE["primary"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    if hue and hue in df.columns:
        sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.55, s=36, ax=ax, palette="Set2")
        sns.regplot(data=df, x=x, y=y, scatter=False, color=PALETTE["dark"], line_kws={"linewidth": 2, "linestyle": "--"}, ax=ax)
    else:
        sns.regplot(
            data=df,
            x=x,
            y=y,
            scatter_kws={"alpha": 0.45, "s": 32, "color": color, "edgecolors": "none"},
            line_kws={"color": PALETTE["danger"], "linewidth": 2.2},
            ax=ax,
        )
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_grouped_box(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    order: List[str] | None = None,
    palette: str = "Blues",
    caption: str = "",
) -> plt.Figure:
    """Plot boxplot with overlaid group means."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    sns.boxplot(
        data=df,
        x=x,
        y=y,
        hue=x,
        order=order,
        palette=palette,
        legend=False,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": PALETTE["danger"], "markeredgecolor": "white", "markersize": 7},
        ax=ax,
    )
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: List[str],
    title: str,
    method: str = "pearson",
    caption: str = "",
) -> plt.Figure:
    """Plot masked lower-triangle correlation heatmap."""
    corr = df[columns].apply(pd.to_numeric, errors="coerce").corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig_size = max(7.2, min(11.5, 0.72 * len(columns)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": f"{method.title()} Correlation"},
        ax=ax,
    )
    ax.set_title(title, pad=14, color=PALETTE["dark"])
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_bar_counts(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str = "Number of Students",
    order: List[str] | None = None,
    color: str | None = None,
    caption: str = "",
) -> plt.Figure:
    """Plot clean count bar chart with value annotations."""
    color = color or PALETTE["secondary"]
    counts = series.value_counts()
    if order:
        counts = counts.reindex([o for o in order if o in counts.index])
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color=color, edgecolor="white", alpha=0.9)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts.values) * 0.015, f"{int(val)}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=PALETTE["dark"])
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_ylim(0, max(counts.values) * 1.15 if len(counts) else 1)
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_subject_comparison(paired_df: pd.DataFrame) -> plt.Figure:
    """Compare Mathematics vs Portuguese final grades for the 382 paired students."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    # Overlapping histograms
    sns.histplot(paired_df["G3_math"], bins=18, color=PALETTE["math"], alpha=0.55, label=f"Math (mean {paired_df['G3_math'].mean():.2f})", kde=True, ax=axes[0])
    sns.histplot(paired_df["G3_por"], bins=18, color=PALETTE["portuguese"], alpha=0.55, label=f"Portuguese (mean {paired_df['G3_por'].mean():.2f})", kde=True, ax=axes[0])
    axes[0].axvline(10, color=PALETTE["danger"], linestyle="--", linewidth=1.6, label="Pass threshold (10/20)")
    axes[0].set_title("Grade Distribution (382 Paired Students)")
    axes[0].set_xlabel("Final Grade G3 (0–20)")
    axes[0].set_ylabel("Number of Students")
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.8)

    # Scatter Math vs Portuguese
    axes[1].scatter(paired_df["G3_math"], paired_df["G3_por"], alpha=0.45, color=PALETTE["primary"], s=28)
    axes[1].plot([0, 20], [0, 20], color=PALETTE["danger"], linestyle="--", linewidth=1.6, label="Equal score (y = x)")
    axes[1].set_title("Math vs. Portuguese Score per Student")
    axes[1].set_xlabel("Math Final Grade (G3)")
    axes[1].set_ylabel("Portuguese Final Grade (G3)")
    axes[1].set_xlim(-0.5, 20.5)
    axes[1].set_ylim(-0.5, 20.5)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.8)

    fig.text(0.01, -0.02, "Source: UCI Student Performance Dataset (Real-world, CC BY 4.0) — 382 students matched via official student-merge.R keys.", fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    unit_label: str = "Score",
    caption: str = "",
) -> plt.Figure:
    """Plot Actual vs Predicted scatter with 45-degree reference line and residuals histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_true - y_pred

    axes[0].scatter(y_true, y_pred, alpha=0.5, color=PALETTE["primary"], edgecolors="none", s=32)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    axes[0].plot([mn, mx], [mn, mx], color=PALETTE["danger"], linestyle="--", linewidth=2, label="Perfect Prediction")
    axes[0].set_title(f"{title}: Actual vs Predicted")
    axes[0].set_xlabel(f"Actual {unit_label}")
    axes[0].set_ylabel(f"Predicted {unit_label}")
    axes[0].legend(frameon=True, facecolor="white")

    sns.histplot(residuals, bins=22, kde=True, color=PALETTE["secondary"], alpha=0.65, ax=axes[1])
    axes[1].axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=2)
    axes[1].set_title(f"{title}: Residual Distribution")
    axes[1].set_xlabel(f"Residual (Actual − Predicted {unit_label})")
    axes[1].set_ylabel("Count")

    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_feature_importance(imp_df: pd.DataFrame, title: str, top_n: int = 12, caption: str = "") -> plt.Figure:
    """Plot horizontal bar chart of top feature importances."""
    top = imp_df.head(top_n).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, max(4.2, 0.36 * len(top) + 1.2)))
    ax.barh(top["Feature"], top["Importance"], color=PALETTE["primary"], alpha=0.88, edgecolor="white")
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel("Relative Importance / |Coefficient|")
    ax.set_ylabel("")
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=8.5, color=PALETTE["neutral"], style="italic")
    fig.tight_layout()
    return fig


def plot_confusion_matrix_fig(cm: np.ndarray, labels: List[str], title: str) -> plt.Figure:
    """Plot annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics_df: pd.DataFrame, metric_col: str, title: str, higher_is_better: bool = True) -> plt.Figure:
    """Bar chart comparing candidate ML models on a selected metric."""
    ordered = metrics_df.sort_values(metric_col, ascending=not higher_is_better)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    colors = [PALETTE["secondary"] if i == 0 else PALETTE["primary"] for i in range(len(ordered))]
    bars = ax.bar(ordered["Model"], ordered[metric_col], color=colors, edgecolor="white", alpha=0.92)
    for bar, val in zip(bars, ordered[metric_col]):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_title(title, pad=12, color=PALETTE["dark"])
    ax.set_ylabel(metric_col)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.tight_layout()
    return fig
