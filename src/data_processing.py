"""Data loading, validation, cleaning, and feature engineering utilities.

Datasets are kept strictly separate because they originate from different
populations and collection methods:
- UCI Student Performance (Math & Portuguese): Real-world (CC BY 4.0)
- Student Performance Factors (SPF): Synthetic benchmark (CC0 Public Domain)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    SPF_PROCESSED,
    SPF_RAW,
    STUDY_TIME_LABELS,
    TRAVEL_TIME_LABELS,
    UCI_MATH_PROCESSED,
    UCI_MATH_RAW,
    UCI_MERGE_KEYS,
    UCI_PAIRED_PROCESSED,
    UCI_POR_PROCESSED,
    UCI_POR_RAW,
)


def _validate_non_empty(df: pd.DataFrame, name: str) -> None:
    """Raise a clear error if a loaded dataset is empty."""
    if df is None or df.empty:
        raise ValueError(f"Dataset '{name}' is empty or could not be loaded.")


def load_uci_raw(subject: str = "math", path: Path | None = None) -> pd.DataFrame:
    """Load raw UCI Student Performance dataset (Math or Portuguese)."""
    subject_key = subject.lower().strip()
    if path is None:
        if subject_key in {"math", "mat", "mathematics"}:
            path = UCI_MATH_RAW
        elif subject_key in {"por", "portuguese"}:
            path = UCI_POR_RAW
        else:
            raise ValueError(f"Unsupported subject '{subject}'. Use 'math' or 'portuguese'.")
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")
    df = pd.read_csv(path, sep=";")
    _validate_non_empty(df, f"UCI {subject_key}")
    return df


def load_spf_raw(path: Path | None = None) -> pd.DataFrame:
    """Load raw Student Performance Factors CSV (synthetic benchmark dataset)."""
    path = SPF_RAW if path is None else path
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")
    df = pd.read_csv(path)
    _validate_non_empty(df, "Student Performance Factors")
    return df


def audit_dataframe(df: pd.DataFrame, name: str = "Dataset") -> Dict[str, object]:
    """Generate a compact data quality audit dictionary."""
    null_counts = df.isnull().sum()
    null_cols = {k: int(v) for k, v in null_counts.items() if v > 0}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": numeric_cols,
        "categorical_columns": cat_cols,
        "total_nulls": int(null_counts.sum()),
        "nulls_by_column": null_cols,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def detect_outliers_iqr(series: pd.Series, factor: float = 1.5) -> Dict[str, object]:
    """Detect outliers in a numeric Series using Tukey's IQR rule."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"q1": np.nan, "q3": np.nan, "iqr": np.nan, "lower": np.nan, "upper": np.nan, "count": 0, "pct": 0.0}
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    mask = (clean < lower) | (clean > upper)
    count = int(mask.sum())
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "count": count,
        "pct": round(100.0 * count / len(clean), 2),
    }


def clean_uci_dataset(df: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Clean a raw UCI Student Performance DataFrame without distorting facts."""
    _validate_non_empty(df, f"UCI {subject}")
    cleaned = df.copy()

    # Standardize string columns
    for col in cleaned.select_dtypes(exclude=[np.number]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Remove exact duplicates if any exist
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Validate numeric ranges
    for g_col in ["G1", "G2", "G3"]:
        if g_col in cleaned.columns:
            cleaned[g_col] = pd.to_numeric(cleaned[g_col], errors="coerce").clip(0, 20)
    if "absences" in cleaned.columns:
        cleaned["absences"] = pd.to_numeric(cleaned["absences"], errors="coerce").clip(0, 93)

    # Add subject label (clearly identifying the cohort)
    cleaned["subject"] = "Mathematics" if subject.lower().startswith("m") else "Portuguese"
    return cleaned


def engineer_uci_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create documented, domain-supported derived features for UCI 320.

    Note: Features derived from G1/G2 are marked clearly so ML pipelines can
    exclude them in the early-warning (pre-exam) prediction scenario.
    """
    feat = df.copy()

    # Normalized percentage representation of final grade (0-20 -> 0-100%)
    feat["score_pct"] = (feat["G3"] / 20.0 * 100.0).round(2)

    # Pass/Fail under Portuguese secondary school threshold (G3 >= 10 passes)
    feat["pass_status"] = np.where(feat["G3"] >= 10, "Pass", "Fail")
    feat["pass_binary"] = (feat["G3"] >= 10).astype(int)

    # Descriptive grade bands on 0-20 scale
    feat["grade_category"] = pd.cut(
        feat["G3"],
        bins=[-0.1, 9, 11, 13, 15, 20],
        labels=["Fail (0–9)", "Sufficient (10–11)", "Satisfactory (12–13)", "Good (14–15)", "Excellent (16–20)"],
    ).astype(str)

    # Readable ordinal labels
    feat["study_time_label"] = feat["studytime"].map(STUDY_TIME_LABELS)
    feat["travel_time_label"] = feat["traveltime"].map(TRAVEL_TIME_LABELS)

    # Attendance proxy derived from absences (UCI reports absence counts, not %)
    feat["absence_category"] = pd.cut(
        feat["absences"],
        bins=[-0.1, 0, 5, 10, 100],
        labels=["Zero (0)", "Low (1–5)", "Moderate (6–10)", "High (>10)"],
    ).astype(str)

    # Combined alcohol index (weighted 5 workdays + 2 weekend days normalized to 1-5 scale)
    feat["total_alcohol_index"] = ((5 * feat["Dalc"] + 2 * feat["Walc"]) / 7.0).round(2)

    # Average parental education level (0-4)
    feat["parent_edu_avg"] = ((feat["Medu"] + feat["Fedu"]) / 2.0).round(2)

    # Support count (0 to 3 indicators: school support, family support, paid tutoring)
    feat["support_count"] = (
        (feat["schoolsup"] == "yes").astype(int)
        + (feat["famsup"] == "yes").astype(int)
        + (feat["paid"] == "yes").astype(int)
    )

    # Grade progression features (STRICTLY post-period; do NOT use in pre-exam ML!)
    feat["avg_prior_grade"] = ((feat["G1"] + feat["G2"]) / 2.0).round(2)
    feat["grade_trend"] = feat["G2"] - feat["G1"]

    # Approximate study efficiency (final score points per studytime bracket level)
    feat["score_per_study_level"] = (feat["G3"] / feat["studytime"]).round(2)

    # Simple interpretable academic risk indicator (pre-exam behavioral rule)
    risk_score = (
        (feat["failures"] >= 1).astype(int)
        + (feat["absences"] > 10).astype(int)
        + (feat["studytime"] == 1).astype(int)
        + (feat["goout"] >= 4).astype(int)
    )
    feat["risk_flag_count"] = risk_score
    feat["academic_risk"] = np.select(
        [risk_score >= 3, risk_score == 2, risk_score <= 1],
        ["High Risk", "Moderate Risk", "Low Risk"],
        default="Low Risk",
    )

    return feat


def merge_uci_paired_students(math_df: pd.DataFrame, por_df: pd.DataFrame) -> pd.DataFrame:
    """Create the official 382-student paired dataset using UCI's student-merge.R keys."""
    paired = pd.merge(
        math_df,
        por_df,
        on=UCI_MERGE_KEYS,
        suffixes=("_math", "_por"),
        how="inner",
    )
    paired["grade_diff_por_minus_math"] = paired["G3_por"] - paired["G3_math"]
    paired["avg_both_subjects"] = ((paired["G3_math"] + paired["G3_por"]) / 2.0).round(2)
    paired["absences_diff_math_minus_por"] = paired["absences_math"] - paired["absences_por"]
    return paired


def clean_spf_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean raw Student Performance Factors CSV and return (clean_df, report)."""
    _validate_non_empty(df, "Student Performance Factors")
    cleaned = df.copy()
    report: Dict[str, object] = {
        "rows_before": int(len(cleaned)),
        "duplicates_removed": 0,
        "imputed_counts": {},
        "exam_scores_capped": 0,
    }

    # Standardize text columns while keeping genuine NaNs intact first
    cat_cols = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in cat_cols:
        cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())

    # Remove exact duplicates
    dup_count = int(cleaned.duplicated().sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = dup_count

    # Track rows that had any missing value imputed
    cleaned["had_missing_imputed"] = cleaned.isna().any(axis=1).astype(int)

    # Mode imputation for categorical missing values (Teacher_Quality, Parental_Education_Level, Distance_from_Home)
    imputed_counts: Dict[str, int] = {}
    for col in cat_cols:
        n_miss = int(cleaned[col].isna().sum())
        if n_miss > 0:
            mode_val = cleaned[col].mode(dropna=True)[0]
            cleaned[col] = cleaned[col].fillna(mode_val)
            imputed_counts[col] = n_miss
    report["imputed_counts"] = imputed_counts

    # Preserve raw Exam_Score for transparency, cap invalid values > 100 or < 0
    cleaned["exam_score_raw"] = cleaned["Exam_Score"]
    invalid_mask = (cleaned["Exam_Score"] > 100) | (cleaned["Exam_Score"] < 0)
    report["exam_scores_capped"] = int(invalid_mask.sum())
    cleaned["score_was_capped"] = invalid_mask.astype(int)
    cleaned["Exam_Score"] = cleaned["Exam_Score"].clip(0, 100)

    report["rows_after"] = int(len(cleaned))
    report["total_nulls_after"] = int(cleaned.isna().sum().sum())
    return cleaned, report


def engineer_spf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create documented, domain-supported derived features for SPF dataset."""
    feat = df.copy()

    # Category bins for readable EDA & dashboards
    feat["attendance_category"] = pd.cut(
        feat["Attendance"],
        bins=[0, 70, 80, 90, 100],
        labels=["Low (≤70%)", "Moderate (71–80%)", "Good (81–90%)", "Excellent (91–100%)"],
        include_lowest=True,
    ).astype(str)

    feat["study_hours_category"] = pd.cut(
        feat["Hours_Studied"],
        bins=[0, 12, 20, 28, 60],
        labels=["Low (≤12h)", "Moderate (13–20h)", "High (21–28h)", "Very High (>28h)"],
        include_lowest=True,
    ).astype(str)

    feat["sleep_category"] = pd.cut(
        feat["Sleep_Hours"],
        bins=[0, 5, 7, 8, 12],
        labels=["Short (≤5h)", "Moderate (6–7h)", "Recommended (8h)", "Long (>8h)"],
        include_lowest=True,
    ).astype(str)

    # Derived score progression & study efficiency indicators
    feat["score_change"] = feat["Exam_Score"] - feat["Previous_Scores"]
    feat["study_efficiency"] = (feat["Exam_Score"] / feat["Hours_Studied"].replace(0, np.nan)).round(2)

    # Performance bands (based on actual score distribution around mean ~67.2, std ~3.9)
    feat["performance_band"] = pd.cut(
        feat["Exam_Score"],
        bins=[0, 64, 70, 100],
        labels=["Needs Attention (≤64)", "Average (65–70)", "High Performer (>70)"],
        include_lowest=True,
    ).astype(str)

    # Binary target for early academic attention classification (<= 64 vs > 64)
    feat["needs_attention"] = (feat["Exam_Score"] <= 64).astype(int)

    # Interpretable risk indicator (uses behavioral/attendance inputs, NOT Exam_Score)
    risk_score = (
        (feat["Attendance"] < 75).astype(int)
        + (feat["Hours_Studied"] < 15).astype(int)
        + (feat["Previous_Scores"] < 65).astype(int)
        + (feat["Motivation_Level"] == "Low").astype(int)
    )
    feat["risk_flag_count"] = risk_score
    feat["academic_risk"] = np.select(
        [risk_score >= 3, risk_score == 2, risk_score <= 1],
        ["High Risk", "Moderate Risk", "Low Risk"],
        default="Low Risk",
    )

    return feat


def build_all_processed_datasets(save: bool = True) -> Dict[str, pd.DataFrame]:
    """Run the full raw -> clean -> feature-engineered pipeline for all datasets."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    uci_math = engineer_uci_features(clean_uci_dataset(load_uci_raw("math"), "math"))
    uci_por = engineer_uci_features(clean_uci_dataset(load_uci_raw("portuguese"), "portuguese"))
    uci_paired = merge_uci_paired_students(uci_math, uci_por)

    spf_cleaned, _ = clean_spf_dataset(load_spf_raw())
    spf = engineer_spf_features(spf_cleaned)

    if save:
        uci_math.to_csv(UCI_MATH_PROCESSED, index=False)
        uci_por.to_csv(UCI_POR_PROCESSED, index=False)
        uci_paired.to_csv(UCI_PAIRED_PROCESSED, index=False)
        spf.to_csv(SPF_PROCESSED, index=False)

    return {
        "uci_math": uci_math,
        "uci_por": uci_por,
        "uci_paired": uci_paired,
        "spf": spf,
    }


def load_processed_dataset(key: str) -> pd.DataFrame:
    """Load a processed dataset by key ('uci_math', 'uci_por', 'uci_paired', 'spf')."""
    mapping = {
        "uci_math": UCI_MATH_PROCESSED,
        "uci_por": UCI_POR_PROCESSED,
        "uci_paired": UCI_PAIRED_PROCESSED,
        "spf": SPF_PROCESSED,
    }
    if key not in mapping:
        raise ValueError(f"Unknown dataset key '{key}'. Expected one of {list(mapping.keys())}.")
    path = mapping[key]
    if not path.exists():
        raise FileNotFoundError(
            f"Processed file not found: {path}. Run `python -m src.data_processing` first."
        )
    df = pd.read_csv(path)
    _validate_non_empty(df, key)
    return df


if __name__ == "__main__":
    datasets = build_all_processed_datasets(save=True)
    for k, df in datasets.items():
        print(f"Saved {k}: shape={df.shape}, nulls={df.isna().sum().sum()}")
