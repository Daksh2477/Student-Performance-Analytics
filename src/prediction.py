"""Inference helper module for loading saved models and validating inputs.

Only exposes input schemas matching the actual trained Scikit-learn pipelines
so predictions remain faithful, validated, and free of mismatched features.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR


def load_model_metrics() -> Dict[str, Any]:
    """Load saved evaluation metrics JSON produced by model_training.py."""
    path = MODELS_DIR / "model_metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Model metrics not found at {path}. Run `python -m src.model_training` first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_saved_model(task_id: str):
    """Load a persisted Joblib Scikit-learn Pipeline by task identifier."""
    path = MODELS_DIR / f"{task_id}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")
    return joblib.load(path)


def validate_spf_input(payload: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate user inputs for the Student Performance Factors model."""
    bounds = {
        "Hours_Studied": (0, 60),
        "Attendance": (0, 100),
        "Sleep_Hours": (3, 12),
        "Previous_Scores": (0, 100),
        "Tutoring_Sessions": (0, 15),
        "Physical_Activity": (0, 20),
    }
    for col, (lo, hi) in bounds.items():
        if col not in payload:
            return False, f"Missing required feature: {col}"
        val = payload[col]
        if not isinstance(val, (int, float)) or np.isnan(val):
            return False, f"Feature '{col}' must be numeric."
        if val < lo or val > hi:
            return False, f"Feature '{col}' must be between {lo} and {hi}."
    return True, "OK"


def validate_uci_input(payload: Dict[str, Any], include_prior_grades: bool = False) -> Tuple[bool, str]:
    """Validate user inputs for the UCI Math model."""
    bounds = {
        "age": (14, 24),
        "Medu": (0, 4),
        "Fedu": (0, 4),
        "traveltime": (1, 4),
        "studytime": (1, 4),
        "failures": (0, 4),
        "famrel": (1, 5),
        "freetime": (1, 5),
        "goout": (1, 5),
        "Dalc": (1, 5),
        "Walc": (1, 5),
        "health": (1, 5),
        "absences": (0, 93),
    }
    if include_prior_grades:
        bounds["G1"] = (0, 20)
        bounds["G2"] = (0, 20)

    for col, (lo, hi) in bounds.items():
        if col not in payload:
            return False, f"Missing required feature: {col}"
        val = payload[col]
        if not isinstance(val, (int, float)) or np.isnan(val):
            return False, f"Feature '{col}' must be numeric."
        if val < lo or val > hi:
            return False, f"Feature '{col}' must be between {lo} and {hi}."
    return True, "OK"


def predict_spf_performance(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Predict Exam_Score and Needs-Attention probability using saved SPF models."""
    ok, msg = validate_spf_input(payload)
    if not ok:
        raise ValueError(msg)

    row = pd.DataFrame([payload])
    reg_model = load_saved_model("spf_exam_reg")
    clf_model = load_saved_model("spf_attention_clf")

    score_pred = float(np.clip(reg_model.predict(row)[0], 0.0, 100.0))
    attn_prob = float(clf_model.predict_proba(row)[0][1])
    attn_pred = int(clf_model.predict(row)[0])

    band = (
        "Needs Attention (≤64)" if score_pred <= 64 else
        "Average (65–70)" if score_pred <= 70 else
        "High Performer (>70)"
    )
    return {
        "predicted_exam_score": round(score_pred, 2),
        "performance_band": band,
        "needs_attention_probability": round(attn_prob * 100.0, 1),
        "needs_attention_flag": bool(attn_pred == 1),
        "dataset_note": "Experimental estimate trained on the synthetic CC0 Student Performance Factors dataset — not a guarantee of academic outcomes.",
    }


def predict_uci_math_performance(payload: Dict[str, Any], include_prior_grades: bool = False) -> Dict[str, Any]:
    """Predict UCI Math final grade (0–20) and early pass probability."""
    ok, msg = validate_uci_input(payload, include_prior_grades=include_prior_grades)
    if not ok:
        raise ValueError(msg)

    row = pd.DataFrame([payload])
    reg_id = "uci_math_progress_reg" if include_prior_grades else "uci_math_early_reg"
    reg_model = load_saved_model(reg_id)
    pred_g3 = float(np.clip(reg_model.predict(row)[0], 0.0, 20.0))

    result: Dict[str, Any] = {
        "model_used": reg_id,
        "predicted_g3": round(pred_g3, 2),
        "predicted_pct": round(pred_g3 / 20.0 * 100.0, 1),
        "pass_estimate": "Pass (≥10/20)" if pred_g3 >= 10 else "At Risk / Fail (<10/20)",
        "dataset_note": "Experimental estimate trained on the real-world UCI Student Performance (Math) dataset (n=395) — not a guarantee of academic outcomes.",
    }

    if not include_prior_grades:
        clf_model = load_saved_model("uci_math_early_clf")
        result["pass_probability"] = round(float(clf_model.predict_proba(row)[0][1]) * 100.0, 1)

    return result
