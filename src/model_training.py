"""Scikit-learn model training, cross-validation, evaluation, and persistence.

Key integrity practices enforced:
1. Datasets are modeled separately — never merged.
2. All preprocessing (scaling, encoding, imputation) sits inside a Scikit-learn
   Pipeline/ColumnTransformer fit ONLY on training folds to prevent data leakage.
3. For UCI Math, we explicitly train BOTH:
   - Early-Warning (WITHOUT G1/G2): realistic pre-exam prediction
   - Progress-Aware (WITH G1/G2): shows lift from prior-term grades
4. Every metric stored in models/model_metrics.json comes directly from actual
   test-set evaluation and 5-fold cross-validation.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, RANDOM_STATE
from src.data_processing import load_processed_dataset

# Feature definitions (strictly non-leaky raw/behavioral predictors)
UCI_EARLY_FEATURES_NUM = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
UCI_EARLY_FEATURES_CAT = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]
UCI_PROGRESS_EXTRA_NUM = ["G1", "G2"]

SPF_FEATURES_NUM = [
    "Hours_Studied", "Attendance", "Sleep_Hours",
    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity",
]
SPF_FEATURES_CAT = [
    "Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
    "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Learning_Disabilities",
    "Parental_Education_Level", "Distance_from_Home", "Gender",
]


def _make_preprocessor(num_cols: List[str], cat_cols: List[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for mixed numeric + categorical features."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def _extract_feature_importance(pipeline: Pipeline, num_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    """Extract normalized feature importance or absolute coefficients from a fitted pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    cat_names = list(pre.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(cat_cols))
    feature_names = num_cols + cat_names

    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.abs(coef.ravel() if coef.ndim > 1 else coef)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": raw_imp})
    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    return imp_df


def _train_regression_suite(
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: List[str],
    cat_cols: List[str],
    task_id: str,
) -> Tuple[Dict[str, object], Pipeline, pd.DataFrame, pd.DataFrame]:
    """Train & compare Linear Regression, Decision Tree, and Random Forest regressors."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree Regressor": (
            DecisionTreeRegressor(max_depth=6, min_samples_leaf=8, random_state=RANDOM_STATE),
            False,
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),
            False,
        ),
    }

    results = []
    fitted_models: Dict[str, Pipeline] = {}
    test_preds: Dict[str, np.ndarray] = {}

    for model_name, (estimator, scale) in candidates.items():
        pipe = Pipeline([
            ("preprocessor", _make_preprocessor(num_cols, cat_cols, scale_numeric=scale)),
            ("model", estimator),
        ])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        results.append(
            {
                "Model": model_name,
                "CV_R2_Mean": round(float(cv_r2.mean()), 4),
                "CV_R2_Std": round(float(cv_r2.std()), 4),
                "CV_RMSE_Mean": round(float(cv_rmse.mean()), 4),
                "Test_MAE": round(mae, 4),
                "Test_MSE": round(mse, 4),
                "Test_RMSE": round(rmse, 4),
                "Test_R2": round(r2, 4),
            }
        )
        fitted_models[model_name] = pipe
        test_preds[model_name] = y_pred

    # Pick best model by held-out Test R² (transparently tie-broken by CV R²)
    best_row = max(results, key=lambda r: (r["Test_R2"], r["CV_R2_Mean"]))
    best_name = best_row["Model"]
    best_pipe = fitted_models[best_name]

    imp_df = _extract_feature_importance(best_pipe, num_cols, cat_cols)
    preds_df = pd.DataFrame({"y_true": y_test.values, "y_pred": np.round(test_preds[best_name], 4)})

    summary = {
        "task_id": task_id,
        "task_type": "regression",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "best_model": best_name,
        "metrics": results,
    }
    return summary, best_pipe, imp_df, preds_df


def _train_classification_suite(
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: List[str],
    cat_cols: List[str],
    task_id: str,
    positive_label: str,
    negative_label: str,
) -> Tuple[Dict[str, object], Pipeline, pd.DataFrame]:
    """Train & compare Logistic Regression and Random Forest classifiers."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            True,
        ),
        "Random Forest Classifier": (
            RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=4,
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
            ),
            False,
        ),
    }

    results = []
    fitted_models: Dict[str, Pipeline] = {}
    cms: Dict[str, List[List[int]]] = {}

    for model_name, (estimator, scale) in candidates.items():
        pipe = Pipeline([
            ("preprocessor", _make_preprocessor(num_cols, cat_cols, scale_numeric=scale)),
            ("model", estimator),
        ])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        results.append(
            {
                "Model": model_name,
                "CV_Accuracy_Mean": round(float(cv_acc.mean()), 4),
                "CV_F1_Mean": round(float(cv_f1.mean()), 4),
                "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Test_Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Test_Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            }
        )
        fitted_models[model_name] = pipe
        cms[model_name] = cm.tolist()

    best_row = max(results, key=lambda r: (r["Test_F1"], r["CV_F1_Mean"]))
    best_name = best_row["Model"]
    best_pipe = fitted_models[best_name]
    imp_df = _extract_feature_importance(best_pipe, num_cols, cat_cols)

    summary = {
        "task_id": task_id,
        "task_type": "classification",
        "labels": [negative_label, positive_label],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance_positive_pct": round(100.0 * float(y.mean()), 2),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "best_model": best_name,
        "confusion_matrices": cms,
        "metrics": results,
    }
    return summary, best_pipe, imp_df


def train_and_save_all_models() -> Dict[str, object]:
    """Train all project ML tasks, persist pipelines via Joblib, and save metrics JSON."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    uci_math = load_processed_dataset("uci_math")
    spf = load_processed_dataset("spf")

    registry: Dict[str, object] = {}

    # 1. UCI Math Regression — Early-Warning (NO G1/G2)
    X_u_early = uci_math[UCI_EARLY_FEATURES_NUM + UCI_EARLY_FEATURES_CAT]
    y_u_g3 = uci_math["G3"]
    s1, p1, imp1, pred1 = _train_regression_suite(
        X_u_early, y_u_g3, UCI_EARLY_FEATURES_NUM, UCI_EARLY_FEATURES_CAT, "uci_math_early_reg"
    )
    joblib.dump(p1, MODELS_DIR / "uci_math_early_reg.joblib")
    imp1.to_csv(MODELS_DIR / "uci_math_early_reg_importance.csv", index=False)
    pred1.to_csv(MODELS_DIR / "uci_math_early_reg_test_preds.csv", index=False)
    registry["uci_math_early_reg"] = s1

    # 2. UCI Math Regression — Progress-Aware (WITH G1 & G2)
    num_prog = UCI_EARLY_FEATURES_NUM + UCI_PROGRESS_EXTRA_NUM
    X_u_prog = uci_math[num_prog + UCI_EARLY_FEATURES_CAT]
    s2, p2, imp2, pred2 = _train_regression_suite(
        X_u_prog, y_u_g3, num_prog, UCI_EARLY_FEATURES_CAT, "uci_math_progress_reg"
    )
    joblib.dump(p2, MODELS_DIR / "uci_math_progress_reg.joblib")
    imp2.to_csv(MODELS_DIR / "uci_math_progress_reg_importance.csv", index=False)
    pred2.to_csv(MODELS_DIR / "uci_math_progress_reg_test_preds.csv", index=False)
    registry["uci_math_progress_reg"] = s2

    # 3. UCI Math Classification — Pass (G3 >= 10) vs Fail (G3 < 10), Early-Warning (NO G1/G2)
    y_u_pass = uci_math["pass_binary"]
    s3, p3, imp3 = _train_classification_suite(
        X_u_early, y_u_pass, UCI_EARLY_FEATURES_NUM, UCI_EARLY_FEATURES_CAT,
        "uci_math_early_clf", positive_label="Pass (G3≥10)", negative_label="Fail (G3<10)"
    )
    joblib.dump(p3, MODELS_DIR / "uci_math_early_clf.joblib")
    imp3.to_csv(MODELS_DIR / "uci_math_early_clf_importance.csv", index=False)
    registry["uci_math_early_clf"] = s3

    # 4. SPF Regression — Exam_Score (Synthetic Benchmark)
    X_spf = spf[SPF_FEATURES_NUM + SPF_FEATURES_CAT]
    y_spf = spf["Exam_Score"]
    s4, p4, imp4, pred4 = _train_regression_suite(
        X_spf, y_spf, SPF_FEATURES_NUM, SPF_FEATURES_CAT, "spf_exam_reg"
    )
    joblib.dump(p4, MODELS_DIR / "spf_exam_reg.joblib")
    imp4.to_csv(MODELS_DIR / "spf_exam_reg_importance.csv", index=False)
    pred4.to_csv(MODELS_DIR / "spf_exam_reg_test_preds.csv", index=False)
    registry["spf_exam_reg"] = s4

    # 5. SPF Classification — Needs Attention (Exam_Score <= 64) vs On Track (> 64)
    y_spf_attn = spf["needs_attention"]
    s5, p5, imp5 = _train_classification_suite(
        X_spf, y_spf_attn, SPF_FEATURES_NUM, SPF_FEATURES_CAT,
        "spf_attention_clf", positive_label="Needs Attention (≤64)", negative_label="On Track (>64)"
    )
    joblib.dump(p5, MODELS_DIR / "spf_attention_clf.joblib")
    imp5.to_csv(MODELS_DIR / "spf_attention_clf_importance.csv", index=False)
    registry["spf_attention_clf"] = s5

    # Save exact feature metadata for input validation in prediction UI
    metrics_path = MODELS_DIR / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    return registry


if __name__ == "__main__":
    reg = train_and_save_all_models()
    for tid, info in reg.items():
        print(f"\n=== {tid} ({info['task_type']}) | Best: {info['best_model']} ===")
        print(pd.DataFrame(info["metrics"]).to_string(index=False))
