# Methodology

## 1. Guiding Principles
- **Real-world first:** Primary analysis relies on the peer-reviewed **UCI Student Performance Dataset (ID 320, CC BY 4.0)**.
- **Transparent synthetic supplement:** Continuous attendance %, weekly study hours, sleep duration, and physical activity are analyzed using the **Student Performance Factors** benchmark (**CC0 Public Domain**), explicitly labeled as **synthetic** throughout code, notebooks, docs, and dashboard UI.
- **No invalid merging:** The two datasets originate from different populations and are **never concatenated or joined**. Only the 382 students present in *both* UCI Math and Portuguese are paired via the official 13-key merge script (`student-merge.R`).
- **Reproducibility:** Every file path is resolved dynamically from `src/config.py` (`Path(__file__).resolve().parent.parent`). Random seeds are fixed (`RANDOM_STATE = 42`).

## 2. Analytical Pipeline

```mermaid
flowchart LR
    A["Raw Public Data<br/>(data/raw/)"] --> B["Data Audit & Validation<br/>(01_data_understanding)"]
    B --> C["Cleaning & Audit Flags<br/>(02_data_cleaning)"]
    C --> D["Feature Engineering<br/>(05_feature_engineering)"]
    D --> E["Processed CSVs<br/>(data/processed/)"]
    E --> F["EDA & Visuals<br/>(03_exploratory_analysis)"]
    E --> G["Statistical Tests<br/>(04_statistical_analysis)"]
    E --> H["Leakage-Free ML Pipelines<br/>(06_machine_learning)"]
    H --> I["Saved Models & Metrics<br/>(models/)"]
    E --> J["Streamlit Dashboard<br/>(app.py)"]
    I --> J
```

## 3. Data Cleaning Decisions
| Dataset | Issue Found | Handling | Rationale |
| :--- | :--- | :--- | :--- |
| UCI Math & Portuguese | 0 nulls, 0 duplicates | Retained all 395 & 649 rows | Clean source records |
| UCI Math & Portuguese | `G3 = 0` (38 Math, 15 Por) | Retained as valid zeros | Legitimate recorded outcomes in Portuguese secondary schools |
| UCI Math & Portuguese | High `absences` outliers (IQR) | Flagged & retained | Extreme absences reflect genuine disengagement vital for risk modeling |
| SPF (Synthetic) | 235 categorical nulls (~1%–1.4% each) | Mode imputation + `had_missing_imputed` flag | Minimal missingness across 3 categorical columns |
| SPF (Synthetic) | Row 1525 `Exam_Score = 101` | Preserved in `exam_score_raw`, flagged `score_was_capped=1`, capped to `100` | Exceeds valid 0–100 percentage scale |

## 4. Statistical Testing Strategy
Because academic grades and absence counts deviate from normality (verified via Shapiro-Wilk / D'Agostino-Pearson tests), we pair every parametric test with a non-parametric counterpart:
- **Linear & monotonic correlation:** Pearson `r` + Spearman `ρ` (two-tailed p-values)
- **Two independent groups:** Welch's t-test + Mann-Whitney U + Cohen's `d`
- **3+ independent groups:** One-way ANOVA + Kruskal-Wallis + `η²`
- **Paired subject comparison (382 UCI students):** Paired t-test + Wilcoxon signed-rank + Cohen's `dz`
- **Categorical independence:** Chi-square test + Cramér's `V`

## 5. Leakage-Free Machine Learning Design
- Train/test split: **80% train / 20% held-out test** (`random_state=42`; stratified for classification).
- Cross-validation: **5-fold KFold** (regression) / **5-fold StratifiedKFold** (classification) on training split only.
- Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) lives inside a Scikit-learn `Pipeline` + `ColumnTransformer` so no test-set statistics leak into training.
- **Early-Warning vs. Progress-Aware split (UCI Math):** Prior-term grades (`G1`, `G2`) are excluded from the Early-Warning models (`uci_math_early_reg`, `uci_math_early_clf`) so behavioral predictive signal is measured honestly without grade leakage.
- Models evaluated:
  - Regression: `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor` (MAE, MSE, RMSE, R²)
  - Classification: `LogisticRegression` (`class_weight="balanced"`), `RandomForestClassifier` (`class_weight="balanced"`) (Accuracy, Precision, Recall, F1, Confusion Matrix)
