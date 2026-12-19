# Student Learning & Interview Preparation Guide

This guide explains the **Data Science concepts, math, code patterns, and interview questions** actually implemented in **Student Performance Analytics** — so you (Daksh Parmar) can confidently walk through and defend every module.

---

## 1. Data Understanding & Cleaning (`src/data_processing.py`, Notebooks `01`–`02`)
- **Why inspect before cleaning?** Silent errors destroy models. Checking shapes, dtypes, nulls, duplicates, and value ranges caught two real issues: a tampered GitHub mirror (rejected!) and `Exam_Score = 101` in the clean CC0 dataset (preserved in `exam_score_raw` and capped at 100).
- **Tukey's IQR Rule:**
  - $IQR = Q_3 - Q_1$
  - Outliers lie below $Q_1 - 1.5 \times IQR$ or above $Q_3 + 1.5 \times IQR$.
  - **Key insight:** Not every outlier is an error! Extreme school absences (e.g. 75 in Math) are real disengagement signals — keeping them preserves predictive signal for academic risk.
- **Mode Imputation:** Used for the 3 categorical columns in SPF (~1%–1.4% missing). We also added `had_missing_imputed` so the transformation stays auditable.

### Interview Questions to Prepare
1. *Why didn't you delete the 38 students with `G3 = 0` in UCI Math?*
2. *When would you drop an outlier vs. cap it vs. keep it?*
3. *Why shouldn't you merge two Kaggle/UCI student datasets just because both have student grades?*

---

## 2. Exploratory Data Analysis & Visualization (`src/visualization.py`, Notebook `03`)
- **Histograms + KDE + Mean/Median lines:** Reveal skewness immediately. When mean < median, the distribution is left-skewed (pulled down by low/zero grades).
- **Boxplots with overlaid means:** Compare distributions across groups cleanly (median, IQR, whiskers, outliers, plus mean diamond to spot skew!).
- **Masked correlation heatmap:** Removes redundant upper triangle so readers scan relationships faster.
- **Colorblind-friendly palette:** Deep Slate Blue, Teal, Warm Amber, Coral Red — consistent across notebooks and Streamlit.

### Interview Questions to Prepare
1. *Why compare Math and Portuguese using the 382 paired students rather than blindly comparing all 395 vs 649 rows?*
2. *What is the difference between correlation and causation? Give an example from this dataset.*

---

## 3. Statistical Analysis & Hypothesis Testing (`src/analysis.py`, Notebook `04`)
- **Normality testing:** Shapiro-Wilk ($n \le 5000$) / D'Agostino-Pearson ($n > 5000$). Non-normal distributions justify pairing parametric tests with non-parametric equivalents!
- **Pearson $r$ vs. Spearman $\rho$:** Pearson measures linear association; Spearman measures monotonic rank association (robust to outliers and skewness).
- **Welch's t-test vs. Mann-Whitney U:** Compare two independent group means / distributions without assuming equal variance (`equal_var=False`). **Cohen's $d$** reports *effect size* (practical importance, not just p-value!).
- **Paired t-test vs. Wilcoxon signed-rank:** Used for the 382 students who took *both* Math and Portuguese because observations are dependent (same student!).
- **ANOVA ($F$, $\eta^2$) vs. Kruskal-Wallis ($H$):** Compare 3 or more independent groups.
- **Chi-square + Cramér's $V$:** Test independence between two categorical variables (`higher` × `pass_status`).

### Interview Questions to Prepare
1. *Why can a tiny p-value happen even with a weak effect size on 6,607 rows?*
2. *Why did you report Cohen's $d$ and $\eta^2$ alongside p-values?*
3. *When do you choose a paired t-test instead of an independent t-test?*

---

## 4. Feature Engineering (`src/data_processing.py`, Notebook `05`)
- **Readable categories:** `study_time_label`, `absence_category`, `attendance_category`, `sleep_category`.
- **Composite indicators:** `total_alcohol_index = (5 * Dalc + 2 * Walc) / 7`, `parent_edu_avg`, `support_count`.
- **Academic risk tier:** Rule-based pre-exam indicator combining failures, absences, low study time, and going out (UCI) — **never uses `G3`**, preventing circular logic!
- **Post-period features marked clearly:** `avg_prior_grade`, `grade_trend`, `score_change`, `study_efficiency` are strictly excluded from early-warning ML models.

---

## 5. Machine Learning & Leakage Prevention (`src/model_training.py`, Notebook `06`)
- **Data Leakage Prevention:** Every `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` is wrapped inside a Scikit-learn `Pipeline` + `ColumnTransformer`. During 5-fold cross-validation, preprocessing is fit **only on the 4 training folds** and applied to the validation fold!
- **Why two UCI Math regression models?**
  - *Early-Warning (no `G1`/`G2`)* shows how well behavioral/demographic factors alone predict final grade.
  - *Progress-Aware (with `G1`/`G2`)* shows how strongly prior period grades boost $R^2$ — separating the two prevents misleading claims!
- **Metrics explained:**
  - **MAE:** Average absolute error in native grade units (easy to interpret!).
  - **MSE / RMSE:** Penalize large errors more heavily than MAE; RMSE is back in native units.
  - **$R^2$:** Fraction of target variance explained (0 = predicting the mean; negative = worse than predicting the mean!).
  - **Precision / Recall / F1:** Essential for imbalanced classes (using `class_weight="balanced"`). A confusion matrix reveals false negatives (at-risk students we missed!).

### Interview Questions to Prepare
1. *Explain exactly how you prevented data leakage in `src/model_training.py`.*
2. *Why is `R²` much lower without `G1` and `G2`, and why did you still include that model?*
3. *Why use `StratifiedKFold` for classification and regular `KFold` for regression?*
4. *Why are Linear Regression predictions scaled with `StandardScaler` while Random Forest doesn't require scaling?*
5. *How does `joblib` save and load your entire preprocessing + model pipeline safely?*

---

## 6. Streamlit Dashboard (`app.py`)
- Uses `@st.cache_data` for fast dataset & metrics loading without re-reading disk on every widget click.
- Separates UI presentation from analytical logic (`src/`).
- Exposes **only** the actual features required by each saved model inside the Performance Predictor form, validated via `src/prediction.py`.
- Displays clear **Real-World** vs **Synthetic Benchmark** provenance badges on every analytical view.
