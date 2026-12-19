# Analytical Findings Summary

All statistics below are reproduced directly from executed notebooks (`01`–`06`) and saved model outputs (`models/model_metrics.json`). **Correlation does not imply causation.**

---

## 1. Real-World Dataset: UCI Student Performance (ID 320, CC BY 4.0)

### Cohort Overview
- **Mathematics (`student-mat.csv`, n = 395):** Mean `G3 = 10.42/20` (median `11.00`, SD `4.58`), failure rate (`G3 < 10`) = **`32.9%`**, mean absences = `5.71` (max `75`).
- **Portuguese (`student-por.csv`, n = 649):** Mean `G3 = 11.91/20` (median `12.00`, SD `3.23`), failure rate (`G3 < 10`) = **`15.4%`**, mean absences = `3.66` (max `32`).

### Subject-Wise Comparison (382 Paired Students)
- Among students enrolled in both subjects (`student-merge.R` official 13-key join):
  - **Math mean:** `10.39 / 20`
  - **Portuguese mean:** `12.52 / 20`
  - **Mean gap (Por − Math):** **`+2.13` points** (`paired t = -9.98`, `p = 5.56e-21`, Wilcoxon `p = 8.68e-21`, Cohen's `dz = 0.51`).
- **Takeaway:** Mathematics is consistently more challenging for the same students and shows more than double the failure rate of Portuguese.

### Behavioral & Demographic Associations with Math `G3`
| Factor | Pearson `r` | Pearson `p` | Spearman `ρ` | Spearman `p` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Past `failures` | `-0.360` | `1.47e-13` | `-0.361` | `1.28e-13` | Moderate negative (strongest behavioral factor) |
| Mother's education (`Medu`) | `+0.217` | `1.34e-05` | `+0.225` | `6.29e-06` | Weak positive |
| `age` | `-0.162` | `1.27e-03` | `-0.173` | `5.35e-04` | Weak negative (older students often had past retentions) |
| Father's education (`Fedu`) | `+0.153` | `2.38e-03` | `+0.170` | `6.90e-04` | Weak positive |
| Going out (`goout`) | `-0.133` | `8.23e-03` | `-0.166` | `9.19e-04` | Weak negative |
| `traveltime` | `-0.117` | `0.020` | `-0.121` | `0.017` | Weak negative |
| Weekly `studytime` | `+0.098` | `0.052` | `+0.105` | `0.037` | Negligible/borderline linear; weak rank-order |
| Raw `absences` | `+0.034` | `0.497` | `+0.018` | `0.725` | Non-significant linearly (38 zero-grade rows also record 0 absences) |

### Key Group Tests (UCI Math)
- **Higher education goal (`higher`):** Students aiming for higher education average **`10.61`** vs. **`6.80`** (`+3.81` pts, Welch `p = 0.0024`, Mann-Whitney `p = 0.00062`, Cohen's **`d = 0.84`**, large effect). Chi-square with `pass_status`: `χ² = 8.35`, `p = 0.0039`, Cramér's `V = 0.145`.
- **Home internet access (`internet`):** `yes` averages **`10.62`** vs. `no` **`9.41`** (`+1.21` pts, Welch `p = 0.0496`, Mann-Whitney `p = 0.032`, Cohen's `d = 0.26`, small effect).
- **Study-time brackets ANOVA:** `F = 1.73`, `p = 0.161`, `η² = 0.013` (not significant at α = 0.05; Kruskal-Wallis `p = 0.056`).
- **Pre-exam risk tier validation:** Low Risk (`n=295`) mean `10.98`, Moderate Risk (`n=64`) mean `9.25`, High Risk (`n=36`) mean `7.83`.

---

## 2. Synthetic Benchmark: Student Performance Factors (CC0, n = 6,607)

> **Reminder:** Synthetic dataset — illustrative patterns from the benchmark generator, not real-world classroom proof.

- **Overview:** Mean `Exam_Score = 67.24/100` (median `67.00`, SD `3.89`, range `55–100` after capping 1 raw row from `101` to `100`). Mean `Attendance = 80.0%`, `Hours_Studied = 19.98 hrs/wk`, `Sleep_Hours = 7.03 hrs/night`. Students `≤ 64`: `22.0%`.
- **Correlations with `Exam_Score`:**
  - `Attendance`: **`r = +0.581`**, `ρ = +0.672` (`p ≈ 0`, ANOVA across categories `η² = 0.312`) — **strongest predictor**.
  - `Hours_Studied`: **`r = +0.446`**, `ρ = +0.481` (`p ≈ 0`) — moderate positive.
  - `Previous_Scores`: `r = +0.175`, `ρ = +0.192` — weak positive.
  - `Tutoring_Sessions`: `r = +0.157`, `ρ = +0.164` — weak positive.
  - `Physical_Activity`: `r = +0.028` (`p = 0.024`) — statistically significant only due to large `n = 6,607`; **practically negligible**.
  - `Sleep_Hours`: `r = -0.017` (`p = 0.167`, ANOVA `η² = 0.0004`) — **no meaningful relationship** in this synthetic dataset.
- **Pre-exam risk tier validation:** Low Risk (`n=4,557`) mean `68.34`, Moderate Risk (`n=1,616`) mean `65.29`, High Risk (`n=434`) mean `62.93`.

---

## 3. Machine Learning Results Summary (Held-Out Test + 5-Fold CV)

| Task | Dataset | Best Model | CV Score (Mean ± Std) | Held-Out Test Metrics |
| :--- | :--- | :--- | :---: | :--- |
| Regression (`G3`, **no G1/G2**) | UCI Math (Real-world) | **Random Forest Regressor** | `R² = 0.194 ± 0.149` | `MAE = 3.08`, `RMSE = 3.84`, **`R² = 0.282`** |
| Regression (`G3`, **with G1/G2**) | UCI Math (Real-world) | **Random Forest Regressor** | `R² = 0.884 ± 0.035` | `MAE = 1.18`, `RMSE = 2.00`, **`R² = 0.806`** |
| Classification (`Pass/Fail`, **no G1/G2**) | UCI Math (Real-world) | **Random Forest Classifier** | `F1 = 0.776` | `Acc = 0.684`, `Prec = 0.750`, `Rec = 0.793`, **`F1 = 0.771`** |
| Regression (`Exam_Score`) | SPF (Synthetic CC0) | **Linear Regression** | `R² = 0.716 ± 0.034` | `MAE = 0.45`, `RMSE = 1.80`, **`R² = 0.770`** |
| Classification (`Needs Attention ≤64`) | SPF (Synthetic CC0) | **Logistic Regression** | `F1 = 0.946` | `Acc = 0.977`, `Prec = 0.904`, `Rec = 1.000`, **`F1 = 0.949`** |

*Note:* `Linear Regression` outperforming `Random Forest` on the synthetic SPF dataset demonstrates how linear additive data generators favor linear models over step-function tree ensembles — a valuable practical diagnostic insight.
