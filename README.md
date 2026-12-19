# Student Performance Analytics

> **Understanding the Factors Behind Academic Success**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end **Data Science portfolio project** investigating how study habits, attendance, academic history, and lifestyle factors relate to student academic performance — built with reproducible Jupyter notebooks, rigorous statistical hypothesis testing, leakage-free Scikit-learn pipelines, and an interactive **Streamlit** dashboard.

---

## 1. Real-World Problem Statement & Objectives

Academic performance is shaped by many interacting factors, not just final-exam preparation. This project explores key questions using **verified public datasets** — without fabricating measurements or confusing correlation with causation:

- Does more study time correspond to higher academic performance?
- How strongly do attendance and school absences associate with exam outcomes?
- Does sleep duration correlate with performance in the benchmark dataset?
- How do Mathematics and Portuguese grades compare for the **same students**?
- Which behavioral and academic factors carry the strongest statistical association with success?
- How accurately can machine learning models estimate outcomes **with vs. without** prior-term grades?

---

## 2. Datasets & Licensing (Strictly Separated)

The two datasets below come from **different populations and origins**, so they are **never merged row-wise**. Full documentation and SHA-256 checksums are in [`data/README.md`](data/README.md).

| Role | Dataset | Origin & Type | Records × Cols | License |
| :--- | :--- | :--- | :---: | :--- |
| **Primary** | [UCI Student Performance – Math (`student-mat.csv`)](https://archive.ics.uci.edu/dataset/320/student+performance) | **Real-world** (Portuguese secondary schools, Cortez & Silva 2008) | `395 × 33` | CC BY 4.0 |
| **Primary** | [UCI Student Performance – Portuguese (`student-por.csv`)](https://archive.ics.uci.edu/dataset/320/student+performance) | **Real-world** (382 paired overlap with Math via `student-merge.R`) | `649 × 33` | CC BY 4.0 |
| **Supplementary** | [Student Performance Factors (`StudentPerformanceFactors.csv`)](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) | **Synthetic benchmark** *(explicitly labeled everywhere)* | `6,607 × 20` | CC0 1.0 |

---

## 3. Key Features

- **6 Executed Jupyter Notebooks** covering understanding, cleaning, EDA, statistical testing, feature engineering, and machine learning.
- **Modular `src/` Package** separating config, data processing, statistical analysis, plotting, model training, and validated inference.
- **Leakage-Free ML Pipelines** using Scikit-learn `Pipeline` + `ColumnTransformer` + 5-fold cross-validation (`KFold` / `StratifiedKFold`).
- **Interactive 11-Section Streamlit Dashboard** with dynamic risk-tier filters, provenance badges (`REAL-WORLD` vs. `SYNTHETIC BENCHMARK`), live hypothesis tests, model comparison charts, validated predictor form, and CSV export.
- **Automated `unittest` Suite** (15 passing tests covering loading, empty-frame validation, cleaning, paired joins, statistics, and predictions).

---

## 4. Technology Stack

- **Language:** Python 3.12
- **Data Processing:** NumPy, Pandas
- **Statistical Analysis:** SciPy (`ttest_ind`, `ttest_rel`, `mannwhitneyu`, `wilcoxon`, `f_oneway`, `kruskal`, `chi2_contingency`, `shapiro`, `normaltest`, `pearsonr`, `spearmanr`)
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, Joblib
- **Dashboard:** Streamlit (with lightweight HTML/CSS styling)
- **Testing & Notebooks:** Python `unittest`, Jupyter Notebook (`nbconvert`)
- **Version Control:** Git & GitHub (feature branches + pull requests)

---

## 5. Project Architecture

```mermaid
flowchart LR
    Raw["Raw Public Data\n(data/raw/)"] --> Clean["Audit & Cleaning\n(src/data_processing.py)"]
    Clean --> Proc["Processed CSVs\n(data/processed/)"]
    Proc --> NB["6 Executed Notebooks\n(notebooks/)"]
    Proc --> Stat["Statistical Tests\n(src/analysis.py)"]
    Proc --> ML["Leakage-Free ML\n(src/model_training.py)"]
    ML --> Mod["Saved Models & Metrics\n(models/)"]
    Proc --> App["Streamlit Dashboard\n(app.py)"]
    Mod --> App
```

---

## 6. Key Analytical & Statistical Findings

All results are documented in [`docs/findings.md`](docs/findings.md). Highlights:

- **Subject gap (382 paired real-world UCI students):** Portuguese (`12.52/20`) outperforms Mathematics (`10.39/20`) by **`+2.13` points** (`paired t = -9.98`, `p = 5.56e-21`, Wilcoxon `p = 8.68e-21`, Cohen's `dz = 0.51`). Math failure rate (`32.9%`) is more than double Portuguese (`15.4%`).
- **Strongest real-world Math behavioral factor:** Past class `failures` (`Pearson r = -0.360`, `p = 1.47e-13`), followed by mother's education (`Medu`, `r = +0.217`) and higher-education aspiration (`yes` mean `10.61` vs `no` `6.80`, Cohen's `d = 0.84`).
- **Nuanced real-world absences finding:** Raw `absences` shows a non-significant linear correlation with `G3` (`r = +0.034`, `p = 0.497`) partly because several `G3 = 0` records also list `0` absences.
- **Synthetic SPF benchmark:** `Attendance` (`r = +0.581`, `ρ = +0.672`, ANOVA `η² = 0.312`) and `Hours_Studied` (`r = +0.446`, `ρ = +0.481`) show the strongest positive associations, while **`Sleep_Hours` shows a negligible, non-significant correlation (`r = -0.017`, `p = 0.167`)**.

---

## 7. Machine Learning Evaluation Results

All preprocessing sits inside Scikit-learn `Pipeline` + `ColumnTransformer` objects fit **only on training folds** (80/20 split + 5-fold CV, `random_state = 42`):

| Task | Dataset | Best Model | 5-Fold CV Mean | Held-Out Test Metrics |
| :--- | :--- | :--- | :---: | :--- |
| Regression (`G3`, **no G1/G2**) | UCI Math *(Real-world)* | **Random Forest Regressor** | `R² = 0.194 ± 0.149` | `MAE = 3.08`, `RMSE = 3.84`, **`R² = 0.282`** |
| Regression (`G3`, **with G1/G2**) | UCI Math *(Real-world)* | **Random Forest Regressor** | `R² = 0.884 ± 0.035` | `MAE = 1.18`, `RMSE = 2.00`, **`R² = 0.806`** |
| Classification (`Pass/Fail`, **no G1/G2**) | UCI Math *(Real-world)* | **Random Forest Classifier** | `F1 = 0.776` | `Acc = 0.684`, `Prec = 0.750`, `Rec = 0.793`, **`F1 = 0.771`** |
| Regression (`Exam_Score`) | SPF *(Synthetic CC0)* | **Linear Regression** | `R² = 0.716 ± 0.034` | `MAE = 0.45`, `RMSE = 1.80`, **`R² = 0.770`** |
| Classification (`Needs Attention ≤64`) | SPF *(Synthetic CC0)* | **Logistic Regression** | `F1 = 0.946` | `Acc = 0.977`, `Prec = 0.904`, `Rec = 1.000`, **`F1 = 0.949`** |

> Why keep **Early-Warning (no G1/G2)** separate from **Progress-Aware (with G1/G2)**? Because prior-term grades dominate prediction and hide how difficult it is to estimate outcomes from behavior alone. On the synthetic SPF dataset, `Linear Regression` beating `Random Forest` illustrates the strongly linear underlying synthetic generator.

---

## 8. Dashboard Screenshots

### Overview Dashboard
![Overview Dashboard](assets/screenshots/01_overview_dashboard.png)

### Academic Performance & Subject Comparison
![Academic Performance](assets/screenshots/02_academic_performance.png)

### Machine Learning Evaluation
![Machine Learning](assets/screenshots/03_machine_learning.png)

### Interactive Performance Predictor (Experimental)
![Performance Predictor](assets/screenshots/04_performance_predictor.png)

### Correlation Analysis
![Correlation Analysis](assets/screenshots/05_correlation_analysis.png)

---

## 9. Installation & How to Run

### Prerequisites
- Python **3.12** (recommended) and Git

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/Daksh2477/Student-Performance-Analytics.git
cd Student-Performance-Analytics

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Re-run data processing & ML training from scratch
python -m src.data_processing
python -m src.model_training

# 5. Run automated unit tests
python -m unittest discover -s tests -v

# 6. Launch the interactive Streamlit dashboard
streamlit run app.py
```

*(Note: Processed datasets and trained Joblib models are already included so `streamlit run app.py` works immediately after installing requirements.)*

---

## 10. Directory Structure

```text
Student-Performance-Analytics/
├── app.py                        # 11-page interactive Streamlit dashboard
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License (code) + dataset license notes
├── .streamlit/config.toml        # Streamlit theme & server configuration
├── data/
│   ├── README.md                 # Sources, licenses, checksums & data gaps
│   ├── raw/                      # Unmodified verified public CSVs
│   └── processed/                # Cleaned & feature-engineered CSVs
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   └── 06_machine_learning.ipynb
├── src/
│   ├── config.py                 # Portable paths, palette & constants
│   ├── data_processing.py        # Loading, auditing, cleaning & FE
│   ├── analysis.py               # Descriptive stats & hypothesis tests
│   ├── visualization.py          # Reusable Matplotlib/Seaborn charts
│   ├── model_training.py         # Leakage-free Scikit-learn pipelines
│   └── prediction.py             # Validated model loading & inference
├── models/                       # Saved Joblib pipelines, metrics JSON & plots data
├── assets/
│   ├── figures/                  # Exported notebook charts (PNG)
│   └── screenshots/              # Verified live Streamlit UI screenshots
├── tests/
│   └── test_pipeline.py          # 15 unittest automated checks
└── docs/
    ├── methodology.md            # Pipeline design & modeling decisions
    ├── findings.md               # Verified statistical & ML findings
    ├── limitations.md            # Data gaps & ethical constraints
    ├── LEARNING_GUIDE.md         # Concept explanations & interview questions
    └── progress/                 # Phase-by-phase checkpoint logs
```

---

## 11. Limitations & Data Gaps

See [`docs/limitations.md`](docs/limitations.md) for full details:

- **No direct smartphone/social-media screen-time logs** or daily revision schedules exist in either public dataset — reported transparently rather than fabricated.
- **Synthetic benchmark distinction:** `StudentPerformanceFactors.csv` is synthetic CC0 data; primary real-world conclusions rely on UCI 320.
- **Sample size & generalizability:** UCI Math (`n = 395`) comes from two Portuguese secondary schools.
- **Experimental predictions:** ML outputs are statistical estimates, never guaranteed future grades.

---

## 12. Future Improvements

- Add a verified, real-world open dataset containing daily smartphone usage / screen-time tracking if publicly released with permissive licensing.
- Explore hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and SHAP-style feature attribution once studied.
- Deploy the Streamlit dashboard to Streamlit Community Cloud for one-click public demo access.

---

## 13. Author & Ownership Transparency

- **Project Owner & Developer:** **Daksh Parmar** — [GitHub @Daksh2477](https://github.com/Daksh2477)
- **Transparency Note:** This project was built by Daksh Parmar with AI development assistance for planning, scaffolding, verification, and documentation. All code, datasets, metrics, and screenshots are reproducible, verified locally, and accompanied by [`docs/LEARNING_GUIDE.md`](docs/LEARNING_GUIDE.md) for independent study and technical interviews.
