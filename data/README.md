# Dataset Documentation

This project uses **two distinct, publicly available datasets** kept **strictly separate** throughout analysis, modeling, and visualization. They are **never merged row-wise** because they represent completely different populations and origins.

---

## Summary Table

| Role | Dataset | Local Path | Type | Records | Columns | License | Download Date |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **Primary (Real-World)** | UCI Student Performance – Mathematics | `data/raw/uci_student_performance/student-mat.csv` | **Real-world** | 395 | 33 | CC BY 4.0 | 2026-12-19 |
| **Primary (Real-World)** | UCI Student Performance – Portuguese | `data/raw/uci_student_performance/student-por.csv` | **Real-world** | 649 | 33 | CC BY 4.0 | 2026-12-19 |
| **Supplementary (Lifestyle & Attendance)** | Student Performance Factors | `data/raw/student_performance_factors/StudentPerformanceFactors.csv` | **Synthetic benchmark** | 6,607 | 20 | CC0 1.0 Public Domain | 2026-12-19 |

> **Transparency Note:** `StudentPerformanceFactors.csv` is widely documented as a **synthetic** dataset generated for educational and analytical benchmarking. It is **not** presented as real-world student records. It is used solely to complement the real-world UCI cohort for analyzing continuous weekly study hours, attendance percentages, sleep duration, and physical activity.

---

## 1. UCI Student Performance Dataset (ID: 320) — Real-World

- **Original Source:** [UCI Machine Learning Repository — Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Direct Archive URL:** `https://archive.ics.uci.edu/static/public/320/student+performance.zip`
- **Authors:** Paulo Cortez and Alice Maria Gonçalves Silva (University of Minho, 2008)
- **Citation:** Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal.
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Download Date:** 2026-12-19
- **Files & Checksums:**
  - `student-mat.csv` — 56,993 bytes (395 rows × 33 cols, semicolon-separated) — SHA-256 prefix: `e47f9ee225e1ee6e`
  - `student-por.csv` — 93,220 bytes (649 rows × 33 cols, semicolon-separated) — SHA-256 prefix: `a7594a11d7771c0e`
  - `student.txt` — 3,206 bytes (official attribute description) — SHA-256 prefix: `f8d3e734e2370713`
  - `student-merge.R` — 269 bytes (official subject-overlap join script) — SHA-256 prefix: `a04f4ef19551c319`
- **Missing Values:** 0 in both files.
- **Duplicates:** 0 exact duplicate rows in both files.
- **Paired Subject Overlap:** As documented in `student-merge.R`, **382 students** appear in both Mathematics and Portuguese. These can be legitimately matched using the 13 demographic/school keys: `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery`, `internet`.

### Column Descriptions (UCI 320)

| Column | Type | Description |
| :--- | :--- | :--- |
| `school` | categorical | Student's school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira) |
| `sex` | categorical | Student's sex (`F` = female, `M` = male) |
| `age` | numeric | Age (15–22) |
| `address` | categorical | Home address type (`U` = urban, `R` = rural) |
| `famsize` | categorical | Family size (`LE3` = ≤3, `GT3` = >3) |
| `Pstatus` | categorical | Parents' cohabitation status (`T` = together, `A` = apart) |
| `Medu` | ordinal (0–4) | Mother's education (`0`=none, `1`=primary, `2`=5th–9th, `3`=secondary, `4`=higher) |
| `Fedu` | ordinal (0–4) | Father's education (same scale as `Medu`) |
| `Mjob`, `Fjob` | categorical | Mother's / father's job (`teacher`, `health`, `services`, `at_home`, `other`) |
| `reason` | categorical | Reason to choose school (`home`, `reputation`, `course`, `other`) |
| `guardian` | categorical | Student's guardian (`mother`, `father`, `other`) |
| `traveltime` | ordinal (1–4) | Home-to-school travel time (`1`=<15m, `2`=15–30m, `3`=30–60m, `4`=>60m) |
| `studytime` | ordinal (1–4) | Weekly study time (`1`=<2h, `2`=2–5h, `3`=5–10h, `4`=>10h) |
| `failures` | numeric | Past class failures (0–3; 3 represents ≥3 in source documentation) |
| `schoolsup` | binary | Extra educational support from school (`yes`/`no`) |
| `famsup` | binary | Family educational support (`yes`/`no`) |
| `paid` | binary | Extra paid classes in the subject (`yes`/`no`) |
| `activities` | binary | Extracurricular activities (`yes`/`no`) |
| `nursery` | binary | Attended nursery school (`yes`/`no`) |
| `higher` | binary | Wants to take higher education (`yes`/`no`) |
| `internet` | binary | Internet access at home (`yes`/`no`) |
| `romantic` | binary | In a romantic relationship (`yes`/`no`) |
| `famrel` | ordinal (1–5) | Quality of family relationships |
| `freetime` | ordinal (1–5) | Free time after school |
| `goout` | ordinal (1–5) | Frequency of going out with friends |
| `Dalc` | ordinal (1–5) | Workday alcohol consumption |
| `Walc` | ordinal (1–5) | Weekend alcohol consumption |
| `health` | ordinal (1–5) | Current health status |
| `absences` | numeric | Number of school absences (source range 0–93; Math max 75, Portuguese max 32) |
| `G1` | numeric | First period grade (0–20) |
| `G2` | numeric | Second period grade (0–20) |
| `G3` | numeric | **Final grade (0–20, primary target)** |

---

## 2. Student Performance Factors — Synthetic Benchmark Dataset

- **Original Source:** [Kaggle — Student Performance Factors (`lainguyn123/student-performance-factors`)](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- **Verified Download Mirror:** `https://raw.githubusercontent.com/grugg1233/StudentPerformanceFactors/main/StudentPerformanceFactors.csv` (verified to match the original unmodified 20-column schema, 6,607 rows, with no synthetic PII columns added)
- **License:** **CC0 1.0 Universal (Public Domain)**
- **Download Date:** 2026-12-19
- **File & Checksum:**
  - `StudentPerformanceFactors.csv` — 635,341 bytes (6,607 rows × 20 cols, comma-separated) — SHA-256 prefix: `355c3cc1c45c0f9f`
- **Data Nature:** **Synthetic benchmark data** — generated for educational analysis and modeling without exposing private student information.
- **Missing Values (Raw):** 235 total across 3 categorical columns:
  - `Teacher_Quality`: 78 missing (1.18%)
  - `Parental_Education_Level`: 90 missing (1.36%)
  - `Distance_from_Home`: 67 missing (1.01%)
- **Duplicates:** 0 exact duplicate rows.
- **Known Invalid Value (Raw):** Row index `1525` contains `Exam_Score = 101` (exceeds valid percentage scale 0–100). Handled transparently during Phase 4 data cleaning (documented & capped/flagged).

### Column Descriptions (Student Performance Factors)

| Column | Type | Description |
| :--- | :--- | :--- |
| `Hours_Studied` | numeric | Weekly hours spent studying (1–44) |
| `Attendance` | numeric | Percentage of classes attended (60–100%) |
| `Parental_Involvement` | ordinal | Level of parental involvement (`Low`, `Medium`, `High`) |
| `Access_to_Resources` | ordinal | Availability of educational resources (`Low`, `Medium`, `High`) |
| `Extracurricular_Activities` | binary | Participation in extracurriculars (`Yes`, `No`) |
| `Sleep_Hours` | numeric | Average hours of sleep per night (4–10) |
| `Previous_Scores` | numeric | Scores from previous exams (50–100) |
| `Motivation_Level` | ordinal | Student motivation level (`Low`, `Medium`, `High`) |
| `Internet_Access` | binary | Availability of internet access (`Yes`, `No`) |
| `Tutoring_Sessions` | numeric | Monthly tutoring sessions attended (0–8) |
| `Family_Income` | ordinal | Family income level (`Low`, `Medium`, `High`) |
| `Teacher_Quality` | ordinal | Quality of teachers (`Low`, `Medium`, `High`) |
| `School_Type` | categorical | Type of school (`Public`, `Private`) |
| `Peer_Influence` | categorical | Influence of peers (`Positive`, `Neutral`, `Negative`) |
| `Physical_Activity` | numeric | Average weekly hours of physical activity (0–6) |
| `Learning_Disabilities` | binary | Presence of learning disabilities (`Yes`, `No`) |
| `Parental_Education_Level` | ordinal | Highest parental education (`High School`, `College`, `Postgraduate`) |
| `Distance_from_Home` | ordinal | Distance from home to school (`Near`, `Moderate`, `Far`) |
| `Gender` | categorical | Student gender (`Male`, `Female`) |
| `Exam_Score` | numeric | **Final exam score (55–100 valid; 1 raw row = 101)** |

---

## 3. Data Gaps & Limitations

1. **No Direct Smartphone / Social Media Screen-Time Minutes:** Neither dataset directly measures daily smartphone screen time or social media usage in hours. In `UCI 320`, `internet`, `freetime`, and `goout` are analyzed as **behavioral context / indirect proxies**, never mislabeled as screen time.
2. **No Daily Revision Schedule / Consistency Log:** `UCI 320` provides weekly study-time brackets (`studytime`), and `StudentPerformanceFactors.csv` provides weekly `Hours_Studied` — neither logs day-by-day revision habits.
3. **Different Grading Scales:** `UCI 320` grades range from `0–20` (Portuguese secondary system; ≥10 is pass), whereas `StudentPerformanceFactors.csv` scores range from `0–100`. They are analyzed on their native scales (and UCI normalized percentage is clearly labeled as a derived conversion where helpful).
4. **Real vs. Synthetic Distinction:** Because `StudentPerformanceFactors.csv` is synthetic, findings derived from it (e.g., correlations between attendance/study hours/sleep and exam score) illustrate patterns in the benchmark generator and must **not** be generalized as causal proof for real-world schools.
5. **Cross-Sectional & Regional Scope:** `UCI 320` reflects two Portuguese secondary schools (circa 2005–2006) with sample sizes of 395 (Math) and 649 (Portuguese). Results may not generalize directly to university students or other countries/education systems.
6. **Zero PII:** Neither dataset contains names, student IDs, emails, phone numbers, or other personally identifiable information.

---

## 4. Transformations Performed (Summary)

Processed outputs written to `data/processed/` by `src/data_processing.py` (see `notebooks/02_data_cleaning.ipynb` and `notebooks/05_feature_engineering.ipynb` for full details):

- `uci_math_clean.csv` — Cleaned `student-mat.csv` with standardized column types and engineered features (`pass_status`, `grade_category`, `score_pct`, `study_time_label`, `absence_category`, `total_alcohol`, `parent_edu_avg`, `grade_trend`, `academic_risk`, etc.).
- `uci_por_clean.csv` — Cleaned `student-por.csv` with identical schema and engineered features.
- `uci_paired_students.csv` — Official 13-key inner join of 382 students enrolled in both Math and Portuguese (used exclusively for paired subject comparison).
- `spf_clean.csv` — Cleaned `StudentPerformanceFactors.csv`: mode-imputed categorical nulls (with `had_missing_imputed` audit flag), `Exam_Score` capped/flagged at `100` (raw row 1525 was `101`, preserved as `exam_score_raw` and documented), plus engineered features (`attendance_category`, `study_hours_category`, `sleep_category`, `score_change`, `study_efficiency`, `academic_risk`, `performance_band`).
