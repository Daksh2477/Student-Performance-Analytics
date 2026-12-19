# Phase 7 Checkpoint — Feature Engineering

- **Phase Completed:** Phase 7 (Feature Engineering)
- **Status:** Complete

## Work Implemented
- Engineered domain-supported features in `src/data_processing.py` (`score_pct`, `pass_status`, `grade_category`, `study_time_label`, `absence_category`, `total_alcohol_index`, `parent_edu_avg`, `support_count`, `academic_risk`, `attendance_category`, `study_hours_category`, `sleep_category`, `score_change`, `study_efficiency`, `performance_band`, `needs_attention`).
- Strictly separated pre-exam behavioral features from post-period grade features (`avg_prior_grade`, `grade_trend`, `score_change`) to prevent ML target leakage.
- Executed `notebooks/05_feature_engineering.ipynb` and saved 4 clean processed CSVs in `data/processed/`.
