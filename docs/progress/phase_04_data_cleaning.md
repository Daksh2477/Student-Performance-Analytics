# Phase 4 Checkpoint — Data Understanding & Cleaning

- **Phase Completed:** Phase 4 (Data Understanding & Cleaning)
- **Status:** Complete

## Work Implemented
- Built `src/config.py` (portable `Path(__file__)`-relative paths, constants, palette) and `src/data_processing.py` (loading, audit, IQR outlier detection, cleaning, validation).
- Executed `notebooks/01_data_understanding.ipynb` and `notebooks/02_data_cleaning.ipynb` cleanly via `nbconvert --execute`.
- Handled all real data-quality issues transparently:
  - UCI Math (395 × 33) & Portuguese (649 × 33): 0 nulls, 0 duplicates; 38 / 15 valid `G3 = 0` records retained; extreme absences retained for risk modeling.
  - Student Performance Factors (6,607 × 20, Synthetic CC0): 235 categorical nulls mode-imputed with `had_missing_imputed` flag; row 1525 `Exam_Score = 101` preserved in `exam_score_raw`, flagged `score_was_capped = 1`, capped to `100`.
