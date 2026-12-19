# Phase 2 Checkpoint — Dataset Research and Selection

- **Phase Completed:** Phase 2 (Dataset Research & Selection)
- **Status:** Complete

## Work Implemented
- Researched publicly available real-world and benchmark student performance datasets across UCI ML Repository and Kaggle/open mirrors.
- Downloaded and inspected candidate archives (`UCI 320`, `UCI 856`, and two mirrors of `StudentPerformanceFactors.csv`).
- **Quality catch during inspection:** Rejected the first GitHub mirror (`Ayushkumar418/Student_Performance_Predictor`) because it had added non-original columns (`Student_Name`, `Enrollment_Number`, `Admission_Date`, `Data_Entry_Date`). Verified and selected the unmodified 20-column Kaggle CC0 mirror (`grugg1233/StudentPerformanceFactors`).
- Rejected `UCI 856` as primary dataset due to small sample size (145 rows) and numeric-coded column names (`1`..`30`) less suitable for clear portfolio storytelling compared to `UCI 320`.

## Selected Datasets
1. **UCI Student Performance – Math (`student-mat.csv`)** — **Real-world**, CC BY 4.0, 395 × 33, 0 nulls, 0 duplicates.
2. **UCI Student Performance – Portuguese (`student-por.csv`)** — **Real-world**, CC BY 4.0, 649 × 33, 0 nulls, 0 duplicates (382 paired overlap with Math via official 13-key merge script).
3. **Student Performance Factors (`StudentPerformanceFactors.csv`)** — **Synthetic benchmark (explicitly labeled everywhere)**, CC0 Public Domain, 6,607 × 20, 235 nulls across 3 categorical columns, 0 duplicates, 1 out-of-range value (`Exam_Score = 101` at index 1525).

## Files Created
- `data/README.md`
- `data/raw/uci_student_performance/` (`student-mat.csv`, `student-por.csv`, `student.txt`, `student-merge.R`)
- `data/raw/student_performance_factors/StudentPerformanceFactors.csv`

## Unresolved Gaps (Honestly Documented)
- Neither dataset measures direct daily smartphone/social media screen-time minutes or day-by-day revision schedules. These gaps are documented in `data/README.md` rather than fabricated.

## Git Status
- Repository initialized in Phase 3.
