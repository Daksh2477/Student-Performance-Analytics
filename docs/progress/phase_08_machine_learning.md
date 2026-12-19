# Phase 8 Checkpoint — Machine Learning

- **Phase Completed:** Phase 8 (Machine Learning)
- **Status:** Complete

## Work Implemented
- Built leakage-free Scikit-learn `Pipeline` + `ColumnTransformer` suite in `src/model_training.py` and inference wrapper in `src/prediction.py`.
- Trained and compared Linear Regression, Decision Tree Regressor, Random Forest Regressor, Logistic Regression, and Random Forest Classifier with 5-fold CV + held-out 80/20 test split across 5 tasks.
- Persisted trained pipelines (`models/*.joblib`), evaluation JSON (`models/model_metrics.json`), feature importances, and test predictions.
- Executed `notebooks/06_machine_learning.ipynb` cleanly with embedded plots and confusion matrices.

## Verified Best-Model Test Results
- `uci_math_early_reg` (No G1/G2): Random Forest Regressor — `Test R² = 0.2824`, `MAE = 3.0818`, `RMSE = 3.8358`
- `uci_math_progress_reg` (With G1/G2): Random Forest Regressor — `Test R² = 0.8056`, `MAE = 1.1755`, `RMSE = 1.9964`
- `uci_math_early_clf` (Pass/Fail, No G1/G2): Random Forest Classifier — `Test F1 = 0.7706`, `Acc = 0.6835`
- `spf_exam_reg` (Synthetic CC0): Linear Regression — `Test R² = 0.7697`, `MAE = 0.4523`, `RMSE = 1.8044`
- `spf_attention_clf` (Synthetic CC0): Logistic Regression — `Test F1 = 0.9494`, `Acc = 0.9766`
