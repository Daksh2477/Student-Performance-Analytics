"""Automated unit tests for Student Performance Analytics using stdlib unittest."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    chi_square_independence,
    correlation_with_target,
    descriptive_summary,
    multi_group_test,
    paired_subject_test,
    two_group_comparison,
    zscore_outliers,
)
from src.data_processing import (
    audit_dataframe,
    clean_spf_dataset,
    clean_uci_dataset,
    detect_outliers_iqr,
    engineer_spf_features,
    engineer_uci_features,
    load_processed_dataset,
    load_spf_raw,
    load_uci_raw,
    merge_uci_paired_students,
)
from src.prediction import (
    load_model_metrics,
    predict_spf_performance,
    predict_uci_math_performance,
    validate_spf_input,
    validate_uci_input,
)


class TestDataProcessing(unittest.TestCase):
    def test_load_raw_uci_math_and_por(self):
        math_df = load_uci_raw("math")
        por_df = load_uci_raw("portuguese")
        self.assertEqual(math_df.shape, (395, 33))
        self.assertEqual(por_df.shape, (649, 33))
        self.assertIn("G3", math_df.columns)
        self.assertEqual(math_df.isna().sum().sum(), 0)

    def test_load_raw_uci_invalid_subject(self):
        with self.assertRaises(ValueError):
            load_uci_raw("physics")

    def test_load_raw_spf(self):
        spf_df = load_spf_raw()
        self.assertEqual(spf_df.shape, (6607, 20))
        self.assertEqual(spf_df.isna().sum().sum(), 235)
        self.assertEqual((spf_df["Exam_Score"] > 100).sum(), 1)

    def test_empty_dataframe_rejected(self):
        empty = pd.DataFrame()
        with self.assertRaises(ValueError):
            clean_uci_dataset(empty, "math")
        with self.assertRaises(ValueError):
            clean_spf_dataset(empty)

    def test_clean_and_engineer_uci(self):
        math_clean = engineer_uci_features(clean_uci_dataset(load_uci_raw("math"), "math"))
        self.assertEqual(math_clean.isna().sum().sum(), 0)
        self.assertIn("pass_status", math_clean.columns)
        self.assertIn("academic_risk", math_clean.columns)
        self.assertTrue((math_clean["G3"].between(0, 20)).all())

    def test_paired_uci_student_count(self):
        m = engineer_uci_features(clean_uci_dataset(load_uci_raw("math"), "math"))
        p = engineer_uci_features(clean_uci_dataset(load_uci_raw("portuguese"), "portuguese"))
        paired = merge_uci_paired_students(m, p)
        self.assertEqual(len(paired), 382)

    def test_clean_spf_handles_nulls_and_invalid_score(self):
        cleaned, report = clean_spf_dataset(load_spf_raw())
        self.assertEqual(cleaned.isna().sum().sum(), 0)
        self.assertEqual(report["exam_scores_capped"], 1)
        self.assertTrue((cleaned["Exam_Score"].between(0, 100)).all())
        self.assertEqual(int(cleaned["exam_score_raw"].max()), 101)
        eng = engineer_spf_features(cleaned)
        self.assertIn("attendance_category", eng.columns)
        self.assertIn("needs_attention", eng.columns)

    def test_audit_and_outliers(self):
        math_df = load_uci_raw("math")
        audit = audit_dataframe(math_df, "UCI Math")
        self.assertEqual(audit["rows"], 395)
        iqr_res = detect_outliers_iqr(math_df["absences"])
        self.assertGreater(iqr_res["count"], 0)


class TestStatisticalAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uci_math = load_processed_dataset("uci_math")
        cls.uci_paired = load_processed_dataset("uci_paired")
        cls.spf = load_processed_dataset("spf")

    def test_descriptive_summary(self):
        summary = descriptive_summary(self.uci_math, ["G3", "absences", "studytime"])
        self.assertEqual(len(summary), 3)
        self.assertIn("Mean", summary.columns)
        self.assertIn("IQR", summary.columns)

    def test_zscore_outliers(self):
        res = zscore_outliers(self.uci_math["absences"], threshold=3.0)
        self.assertGreaterEqual(res["count"], 1)

    def test_correlation_with_target(self):
        corr = correlation_with_target(self.spf, "Exam_Score", ["Attendance", "Hours_Studied", "Sleep_Hours"])
        self.assertEqual(corr.iloc[0]["Feature"], "Attendance")
        self.assertGreater(corr.iloc[0]["Pearson_r"], 0.5)

    def test_group_and_paired_tests(self):
        two_res = two_group_comparison(self.uci_math, "sex", "G3", "M", "F")
        self.assertIn("welch_p", two_res)
        multi_res = multi_group_test(self.spf, "Parental_Involvement", "Exam_Score")
        self.assertIn("anova_p", multi_res)
        paired_res = paired_subject_test(self.uci_paired)
        self.assertEqual(paired_res["n_paired"], 382)
        chi_res = chi_square_independence(self.uci_math, "higher", "pass_status")
        self.assertIn("cramers_v", chi_res)


class TestModelsAndPredictions(unittest.TestCase):
    def test_metrics_file_exists_and_complete(self):
        metrics = load_model_metrics()
        for key in [
            "uci_math_early_reg",
            "uci_math_progress_reg",
            "uci_math_early_clf",
            "spf_exam_reg",
            "spf_attention_clf",
        ]:
            self.assertIn(key, metrics)
            self.assertGreater(len(metrics[key]["metrics"]), 0)

    def test_spf_prediction_valid_and_invalid(self):
        valid_payload = {
            "Hours_Studied": 20,
            "Attendance": 85,
            "Sleep_Hours": 7,
            "Previous_Scores": 78,
            "Tutoring_Sessions": 2,
            "Physical_Activity": 3,
            "Parental_Involvement": "Medium",
            "Access_to_Resources": "High",
            "Extracurricular_Activities": "Yes",
            "Motivation_Level": "High",
            "Internet_Access": "Yes",
            "Family_Income": "Medium",
            "Teacher_Quality": "High",
            "School_Type": "Public",
            "Peer_Influence": "Positive",
            "Learning_Disabilities": "No",
            "Parental_Education_Level": "College",
            "Distance_from_Home": "Near",
            "Gender": "Male",
        }
        pred = predict_spf_performance(valid_payload)
        self.assertTrue(0 <= pred["predicted_exam_score"] <= 100)
        self.assertTrue(0 <= pred["needs_attention_probability"] <= 100)

        bad_payload = dict(valid_payload, Attendance=150)
        ok, _ = validate_spf_input(bad_payload)
        self.assertFalse(ok)
        with self.assertRaises(ValueError):
            predict_spf_performance(bad_payload)

    def test_uci_prediction_valid_and_invalid(self):
        uci_early = {
            "age": 17, "Medu": 3, "Fedu": 3, "traveltime": 1, "studytime": 2,
            "failures": 0, "famrel": 4, "freetime": 3, "goout": 2, "Dalc": 1,
            "Walc": 1, "health": 4, "absences": 4, "school": "GP", "sex": "F",
            "address": "U", "famsize": "GT3", "Pstatus": "T", "Mjob": "services",
            "Fjob": "services", "reason": "course", "guardian": "mother",
            "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes",
            "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
        }
        res_early = predict_uci_math_performance(uci_early, include_prior_grades=False)
        self.assertTrue(0 <= res_early["predicted_g3"] <= 20)
        self.assertIn("pass_probability", res_early)

        uci_prog = dict(uci_early, G1=14, G2=15)
        res_prog = predict_uci_math_performance(uci_prog, include_prior_grades=True)
        self.assertTrue(0 <= res_prog["predicted_g3"] <= 20)

        ok, _ = validate_uci_input(dict(uci_early, absences=-5))
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
