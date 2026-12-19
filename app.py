"""Student Performance Analytics — Interactive Streamlit Dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    chi_square_independence,
    correlation_with_target,
    descriptive_summary,
    multi_group_test,
    paired_subject_test,
    two_group_comparison,
)
from src.config import MODELS_DIR, PALETTE
from src.data_processing import load_processed_dataset
from src.prediction import (
    load_model_metrics,
    predict_spf_performance,
    predict_uci_math_performance,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_bar_counts,
    plot_confusion_matrix_fig,
    plot_correlation_heatmap,
    plot_distribution,
    plot_feature_importance,
    plot_grouped_box,
    plot_model_comparison,
    plot_scatter_trend,
    plot_subject_comparison,
)

# ---------------------------------------------------------------------------
# Page configuration & lightweight custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #0F172A 0%, #1D4E89 65%, #00A896 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        color: #FFFFFF;
        font-size: 1.85rem;
        margin: 0 0 0.25rem 0;
        font-weight: 700;
    }
    .main-header p {
        color: #E2E8F0;
        font-size: 0.98rem;
        margin: 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1D4E89;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.6rem;
        min-height: 112px;
    }
    .kpi-card.teal { border-top-color: #00A896; }
    .kpi-card.amber { border-top-color: #F4A261; }
    .kpi-card.coral { border-top-color: #E76F51; }
    .kpi-label {
        color: #64748B;
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        color: #0F172A;
        font-size: 1.42rem;
        font-weight: 700;
        margin: 0.2rem 0;
        white-space: nowrap;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 0.76rem;
    }
    .badge-real {
        display: inline-block;
        background: #E6F4F1;
        color: #0F6E61;
        border: 1px solid #99DDD3;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .badge-synth {
        display: inline-block;
        background: #FFF4E6;
        color: #9A5B13;
        border: 1px solid #F4C98E;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 6px solid #1D4E89;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-top: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi(label: str, value: str, sub: str = "", variant: str = "") -> None:
    cls = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def real_badge(text: str = "REAL-WORLD DATASET · UCI 320 · CC BY 4.0") -> None:
    st.markdown(f'<span class="badge-real">✓ {text}</span>', unsafe_allow_html=True)


def synth_badge(text: str = "SYNTHETIC BENCHMARK · STUDENT PERFORMANCE FACTORS · CC0") -> None:
    st.markdown(f'<span class="badge-synth">ⓘ {text}</span>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_all_data():
    return {
        "uci_math": load_processed_dataset("uci_math"),
        "uci_por": load_processed_dataset("uci_por"),
        "uci_paired": load_processed_dataset("uci_paired"),
        "spf": load_processed_dataset("spf"),
    }


@st.cache_data(show_spinner=False)
def load_metrics_cached():
    return load_model_metrics()


# Load data safely with clear error messaging
try:
    DATA = load_all_data()
except Exception as exc:
    st.error(f"Could not load processed datasets: {exc}")
    st.info("Run `python -m src.data_processing` from the project root to generate processed files.")
    st.stop()

try:
    METRICS = load_metrics_cached()
except Exception:
    METRICS = None


# ---------------------------------------------------------------------------
# Sidebar Navigation & Global Filters
# ---------------------------------------------------------------------------
PAGES = [
    "Overview",
    "Academic Performance",
    "Student Insights",
    "Attendance Analysis",
    "Lifestyle Analysis",
    "Study Habits",
    "Correlation Analysis",
    "Machine Learning",
    "Performance Predictor",
    "Dataset Explorer",
    "About Project",
]

with st.sidebar:
    st.title("📊 Navigation")
    page = st.radio("Select Section", PAGES, label_visibility="collapsed")
    st.divider()
    st.subheader("Active Filters")
    risk_filter = st.multiselect(
        "Academic Risk Tier",
        options=["Low Risk", "Moderate Risk", "High Risk"],
        default=["Low Risk", "Moderate Risk", "High Risk"],
    )
    if not risk_filter:
        risk_filter = ["Low Risk", "Moderate Risk", "High Risk"]

    uci_subject_choice = st.selectbox(
        "Primary UCI Subject",
        options=["Mathematics", "Portuguese"],
        index=0,
    )
    st.divider()
    st.caption(
        "**Data Transparency:** Real-world UCI 320 and Synthetic CC0 SPF datasets "
        "are kept strictly separate across every chart and model."
    )
    st.caption("Author: [Daksh Parmar](https://github.com/Daksh2477)")


# Filtered subsets
uci_key = "uci_math" if uci_subject_choice == "Mathematics" else "uci_por"
uci_df = DATA[uci_key]
uci_df_f = uci_df[uci_df["academic_risk"].isin(risk_filter)].copy()
spf_df = DATA["spf"]
spf_df_f = spf_df[spf_df["academic_risk"].isin(risk_filter)].copy()
paired_df = DATA["uci_paired"]

# Header banner
st.markdown(
    """
    <div class="main-header">
        <h1>Student Performance Analytics</h1>
        <p>Understanding the academic, attendance, behavioral, and lifestyle factors associated with student outcomes</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.subheader(f"Real-World Snapshot — UCI {uci_subject_choice}")
    real_badge(f"REAL-WORLD · UCI {uci_subject_choice.upper()} · CC BY 4.0 · Filtered n={len(uci_df_f)}/{len(uci_df)}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Total Students", f"{len(uci_df_f):,}", f"of {len(uci_df)} in cohort")
    with c2:
        render_kpi("Average Final Grade", f"{uci_df_f['G3'].mean():.2f} / 20", f"{uci_df_f['score_pct'].mean():.1f}% normalized", "teal")
    with c3:
        render_kpi("Average Absences", f"{uci_df_f['absences'].mean():.2f}", "school absences count", "amber")
    with c4:
        fail_n = int((uci_df_f["G3"] < 10).sum())
        fail_pct = 100 * fail_n / max(len(uci_df_f), 1)
        render_kpi("Need Attention (<10/20)", f"{fail_n} ({fail_pct:.1f}%)", "Portuguese pass mark = 10", "coral")

    st.subheader("Supplementary Benchmark Snapshot — Lifestyle & Attendance")
    synth_badge(f"SYNTHETIC BENCHMARK · CC0 PUBLIC DOMAIN · Filtered n={len(spf_df_f):,}/{len(spf_df):,}")

    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        render_kpi("Benchmark Records", f"{len(spf_df_f):,}", "synthetic students")
    with s2:
        render_kpi("Avg Exam Score", f"{spf_df_f['Exam_Score'].mean():.2f}", f"Highest: {spf_df_f['Exam_Score'].max():.0f}", "teal")
    with s3:
        render_kpi("Avg Attendance", f"{spf_df_f['Attendance'].mean():.1f}%", "classes attended")
    with s4:
        render_kpi("Avg Study Hours", f"{spf_df_f['Hours_Studied'].mean():.1f} h/wk", "weekly study time", "amber")
    with s5:
        render_kpi("Avg Sleep Hours", f"{spf_df_f['Sleep_Hours'].mean():.1f} h/nt", "per night", "teal")

    col_left, col_right = st.columns(2)
    with col_left:
        if not uci_df_f.empty:
            st.pyplot(
                plot_distribution(
                    uci_df_f["G3"],
                    f"UCI {uci_subject_choice}: Final Grade (G3) Distribution",
                    "Final Grade G3 (0–20)",
                    color=PALETTE["math"] if uci_subject_choice == "Mathematics" else PALETTE["portuguese"],
                    bins=21,
                    caption="Real-world UCI 320 (CC BY 4.0).",
                )
            )
    with col_right:
        if not spf_df_f.empty:
            st.pyplot(
                plot_distribution(
                    spf_df_f["Exam_Score"],
                    "SPF Benchmark: Exam Score Distribution",
                    "Exam Score (0–100)",
                    color=PALETTE["secondary"],
                    bins=24,
                    caption="Synthetic CC0 benchmark (1 raw value=101 capped at 100).",
                )
            )

    st.info(
        "**Key Reminder:** Correlation does not imply causation. "
        "The two datasets are analyzed independently because they originate from different populations "
        "(real Portuguese secondary schools vs. a synthetic educational benchmark)."
    )


# ---------------------------------------------------------------------------
# 2. ACADEMIC PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Academic Performance":
    st.header("Academic Performance & Subject Comparison")
    real_badge("REAL-WORLD · UCI 320 (Math n=395, Portuguese n=649, Paired n=382)")

    paired_stats = paired_subject_test(paired_df)
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi("Paired Students", f"{paired_stats['n_paired']}", "enrolled in both subjects")
    with p2:
        render_kpi("Math Mean (Paired)", f"{paired_stats['mean_math']:.2f} / 20", "G3 final grade", "")
    with p3:
        render_kpi("Portuguese Mean (Paired)", f"{paired_stats['mean_por']:.2f} / 20", "G3 final grade", "teal")
    with p4:
        render_kpi("Mean Gap (Por − Math)", f"+{paired_stats['mean_diff_por_minus_math']:.2f}", f"Wilcoxon p = {paired_stats['wilcoxon_p']:.2e}", "amber")

    st.pyplot(plot_subject_comparison(paired_df))
    st.markdown(
        f"**Interpretation:** Among the **{paired_stats['n_paired']}** real-world students taking both subjects, "
        f"Portuguese grades average **{paired_stats['mean_diff_por_minus_math']:.2f} points higher** than Mathematics "
        f"(paired t-test `t = {paired_stats['paired_t']:.2f}`, `p = {paired_stats['paired_p']:.2e}`; "
        f"Cohen's `dz = {paired_stats['cohens_dz']:.2f}`). Mathematics clearly requires greater academic attention."
    )

    st.divider()
    c1, c2 = st.columns(2)
    grade_order = ["Fail (0–9)", "Sufficient (10–11)", "Satisfactory (12–13)", "Good (14–15)", "Excellent (16–20)"]
    with c1:
        st.pyplot(
            plot_bar_counts(
                uci_df_f["grade_category"],
                f"UCI {uci_subject_choice}: Grade Band Distribution",
                "Grade Category",
                order=grade_order,
                color=PALETTE["primary"],
            )
        )
    with c2:
        term_means = pd.DataFrame({
            "Period": ["G1 (Period 1)", "G2 (Period 2)", "G3 (Final)"],
            "Mean Grade": [uci_df_f["G1"].mean(), uci_df_f["G2"].mean(), uci_df_f["G3"].mean()],
        })
        st.pyplot(
            plot_model_comparison(
                term_means.rename(columns={"Period": "Model", "Mean Grade": "Average Grade (0–20)"}),
                "Average Grade (0–20)",
                f"UCI {uci_subject_choice}: Term-by-Term Grade Progression",
            )
        )


# ---------------------------------------------------------------------------
# 3. STUDENT INSIGHTS
# ---------------------------------------------------------------------------
elif page == "Student Insights":
    st.header("Student Profile Insights & Risk Segments")
    tab1, tab2 = st.tabs(["UCI Real-World Insights", "SPF Benchmark Insights (Synthetic)"])

    with tab1:
        real_badge(f"REAL-WORLD · UCI {uci_subject_choice.upper()}")
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(
                plot_grouped_box(
                    uci_df_f, "academic_risk", "G3",
                    f"UCI {uci_subject_choice}: Grade by Pre-Exam Academic Risk Tier",
                    "Risk Tier (failures + absences + study + goout)", "Final Grade G3 (0–20)",
                    order=["Low Risk", "Moderate Risk", "High Risk"], palette="RdYlGn_r",
                )
            )
        with col2:
            st.pyplot(
                plot_grouped_box(
                    uci_df_f, "failures", "G3",
                    f"UCI {uci_subject_choice}: Impact of Past Class Failures",
                    "Number of Past Failures", "Final Grade G3 (0–20)", palette="Oranges",
                )
            )

        st.subheader("Key Group Comparisons (Hypothesis Tests)")
        res_higher = two_group_comparison(uci_df, "higher", "G3", "yes", "no")
        res_net = two_group_comparison(uci_df, "internet", "G3", "yes", "no")
        res_chi = chi_square_independence(uci_df, "higher", "pass_status")
        comp_df = pd.DataFrame([
            {
                "Factor": "Wants Higher Education (yes vs no)",
                "Mean A": res_higher["mean_a"], "Mean B": res_higher["mean_b"],
                "Diff": res_higher["diff_mean"], "Welch p": f"{res_higher['welch_p']:.3e}",
                "Mann-Whitney p": f"{res_higher['mann_whitney_p']:.3e}",
                "Cohen's d": res_higher["cohens_d"],
            },
            {
                "Factor": "Home Internet Access (yes vs no)",
                "Mean A": res_net["mean_a"], "Mean B": res_net["mean_b"],
                "Diff": res_net["diff_mean"], "Welch p": f"{res_net['welch_p']:.3e}",
                "Mann-Whitney p": f"{res_net['mann_whitney_p']:.3e}",
                "Cohen's d": res_net["cohens_d"],
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Chi-square test (`higher` × `pass_status`): χ² = {res_chi['chi2']:.2f}, "
            f"p = {res_chi['p_value']:.3e}, Cramér's V = {res_chi['cramers_v']:.3f}."
        )

    with tab2:
        synth_badge()
        factor = st.selectbox(
            "Segment SPF Exam Score by:",
            ["Parental_Involvement", "Access_to_Resources", "Motivation_Level", "Teacher_Quality", "Peer_Influence", "Family_Income", "School_Type"],
        )
        st.pyplot(
            plot_grouped_box(
                spf_df_f, factor, "Exam_Score",
                f"SPF Benchmark: Exam Score by {factor.replace('_', ' ')}",
                factor.replace("_", " "), "Exam Score (0–100)",
                palette="Set2",
                caption="Synthetic CC0 dataset — illustrative patterns only.",
            )
        )
        mg = multi_group_test(spf_df, factor, "Exam_Score")
        st.write(
            f"**One-way ANOVA:** `F = {mg['anova_f']:.2f}`, `p = {mg['anova_p']:.3e}`, `η² = {mg['eta_squared']:.4f}` · "
            f"**Kruskal-Wallis:** `H = {mg['kruskal_h']:.2f}`, `p = {mg['kruskal_p']:.3e}`"
        )


# ---------------------------------------------------------------------------
# 4. ATTENDANCE ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Attendance Analysis":
    st.header("Attendance & Absences Analysis")
    col1, col2 = st.columns(2)

    with col1:
        synth_badge("SYNTHETIC BENCHMARK · Attendance (%)")
        st.pyplot(
            plot_scatter_trend(
                spf_df_f, "Attendance", "Exam_Score",
                "Attendance (%) vs. Exam Score",
                "Attendance (%)", "Exam Score (0–100)",
                color=PALETTE["primary"],
            )
        )
        att_order = ["Low (≤70%)", "Moderate (71–80%)", "Good (81–90%)", "Excellent (91–100%)"]
        st.pyplot(
            plot_grouped_box(
                spf_df_f, "attendance_category", "Exam_Score",
                "Exam Score by Attendance Category",
                "Attendance Category", "Exam Score (0–100)", order=att_order, palette="Blues",
            )
        )

    with col2:
        real_badge(f"REAL-WORLD · UCI {uci_subject_choice.upper()} · Absences Count")
        st.pyplot(
            plot_scatter_trend(
                uci_df_f, "absences", "G3",
                f"UCI {uci_subject_choice}: School Absences vs. Final Grade",
                "Number of Absences", "Final Grade G3 (0–20)",
                color=PALETTE["danger"],
            )
        )
        abs_order = ["Zero (0)", "Low (1–5)", "Moderate (6–10)", "High (>10)"]
        st.pyplot(
            plot_grouped_box(
                uci_df_f, "absence_category", "G3",
                f"UCI {uci_subject_choice}: Grade by Absence Category",
                "Absence Category", "Final Grade G3 (0–20)", order=abs_order, palette="Reds",
            )
        )

    st.info(
        "**Note on scales:** The synthetic SPF dataset records percentage **Attendance** (60–100%), "
        "whereas real-world UCI 320 records raw **absence counts** (`0` to `75` in Math). "
        "They are compared conceptually without converting UCI absence counts into invented percentages."
    )


# ---------------------------------------------------------------------------
# 5. LIFESTYLE ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Lifestyle Analysis":
    st.header("Lifestyle & Behavioral Factors")
    st.warning(
        "**Data Transparency Gap:** Neither public dataset directly measures daily **smartphone screen-time minutes** "
        "or **social media usage hours**. Rather than fabricating those numbers, this page analyzes the genuine "
        "lifestyle variables present in each dataset (`Sleep_Hours`, `Physical_Activity`, `freetime`, `goout`, `Dalc`, `Walc`, `health`)."
    )

    c1, c2 = st.columns(2)
    with c1:
        synth_badge("SYNTHETIC BENCHMARK · Sleep & Physical Activity")
        st.pyplot(
            plot_grouped_box(
                spf_df_f, "sleep_category", "Exam_Score",
                "Exam Score by Sleep Duration Category",
                "Nightly Sleep Category", "Exam Score (0–100)",
                order=["Short (≤5h)", "Moderate (6–7h)", "Recommended (8h)", "Long (>8h)"],
                palette="Greens",
                caption="Near-zero correlation (r ≈ −0.017) in this synthetic benchmark.",
            )
        )
        st.pyplot(
            plot_grouped_box(
                spf_df_f, "Physical_Activity", "Exam_Score",
                "Exam Score by Weekly Physical Activity Hours",
                "Physical Activity (hrs/wk)", "Exam Score (0–100)", palette="GnBu",
            )
        )

    with c2:
        real_badge(f"REAL-WORLD · UCI {uci_subject_choice.upper()} · Social & Wellness")
        st.pyplot(
            plot_grouped_box(
                uci_df_f, "goout", "G3",
                f"UCI {uci_subject_choice}: Going Out with Friends vs. G3",
                "Going Out Frequency (1=Very Low, 5=Very High)", "Final Grade G3 (0–20)",
                palette="Purples",
            )
        )
        st.pyplot(
            plot_grouped_box(
                uci_df_f, "Walc", "G3",
                f"UCI {uci_subject_choice}: Weekend Alcohol Index vs. G3",
                "Weekend Alcohol (1=Very Low, 5=Very High)", "Final Grade G3 (0–20)",
                palette="Oranges",
            )
        )


# ---------------------------------------------------------------------------
# 6. STUDY HABITS
# ---------------------------------------------------------------------------
elif page == "Study Habits":
    st.header("Study Hours, Tutoring & Support")
    c1, c2 = st.columns(2)

    with c1:
        synth_badge("SYNTHETIC BENCHMARK · Weekly Hours Studied")
        st.pyplot(
            plot_scatter_trend(
                spf_df_f, "Hours_Studied", "Exam_Score",
                "Weekly Hours Studied vs. Exam Score",
                "Hours Studied / Week", "Exam Score (0–100)",
                color=PALETTE["secondary"],
            )
        )
        st.pyplot(
            plot_grouped_box(
                spf_df_f, "study_hours_category", "Exam_Score",
                "Exam Score by Study Hours Bracket",
                "Weekly Study Hours", "Exam Score (0–100)",
                order=["Low (≤12h)", "Moderate (13–20h)", "High (21–28h)", "Very High (>28h)"],
                palette="YlGnBu",
            )
        )

    with c2:
        real_badge(f"REAL-WORLD · UCI {uci_subject_choice.upper()} · Study Time Brackets")
        st.pyplot(
            plot_grouped_box(
                uci_df_f, "study_time_label", "G3",
                f"UCI {uci_subject_choice}: Final Grade by Weekly Study Time",
                "Weekly Study Time", "Final Grade G3 (0–20)",
                order=["<2 hrs/wk", "2–5 hrs/wk", "5–10 hrs/wk", ">10 hrs/wk"],
                palette="Blues",
            )
        )
        st.pyplot(
            plot_grouped_box(
                uci_df_f, "support_count", "G3",
                f"UCI {uci_subject_choice}: Grade by Number of Support Channels (0–3)",
                "Support Count (schoolsup + famsup + paid)", "Final Grade G3 (0–20)",
                palette="BuGn",
            )
        )


# ---------------------------------------------------------------------------
# 7. CORRELATION ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Correlation Analysis":
    st.header("Correlation & Statistical Association")
    ds_choice = st.radio(
        "Choose Dataset",
        [f"UCI {uci_subject_choice} (Real-World)", "Student Performance Factors (Synthetic CC0)"],
        horizontal=True,
    )
    method = st.selectbox("Correlation Method", ["pearson", "spearman"])

    if ds_choice.startswith("UCI"):
        cols = ["G3", "G1", "G2", "failures", "Medu", "Fedu", "studytime", "age", "goout", "Dalc", "Walc", "absences", "freetime", "health"]
        target = "G3"
        df_c = uci_df_f
        real_badge()
    else:
        cols = ["Exam_Score", "Attendance", "Hours_Studied", "Previous_Scores", "Tutoring_Sessions", "Physical_Activity", "Sleep_Hours"]
        target = "Exam_Score"
        df_c = spf_df_f
        synth_badge()

    st.pyplot(plot_correlation_heatmap(df_c, cols, f"{ds_choice} — {method.title()} Heatmap", method=method))

    st.subheader(f"Ranked Correlations vs. `{target}`")
    behav_cols = [c for c in cols if c not in {target, "G1", "G2"}]
    corr_tbl = correlation_with_target(df_c, target, behav_cols)
    st.dataframe(corr_tbl, use_container_width=True, hide_index=True)

    st.subheader("Interactive Feature Scatter Explorer")
    x_pick = st.selectbox("X-axis feature", [c for c in cols if c != target], index=0)
    st.pyplot(plot_scatter_trend(df_c, x_pick, target, f"{x_pick} vs. {target}", x_pick, target))


# ---------------------------------------------------------------------------
# 8. MACHINE LEARNING
# ---------------------------------------------------------------------------
elif page == "Machine Learning":
    st.header("Machine Learning Models & Evaluation")
    if METRICS is None:
        st.error("Model metrics JSON not found. Run `python -m src.model_training` first.")
        st.stop()

    task_labels = {
        "uci_math_early_reg": "UCI Math — Early-Warning Regression (NO G1/G2, Real-World)",
        "uci_math_progress_reg": "UCI Math — Progress-Aware Regression (WITH G1/G2, Real-World)",
        "uci_math_early_clf": "UCI Math — Pass/Fail Classification (NO G1/G2, Real-World)",
        "spf_exam_reg": "SPF Benchmark — Exam Score Regression (Synthetic CC0)",
        "spf_attention_clf": "SPF Benchmark — Needs-Attention Classification (Synthetic CC0)",
    }
    task_id = st.selectbox("Select Modeling Experiment", list(task_labels.keys()), format_func=lambda k: task_labels[k])
    info = METRICS[task_id]

    if task_id.startswith("uci"):
        real_badge("REAL-WORLD · UCI MATH (n=395)")
    else:
        synth_badge("SYNTHETIC BENCHMARK · SPF (n=6,607)")

    st.markdown(f"**Best Model:** `{info['best_model']}` · **Train:** `{info['n_train']}` rows · **Test:** `{info['n_test']}` rows")
    m_df = pd.DataFrame(info["metrics"])
    st.dataframe(m_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    if info["task_type"] == "regression":
        with c1:
            st.pyplot(plot_model_comparison(m_df, "Test_R2", "Held-Out Test R² Score Comparison"))
        with c2:
            pred_path = MODELS_DIR / f"{task_id}_test_preds.csv"
            if pred_path.exists():
                p_df = pd.read_csv(pred_path)
                unit = "Grade (0–20)" if task_id.startswith("uci") else "Exam Score (0–100)"
                st.pyplot(plot_actual_vs_predicted(p_df["y_true"], p_df["y_pred"], info["best_model"], unit))
    else:
        with c1:
            st.pyplot(plot_model_comparison(m_df, "Test_F1", "Held-Out Test F1-Score Comparison"))
        with c2:
            cm = np.array(info["confusion_matrices"][info["best_model"]])
            st.pyplot(plot_confusion_matrix_fig(cm, info["labels"], f"Confusion Matrix — {info['best_model']}"))

    imp_path = MODELS_DIR / f"{task_id}_importance.csv"
    if imp_path.exists():
        st.subheader("Top Feature Importances / Absolute Coefficients")
        st.pyplot(plot_feature_importance(pd.read_csv(imp_path), f"{task_labels[task_id]} — Feature Importance"))

    st.caption(
        "All preprocessing (imputation, scaling, one-hot encoding) sits inside Scikit-learn `Pipeline` / "
        "`ColumnTransformer` objects fit strictly on training folds to prevent data leakage."
    )


# ---------------------------------------------------------------------------
# 9. PERFORMANCE PREDICTOR
# ---------------------------------------------------------------------------
elif page == "Performance Predictor":
    st.header("Experimental Student Performance Predictor")
    st.warning(
        "**Disclaimer:** This tool runs saved Scikit-learn models trained on historical/synthetic datasets. "
        "Predictions are **experimental estimates only**, never guaranteed future academic outcomes."
    )

    mode = st.radio(
        "Choose Prediction Model",
        [
            "SPF Benchmark Model (Study Hours, Attendance, Sleep, etc. — Synthetic CC0)",
            "UCI Math Early-Warning Model (Pre-Exam Factors Only — Real-World)",
            "UCI Math Progress-Aware Model (Includes G1 & G2 Grades — Real-World)",
        ],
    )

    if mode.startswith("SPF"):
        synth_badge()
        with st.form("spf_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                hours = st.slider("Weekly Hours Studied", 1, 45, 20)
                attendance = st.slider("Attendance (%)", 50, 100, 85)
                sleep = st.slider("Sleep Hours / Night", 4, 10, 7)
                prev_scores = st.slider("Previous Exam Score", 40, 100, 75)
                tutoring = st.slider("Monthly Tutoring Sessions", 0, 8, 1)
                phys = st.slider("Physical Activity (hrs/wk)", 0, 10, 3)
            with c2:
                parent_inv = st.selectbox("Parental Involvement", ["Low", "Medium", "High"], index=1)
                resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"], index=1)
                extra = st.selectbox("Extracurricular Activities", ["Yes", "No"], index=0)
                motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"], index=1)
                internet = st.selectbox("Internet Access", ["Yes", "No"], index=0)
                income = st.selectbox("Family Income", ["Low", "Medium", "High"], index=1)
            with c3:
                teacher = st.selectbox("Teacher Quality", ["Low", "Medium", "High"], index=1)
                school_type = st.selectbox("School Type", ["Public", "Private"], index=0)
                peer = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"], index=0)
                ld = st.selectbox("Learning Disabilities", ["No", "Yes"], index=0)
                parent_edu = st.selectbox("Parental Education Level", ["High School", "College", "Postgraduate"], index=1)
                dist = st.selectbox("Distance from Home", ["Near", "Moderate", "Far"], index=0)
                gender = st.selectbox("Gender", ["Male", "Female"], index=0)
            submitted = st.form_submit_button("Predict Exam Score", type="primary")

        if submitted:
            payload = {
                "Hours_Studied": hours, "Attendance": attendance, "Sleep_Hours": sleep,
                "Previous_Scores": prev_scores, "Tutoring_Sessions": tutoring, "Physical_Activity": phys,
                "Parental_Involvement": parent_inv, "Access_to_Resources": resources,
                "Extracurricular_Activities": extra, "Motivation_Level": motivation,
                "Internet_Access": internet, "Family_Income": income, "Teacher_Quality": teacher,
                "School_Type": school_type, "Peer_Influence": peer, "Learning_Disabilities": ld,
                "Parental_Education_Level": parent_edu, "Distance_from_Home": dist, "Gender": gender,
            }
            try:
                res = predict_spf_performance(payload)
                st.markdown(
                    f"""
                    <div class="pred-card">
                        <h3 style="margin-top:0;">Predicted Exam Score: {res['predicted_exam_score']} / 100</h3>
                        <p><strong>Performance Band:</strong> {res['performance_band']}<br/>
                        <strong>Estimated "Needs Attention (≤64)" Probability:</strong> {res['needs_attention_probability']}%</p>
                        <small style="color:#64748B;">{res['dataset_note']}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    else:
        include_g = "Progress-Aware" in mode
        real_badge("REAL-WORLD · UCI MATH (n=395)")
        with st.form("uci_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Age", 15, 22, 17)
                studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4], index=1, format_func=lambda x: {1: "<2h", 2: "2–5h", 3: "5–10h", 4: ">10h"}[x])
                failures = st.slider("Past Class Failures", 0, 3, 0)
                absences = st.slider("Absences", 0, 75, 4)
                traveltime = st.selectbox("Travel Time", [1, 2, 3, 4], index=0, format_func=lambda x: {1: "<15m", 2: "15–30m", 3: "30–60m", 4: ">60m"}[x])
                medu = st.slider("Mother's Education (0–4)", 0, 4, 2)
                fedu = st.slider("Father's Education (0–4)", 0, 4, 2)
            with c2:
                famrel = st.slider("Family Relationship (1–5)", 1, 5, 4)
                freetime = st.slider("Free Time (1–5)", 1, 5, 3)
                goout = st.slider("Going Out with Friends (1–5)", 1, 5, 3)
                dalc = st.slider("Workday Alcohol (1–5)", 1, 5, 1)
                walc = st.slider("Weekend Alcohol (1–5)", 1, 5, 1)
                health = st.slider("Health Status (1–5)", 1, 5, 3)
                if include_g:
                    g1 = st.slider("G1 — First Period Grade (0–20)", 0, 20, 12)
                    g2 = st.slider("G2 — Second Period Grade (0–20)", 0, 20, 12)
            with c3:
                school = st.selectbox("School", ["GP", "MS"])
                sex = st.selectbox("Sex", ["F", "M"])
                address = st.selectbox("Home Address", ["U", "R"])
                famsize = st.selectbox("Family Size", ["GT3", "LE3"])
                pstatus = st.selectbox("Parents Status", ["T", "A"])
                mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"], index=2)
                fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"], index=2)
                reason = st.selectbox("Reason for School", ["course", "home", "reputation", "other"])
                guardian = st.selectbox("Guardian", ["mother", "father", "other"])
                schoolsup = st.selectbox("School Support", ["no", "yes"])
                famsup = st.selectbox("Family Support", ["yes", "no"])
                paid = st.selectbox("Extra Paid Math Classes", ["no", "yes"])
                activities = st.selectbox("Extracurricular Activities", ["yes", "no"])
                nursery = st.selectbox("Attended Nursery", ["yes", "no"])
                higher = st.selectbox("Wants Higher Education", ["yes", "no"])
                internet = st.selectbox("Internet at Home", ["yes", "no"])
                romantic = st.selectbox("Romantic Relationship", ["no", "yes"])
            submitted_u = st.form_submit_button("Predict Math Final Grade (G3)", type="primary")

        if submitted_u:
            payload = {
                "age": age, "Medu": medu, "Fedu": fedu, "traveltime": traveltime,
                "studytime": studytime, "failures": failures, "famrel": famrel,
                "freetime": freetime, "goout": goout, "Dalc": dalc, "Walc": walc,
                "health": health, "absences": absences, "school": school, "sex": sex,
                "address": address, "famsize": famsize, "Pstatus": pstatus,
                "Mjob": mjob, "Fjob": fjob, "reason": reason, "guardian": guardian,
                "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
                "activities": activities, "nursery": nursery, "higher": higher,
                "internet": internet, "romantic": romantic,
            }
            if include_g:
                payload["G1"] = g1
                payload["G2"] = g2
            try:
                res = predict_uci_math_performance(payload, include_prior_grades=include_g)
                prob_line = (
                    f"<br/><strong>Estimated Pass Probability (G3 ≥ 10):</strong> {res['pass_probability']}%"
                    if "pass_probability" in res else ""
                )
                st.markdown(
                    f"""
                    <div class="pred-card">
                        <h3 style="margin-top:0;">Predicted Math Grade (G3): {res['predicted_g3']} / 20 ({res['predicted_pct']}%)</h3>
                        <p><strong>Outcome Estimate:</strong> {res['pass_estimate']}{prob_line}</p>
                        <small style="color:#64748B;">{res['dataset_note']}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Prediction error: {exc}")


# ---------------------------------------------------------------------------
# 10. DATASET EXPLORER
# ---------------------------------------------------------------------------
elif page == "Dataset Explorer":
    st.header("Dataset Explorer & Download")
    ds_pick = st.selectbox(
        "Select Processed Dataset",
        ["uci_math", "uci_por", "uci_paired", "spf"],
        format_func=lambda k: {
            "uci_math": "UCI Mathematics (Real-world, n=395)",
            "uci_por": "UCI Portuguese (Real-world, n=649)",
            "uci_paired": "UCI Paired Students (Real-world, n=382)",
            "spf": "Student Performance Factors (Synthetic CC0, n=6,607)",
        }[k],
    )
    explore_df = DATA[ds_pick]
    if ds_pick.startswith("uci"):
        real_badge()
    else:
        synth_badge()

    col_sel = st.multiselect("Columns to display", options=list(explore_df.columns), default=list(explore_df.columns[:10]))
    if col_sel:
        st.dataframe(explore_df[col_sel].head(250), use_container_width=True)
        num_sel = [c for c in col_sel if pd.api.types.is_numeric_dtype(explore_df[c])]
        if num_sel:
            st.subheader("Descriptive Statistics (Selected Numeric Columns)")
            st.dataframe(descriptive_summary(explore_df, num_sel), use_container_width=True, hide_index=True)

        csv_bytes = explore_df[col_sel].to_csv(index=False).encode("utf-8")
        st.download_button("Download Filtered View as CSV", csv_bytes, file_name=f"{ds_pick}_view.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# 11. ABOUT PROJECT
# ---------------------------------------------------------------------------
elif page == "About Project":
    st.header("About Student Performance Analytics")
    st.markdown(
        """
        **Student Performance Analytics – Understanding the Factors Behind Academic Success** is an end-to-end
        Data Science portfolio project developed with Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy,
        Scikit-learn, Joblib, Jupyter Notebooks, and Streamlit.

        ### Dataset Sources & Licenses
        1. **UCI Student Performance Dataset (ID: 320)** — *Real-world*, Cortez & Silva (2008), **CC BY 4.0**
           - `student-mat.csv` (Mathematics, 395 × 33)
           - `student-por.csv` (Portuguese, 649 × 33)
           - 382 paired students overlap legitimately via official `student-merge.R` keys
        2. **Student Performance Factors (`StudentPerformanceFactors.csv`)** — *Synthetic benchmark*, Kaggle `lainguyn123`, **CC0 1.0 Public Domain**
           - 6,607 rows × 20 columns; explicitly labeled synthetic everywhere

        ### Key Principles & Limitations
        - **Never merge unrelated populations:** Real-world UCI and synthetic SPF datasets are kept strictly separate.
        - **Correlation ≠ causation:** Insights reflect statistical associations, not causal proof.
        - **Honest data gaps:** Daily smartphone/social-media screen time minutes and daily revision logs are not present in either dataset and are not fabricated.
        - **Leakage-free modeling:** All preprocessing runs inside Scikit-learn `Pipeline` / `ColumnTransformer` objects fit strictly on training folds.
        - **Transparent ownership:** Project owner and developer: **Daksh Parmar** ([GitHub @Daksh2477](https://github.com/Daksh2477)), built with AI development assistance.
        """
    )
