"""Central project configuration and paths.

All paths are resolved relative to the repository root so the codebase runs
portably on any machine without hardcoded absolute paths.
"""

from pathlib import Path

# Repository root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

UCI_RAW_DIR = RAW_DATA_DIR / "uci_student_performance"
UCI_MATH_RAW = UCI_RAW_DIR / "student-mat.csv"
UCI_POR_RAW = UCI_RAW_DIR / "student-por.csv"

SPF_RAW_DIR = RAW_DATA_DIR / "student_performance_factors"
SPF_RAW = SPF_RAW_DIR / "StudentPerformanceFactors.csv"

# Processed data files
UCI_MATH_PROCESSED = PROCESSED_DATA_DIR / "uci_math_clean.csv"
UCI_POR_PROCESSED = PROCESSED_DATA_DIR / "uci_por_clean.csv"
UCI_PAIRED_PROCESSED = PROCESSED_DATA_DIR / "uci_paired_students.csv"
SPF_PROCESSED = PROCESSED_DATA_DIR / "spf_clean.csv"

# Artifacts directories
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"
DOCS_DIR = PROJECT_ROOT / "docs"

# Official UCI 320 merge keys from student-merge.R (identifies 382 paired students)
UCI_MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

# Readable labels for UCI ordinal study time codes
STUDY_TIME_LABELS = {
    1: "<2 hrs/wk",
    2: "2–5 hrs/wk",
    3: "5–10 hrs/wk",
    4: ">10 hrs/wk",
}

TRAVEL_TIME_LABELS = {
    1: "<15 min",
    2: "15–30 min",
    3: "30–60 min",
    4: ">60 min",
}

# Consistent colorblind-friendly palette across notebooks & Streamlit dashboard
PALETTE = {
    "primary": "#1D4E89",      # Deep Slate Blue
    "secondary": "#00A896",    # Teal
    "accent": "#F4A261",       # Warm Amber
    "danger": "#E76F51",       # Coral Red
    "neutral": "#64748B",      # Cool Gray
    "dark": "#0F172A",         # Charcoal
    "light_bg": "#F8FAFC",     # Soft Off-White
    "math": "#1D4E89",
    "portuguese": "#00A896",
    "pass": "#2A9D8F",
    "fail": "#E76F51",
}

RANDOM_STATE = 42
