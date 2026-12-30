"""Centralized configuration for paths, horizons, splits, and reproducibility."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "superstore.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"
METRICS_DIR = OUTPUTS_DIR / "metrics"
BI_EXPORTS_DIR = OUTPUTS_DIR / "bi_exports"

REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RANDOM_STATE = 42

# Public mirrors for Tableau's classic Sample - Superstore dataset
SUPERSTORE_MIRROR_URLS = [
    "https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv",
    "https://raw.githubusercontent.com/nileshely/SuperStore-Dataset-2019-2022/main/Superstore.csv",
]

REQUIRED_RAW_COLUMNS = [
    "Order Date",
    "Ship Date",
    "Category",
    "Sub-Category",
    "Region",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]

# Forecasting & validation horizons
MONTHLY_FREQ = "MS"
WEEKLY_FREQ = "W-SUN"

MONTHLY_TEST_SIZE = 12
WEEKLY_TEST_SIZE = 12

MONTHLY_HORIZON = 6
WEEKLY_HORIZON = 12

# Expanding-origin cross-validation parameters
MONTHLY_CV_MIN_TRAIN = 24
MONTHLY_CV_HORIZON = 6
MONTHLY_CV_STEP = 3

WEEKLY_CV_MIN_TRAIN = 104
WEEKLY_CV_HORIZON = 12
WEEKLY_CV_STEP = 12

CATEGORIES = ["Technology", "Furniture", "Office Supplies"]

for _d in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    FORECASTS_DIR,
    METRICS_DIR,
    BI_EXPORTS_DIR,
    REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)
