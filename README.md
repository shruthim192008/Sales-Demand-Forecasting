# Sales & Demand Forecasting for Businesses

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-13%20passed-2A9D8F.svg)](tests/)
[![Future Interns](https://img.shields.io/badge/Future%20Interns-ML%20Task%201%20(2026)-1B365D.svg)](https://futureinterns.com/machine-learning-task-1-2026/)

An end-to-end, leak-free **Sales & Demand Forecasting** system built for **Future Interns — Machine Learning Task 1 (2026)**. Designed for a **retail store manager or business owner**, this project pairs rigorous time-series benchmarking with plain-English planning insights covering **inventory, cash flow, staffing, margins, and returns**.

---

## Key Results at a Glance

| Metric | Result |
| :--- | :--- |
| **Dataset** | Sample Superstore (`2015-01-03` to `2018-12-30` — 4 full years, **9,993** cleaned order lines, **\$2.30M** gross sales) |
| **Data Audit Catch** | Split **806** concatenated `People` + `Returns` rows cleanly; removed **1** duplicate; flagged **800** returned order lines (**\$180.5K**, 7.86%) |
| **Best Monthly Model** | **`SARIMA(0,1,1)(0,1,1,12)`** — **21.3% WMAPE** (**\$13.0K MAE**, **+\$1.4K Bias**) on unseen 2018 holdout; **20.9% CV WMAPE** |
| **Best Weekly Model** | **`RidgeCalendar`** — **33.6% CV WMAPE**, **21.7% holdout WMAPE** (**\$4.7K MAE**), beating tree & SeasonalNaive baselines |
| **Next 6-Month Forecast (`Jan–Jun 2019`)** | **\$346,124 expected** *(80% planning range: **\$225,402 – \$466,847**)* |
| **Next 12-Week Forecast (`Jan 6–Mar 24`)** | **\$136,573 expected** *(80% planning range: **\$46,739 – \$226,406**)* |
| **Standout Business Finding** | Nov–Dec average **+77% above** typical months; **Furniture** earns just **2.5% margin** vs. **17.4%** Tech; **West** accounts for **59.5%** of all returned revenue (**14.8%** return rate) |

---

## Preview of Forecast & Insights

![Future 6-Month Forecast](outputs/figures/07_future_forecast.png)

![Seasonality Heatmap](outputs/figures/02_seasonality_heatmap.png)

![Model Benchmarking](outputs/figures/04_model_comparison.png)

![Category & Region Breakdown](outputs/figures/03_category_region_breakdown.png)

*(All 8 high-DPI charts live in [`outputs/figures/`](outputs/figures/). Open [`reports/dashboard.html`](reports/dashboard.html) in any browser for an interactive executive view.)*

---

## Model Benchmarking Summary

### Monthly Forecast (48 complete months — 12-month unseen holdout + expanding-origin CV)

| Model | Holdout WMAPE ↓ | Holdout MAE | Holdout Bias | Expanding CV WMAPE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **`SARIMA` ★ Selected** | **21.28%** | **\$13,004** | **+\$1,428** | **20.87%** |
| `HoltWinters` | 22.47% | \$13,729 | -\$12,256 | 21.58% |
| `RidgeCalendar` | 23.43% | \$14,315 | -\$7,327 | 25.34% |
| `RidgeLag` *(recursive)* | 24.37% | \$14,892 | +\$8,652 | 25.14% |
| `SeasonalNaive` *(baseline)* | 25.32% | \$15,468 | -\$10,334 | 25.27% |
| `Naive` *(baseline)* | 64.60% | \$39,473 | +\$35,898 | 56.74% |

### Weekly Forecast (208 complete Mon–Sun weeks — 12-week holdout + expanding-origin CV)

| Model | Holdout WMAPE ↓ | Holdout MAE | Holdout Bias | Expanding CV WMAPE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **`RidgeCalendar` ★ Selected** | **21.70%** | **\$4,670** | **-\$2,147** | **33.59%** |
| `ARIMAX_Fourier` | 21.10% | \$4,540 | -\$1,701 | 37.83% |
| `RidgeLag` *(recursive)* | 25.41% | \$5,467 | +\$251 | 35.23% |
| `RandomForest` *(recursive)* | 24.39% | \$5,247 | -\$2,000 | 38.45% |
| `HistGBR` *(recursive)* | 25.78% | \$5,547 | -\$1,634 | 41.02% |
| `HoltWinters` | 30.31% | \$6,521 | -\$1,278 | 44.71% |
| `SeasonalNaive` *(baseline)* | 35.06% | \$7,545 | -\$4,275 | 48.88% |
| `Naive` *(baseline)* | 25.50% | \$5,487 | +\$338 | 59.93% |

*Methodological highlights:* chronological splits only, hard `y.shift(1)` leakage barriers, **recursive multi-step forecasting** for lag-based ML models (zero peeking at `y_test`), boundary-week trimming (4 partial edge rows removed), non-negative clipped prediction intervals, and **bottom-up category reconciliation**.

---

## Repository Structure

```text
Sales-Demand-Forecasting/
├── data/
│   ├── raw/                     # Superstore CSV (included for offline reproducibility)
│   └── processed/               # Cleaned orders, split People/Returns, weekly & monthly series
├── notebooks/
│   └── sales_forecasting.ipynb  # Executed walkthrough importing directly from src/
├── src/
│   ├── config.py                # Paths, horizons, CV settings, seeds
│   ├── download_data.py         # Mirror downloader + schema/encoding validator
│   ├── data_prep.py             # Sheet splitting, cleaning, outlier/return audit, aggregation
│   ├── features.py              # Leak-free monthly & weekly features
│   ├── models.py                # Baselines, ETS, SARIMA/Fourier-ARIMAX, Ridge, RF, HistGBR
│   ├── evaluate.py              # WMAPE/MAE/RMSE/Bias/Coverage, expanding CV, reconciliation
│   ├── visualize.py             # 8 publication-quality stakeholder charts (300 DPI)
│   └── pipeline.py              # Single CLI entrypoint reproducing all artifacts
├── outputs/
│   ├── figures/                 # 8 stakeholder-ready PNG charts
│   ├── forecasts/               # Monthly 6m, weekly 12w, category & holdout prediction CSVs
│   ├── metrics/                 # Holdout, CV, reconciliation & selected-model JSON/CSV
│   └── bi_exports/              # Power BI / Tableau-ready flat table
├── reports/
│   ├── executive_summary.md     # Plain-English business briefing & action plan
│   └── dashboard.html           # Interactive zero-dependency HTML forecast dashboard
├── tests/
│   ├── test_data_prep.py        # cp1252 fallback, embedded sheets, boundary trim tests
│   ├── test_features.py         # Hard future-perturbation leakage tests
│   └── test_models.py           # Chronological split, recursive isolation, interval invariants
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated unit & leakage tests
pytest -v

# 3. Reproduce the full pipeline (clean -> CV -> forecast -> BI export -> 8 PNGs)
python -m src.pipeline

# 4. (Optional) Open the interactive executive dashboard
open reports/dashboard.html   # or double-click in your file manager
```

---

## Business Recommendations (Summary)

Full details live in [`reports/executive_summary.md`](reports/executive_summary.md):
* **Inventory:** Pre-position stock ahead of the **March rebound (\$72.9K expected, +91% over Feb)** and begin Q4 holiday procurement by September/October (**+77% peak lift in Nov–Dec**).
* **Profitability:** Audit discounting on **Furniture** (**\$742K revenue but only 2.5% margin** vs. **17.4%** for Technology).
* **Returns:** Investigate the **West region's 14.8% return rate (\$107.5K)** — responsible for nearly **60%** of total company returns.
* **Cash Flow:** Anchor fixed spending to the **80% lower bound (\$225K H1)** rather than the expected midpoint (**\$346K**).

---

## LinkedIn Showcase Post Draft

> Just completed **Task 1 of the Future Interns Machine Learning Internship (2026)**: an end-to-end **Sales & Demand Forecasting** system built for retail business planning!  
>  
> Rather than chasing black-box accuracy alone, I focused on real business decisions — inventory planning, cash flow, staffing, margins, and returns:  
> • Cleaned 10,800 raw rows (uncovered & split 806 concatenated `People` + `Returns` rows, trimmed partial boundary weeks)  
> • Built leak-free lag/seasonal features verified by automated `pytest` leakage tests and recursive multi-step forecasting  
> • Benchmarked baselines, Holt-Winters, SARIMA, Ridge, Random Forest & Gradient Boosting across chronological holdouts + expanding-origin CV  
> • Key result: **SARIMA** cut monthly error vs. Seasonal Naive (**21.3% vs. 25.3% WMAPE**, ±\$13K/mo MAE, near-zero bias) and projected **\$346K revenue for Jan–Jun 2019** (80% range: **\$225K–\$467K**)  
> • Bonus business insights: **Nov–Dec surge +77%** above average, **Furniture earns only 2.5% margin**, and the **West region accounts for 59.5% of all returned sales (14.8% return rate)**  
>  
> Full reproducible code, executed notebook, Power BI-ready exports, and interactive dashboard on GitHub: `https://github.com/shruthim192008/Sales-Demand-Forecasting`  
>  
> Thanks **Future Interns** (`https://www.linkedin.com/company/future-interns/`) for a practical, business-first ML challenge! #MachineLearning #DataScience #TimeSeriesForecasting #FutureInterns #RetailAnalytics #Python
