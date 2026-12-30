"""End-to-end reproducible CLI pipeline for Sales & Demand Forecasting."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.config import (
    BI_EXPORTS_DIR,
    CATEGORIES,
    FIGURES_DIR,
    FORECASTS_DIR,
    METRICS_DIR,
    MONTHLY_CV_HORIZON,
    MONTHLY_CV_MIN_TRAIN,
    MONTHLY_CV_STEP,
    MONTHLY_FREQ,
    MONTHLY_HORIZON,
    MONTHLY_TEST_SIZE,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    WEEKLY_CV_HORIZON,
    WEEKLY_CV_MIN_TRAIN,
    WEEKLY_CV_STEP,
    WEEKLY_FREQ,
    WEEKLY_HORIZON,
    WEEKLY_TEST_SIZE,
)
from src.data_prep import prepare_all_datasets
from src.download_data import download_superstore
from src.evaluate import (
    benchmark_holdout,
    compute_metrics,
    expanding_window_cv,
    reconcile_bottom_up,
    select_best_model,
)
from src.models import MONTHLY_MODELS, WEEKLY_MODELS, ForecastResult
from src.visualize import (
    plot_category_forecasts,
    plot_category_region_breakdown,
    plot_error_analysis,
    plot_future_forecast,
    plot_historical_sales_trend,
    plot_model_comparison,
    plot_seasonality_heatmap,
    plot_test_actual_vs_predicted,
)


def _to_series(df: pd.DataFrame, value_col: str = "sales") -> pd.Series:
    d = df.sort_values("date")
    return pd.Series(d[value_col].astype(float).values, index=pd.DatetimeIndex(d["date"]), name=value_col)


def _build_bi_records(
    granularity: str,
    segment: str,
    history: pd.Series,
    test: pd.Series,
    test_fc: ForecastResult,
    future_fc: ForecastResult,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dt, val in history.items():
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "granularity": granularity,
                "segment": segment,
                "record_type": "actual",
                "model": test_fc.model_name,
                "actual": round(float(val), 2),
                "predicted": None,
                "lower_80": None,
                "upper_80": None,
                "lower_95": None,
                "upper_95": None,
            }
        )
    for i, dt in enumerate(test.index):
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "granularity": granularity,
                "segment": segment,
                "record_type": "test_prediction",
                "model": test_fc.model_name,
                "actual": round(float(test.iloc[i]), 2),
                "predicted": round(float(test_fc.yhat[i]), 2),
                "lower_80": round(float(test_fc.lower_80[i]), 2),
                "upper_80": round(float(test_fc.upper_80[i]), 2),
                "lower_95": round(float(test_fc.lower_95[i]), 2),
                "upper_95": round(float(test_fc.upper_95[i]), 2),
            }
        )
    for i, dt in enumerate(future_fc.index):
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "granularity": granularity,
                "segment": segment,
                "record_type": "forecast",
                "model": future_fc.model_name,
                "actual": None,
                "predicted": round(float(future_fc.yhat[i]), 2),
                "lower_80": round(float(future_fc.lower_80[i]), 2),
                "upper_80": round(float(future_fc.upper_80[i]), 2),
                "lower_95": round(float(future_fc.lower_95[i]), 2),
                "upper_95": round(float(future_fc.upper_95[i]), 2),
            }
        )
    return rows


def run_pipeline() -> dict[str, Any]:
    print("=== [1/6] Ensuring dataset is downloaded and validated ===")
    download_superstore(RAW_DATA_PATH)

    print("=== [2/6] Cleaning & aggregating monthly/weekly series ===")
    clean_summary = prepare_all_datasets(RAW_DATA_PATH, PROCESSED_DATA_DIR)

    cleaned_df = pd.read_csv(PROCESSED_DATA_DIR / "superstore_cleaned.csv", parse_dates=["order_date", "ship_date"])
    monthly_total_df = pd.read_csv(PROCESSED_DATA_DIR / "monthly_total.csv", parse_dates=["date"])
    monthly_cat_df = pd.read_csv(PROCESSED_DATA_DIR / "monthly_by_category.csv", parse_dates=["date"])
    weekly_total_df = pd.read_csv(PROCESSED_DATA_DIR / "weekly_total.csv", parse_dates=["date"])

    m_series = _to_series(monthly_total_df)
    w_series = _to_series(weekly_total_df)

    print("=== [3/6] Benchmarking Monthly & Weekly models (holdout + expanding-origin CV) ===")
    m_comp, m_results, m_train, m_test = benchmark_holdout(m_series, MONTHLY_MODELS, MONTHLY_FREQ, MONTHLY_TEST_SIZE)
    m_cv = expanding_window_cv(
        m_series, MONTHLY_MODELS, MONTHLY_FREQ, MONTHLY_CV_MIN_TRAIN, MONTHLY_CV_HORIZON, MONTHLY_CV_STEP
    )
    best_monthly_name = select_best_model(m_comp, m_cv)
    print(f"Selected monthly model: {best_monthly_name}")

    w_comp, w_results, w_train, w_test = benchmark_holdout(w_series, WEEKLY_MODELS, WEEKLY_FREQ, WEEKLY_TEST_SIZE)
    w_cv = expanding_window_cv(
        w_series, WEEKLY_MODELS, WEEKLY_FREQ, WEEKLY_CV_MIN_TRAIN, WEEKLY_CV_HORIZON, WEEKLY_CV_STEP
    )
    best_weekly_name = select_best_model(w_comp, w_cv)
    print(f"Selected weekly model:  {best_weekly_name}")

    # Persist metrics
    m_cv_summary = (
        m_cv.groupby("model", as_index=False)[["MAE", "RMSE", "WMAPE_pct", "Bias"]]
        .mean()
        .round(2)
        .sort_values("WMAPE_pct")
    )
    w_cv_summary = (
        w_cv.groupby("model", as_index=False)[["MAE", "RMSE", "WMAPE_pct", "Bias"]]
        .mean()
        .round(2)
        .sort_values("WMAPE_pct")
    )

    m_comp.to_csv(METRICS_DIR / "model_comparison_monthly.csv", index=False)
    w_comp.to_csv(METRICS_DIR / "model_comparison_weekly.csv", index=False)
    m_cv.to_csv(METRICS_DIR / "cv_folds_monthly.csv", index=False)
    w_cv.to_csv(METRICS_DIR / "cv_folds_weekly.csv", index=False)
    m_cv_summary.to_csv(METRICS_DIR / "cv_summary_monthly.csv", index=False)
    w_cv_summary.to_csv(METRICS_DIR / "cv_summary_weekly.csv", index=False)

    print("=== [4/6] Category-level forecasting & bottom-up reconciliation ===")
    cat_history: dict[str, pd.Series] = {}
    cat_test_fcs: dict[str, ForecastResult] = {}
    cat_future_fcs: dict[str, ForecastResult] = {}
    cat_selected: dict[str, dict[str, Any]] = {}
    bi_rows: list[dict[str, Any]] = []

    for cat in CATEGORIES:
        sub_df = monthly_cat_df[monthly_cat_df["category"] == cat]
        s_cat = _to_series(sub_df)
        cat_history[cat] = s_cat
        c_comp, c_res, c_train, c_test = benchmark_holdout(s_cat, MONTHLY_MODELS, MONTHLY_FREQ, MONTHLY_TEST_SIZE)
        c_cv = expanding_window_cv(
            s_cat, MONTHLY_MODELS, MONTHLY_FREQ, MONTHLY_CV_MIN_TRAIN, MONTHLY_CV_HORIZON, MONTHLY_CV_STEP
        )
        c_best = select_best_model(c_comp, c_cv)
        c_fc_test = c_res[c_best]
        c_fc_future = MONTHLY_MODELS[c_best](s_cat, MONTHLY_HORIZON, MONTHLY_FREQ)
        cat_test_fcs[cat] = c_fc_test
        cat_future_fcs[cat] = c_fc_future
        best_row = c_comp[c_comp["model"] == c_best].iloc[0].to_dict()
        cat_selected[cat] = {
            "model": c_best,
            "holdout_metrics": best_row,
            "future_6m_total_usd": round(float(c_fc_future.yhat.sum()), 2),
        }
        bi_rows.extend(_build_bi_records("monthly", cat, s_cat, c_test, c_fc_test, c_fc_future))
        print(f"  Category '{cat}': {c_best} (holdout WMAPE={best_row['WMAPE_pct']}%)")

    # Refit winning total models on ALL historical data for final future forecasts
    m_future_fc = MONTHLY_MODELS[best_monthly_name](m_series, MONTHLY_HORIZON, MONTHLY_FREQ)
    w_future_fc = WEEKLY_MODELS[best_weekly_name](w_series, WEEKLY_HORIZON, WEEKLY_FREQ)

    # Bottom-up reconciliation on holdout and on future 6-month forecast
    rec_test_df, rec_test_summary = reconcile_bottom_up(
        direct_total_fc=m_results[best_monthly_name].yhat,
        category_forecasts={c: cat_test_fcs[c].yhat for c in CATEGORIES},
        test_total=m_test.values,
    )
    rec_test_df.insert(0, "date", m_test.index.strftime("%Y-%m-%d"))

    rec_fut_df, rec_fut_summary = reconcile_bottom_up(
        direct_total_fc=m_future_fc.yhat,
        category_forecasts={c: cat_future_fcs[c].yhat for c in CATEGORIES},
        test_total=None,
    )
    rec_fut_df.insert(0, "date", m_future_fc.index.strftime("%Y-%m-%d"))

    rec_test_df.to_csv(METRICS_DIR / "category_reconciliation_test.csv", index=False)
    rec_fut_df.to_csv(METRICS_DIR / "category_reconciliation_future.csv", index=False)

    print("=== [5/6] Exporting forecasts & Power BI / Tableau table ===")
    m_future_df = m_future_fc.to_frame()
    w_future_df = w_future_fc.to_frame()
    m_test_df = m_results[best_monthly_name].to_frame()
    m_test_df["actual"] = m_test.values

    cat_future_frames = []
    for cat in CATEGORIES:
        f = cat_future_fcs[cat].to_frame()
        f.insert(1, "category", cat)
        cat_future_frames.append(f)
    cat_future_all = pd.concat(cat_future_frames, ignore_index=True)

    m_future_df.to_csv(FORECASTS_DIR / "monthly_forecast_6m.csv", index=False)
    w_future_df.to_csv(FORECASTS_DIR / "weekly_forecast_12w.csv", index=False)
    m_test_df.to_csv(FORECASTS_DIR / "monthly_test_predictions.csv", index=False)
    cat_future_all.to_csv(FORECASTS_DIR / "monthly_category_forecast_6m.csv", index=False)

    bi_rows.extend(_build_bi_records("monthly", "Total", m_series, m_test, m_results[best_monthly_name], m_future_fc))
    bi_rows.extend(_build_bi_records("weekly", "Total", w_series, w_test, w_results[best_weekly_name], w_future_fc))
    pd.DataFrame(bi_rows).to_csv(BI_EXPORTS_DIR / "forecast_dashboard_table.csv", index=False)

    m_best_metrics = compute_metrics(
        m_test.values,
        m_results[best_monthly_name].yhat,
        m_results[best_monthly_name].lower_80,
        m_results[best_monthly_name].upper_80,
        m_results[best_monthly_name].lower_95,
        m_results[best_monthly_name].upper_95,
    )
    w_best_metrics = compute_metrics(
        w_test.values,
        w_results[best_weekly_name].yhat,
        w_results[best_weekly_name].lower_80,
        w_results[best_weekly_name].upper_80,
        w_results[best_weekly_name].lower_95,
        w_results[best_weekly_name].upper_95,
    )

    selected_summary: dict[str, Any] = {
        "monthly_total": {
            "model": best_monthly_name,
            "extra": m_future_fc.extra,
            "holdout_metrics": m_best_metrics,
            "future_horizon": f"{m_future_fc.index[0].strftime('%Y-%m')} to {m_future_fc.index[-1].strftime('%Y-%m')}",
            "future_6m_expected_usd": round(float(m_future_fc.yhat.sum()), 2),
            "future_6m_low_80_usd": round(float(m_future_fc.lower_80.sum()), 2),
            "future_6m_high_80_usd": round(float(m_future_fc.upper_80.sum()), 2),
            "future_6m_low_95_usd": round(float(m_future_fc.lower_95.sum()), 2),
            "future_6m_high_95_usd": round(float(m_future_fc.upper_95.sum()), 2),
        },
        "weekly_total": {
            "model": best_weekly_name,
            "extra": w_future_fc.extra,
            "holdout_metrics": w_best_metrics,
            "future_horizon": f"{w_future_fc.index[0].strftime('%Y-%m-%d')} to {w_future_fc.index[-1].strftime('%Y-%m-%d')}",
            "future_12w_expected_usd": round(float(w_future_fc.yhat.sum()), 2),
            "future_12w_low_80_usd": round(float(w_future_fc.lower_80.sum()), 2),
            "future_12w_high_80_usd": round(float(w_future_fc.upper_80.sum()), 2),
        },
        "categories": cat_selected,
        "reconciliation_test": rec_test_summary,
        "reconciliation_future": rec_fut_summary,
        "data_audit": clean_summary,
    }
    with (METRICS_DIR / "selected_models.json").open("w", encoding="utf-8") as f:
        json.dump(selected_summary, f, indent=2, default=str)

    print("=== [6/6] Generating 8 stakeholder-ready PNG charts ===")
    chart_paths = [
        plot_historical_sales_trend(monthly_total_df, FIGURES_DIR),
        plot_seasonality_heatmap(monthly_total_df, FIGURES_DIR),
        plot_category_region_breakdown(cleaned_df, FIGURES_DIR),
        plot_model_comparison(m_comp, w_comp, best_monthly_name, best_weekly_name, FIGURES_DIR),
        plot_test_actual_vs_predicted(m_train, m_test, m_results[best_monthly_name], m_results["SeasonalNaive"], m_best_metrics, FIGURES_DIR),
        plot_error_analysis(m_test, m_results[best_monthly_name], FIGURES_DIR),
        plot_future_forecast(m_series, m_future_fc, FIGURES_DIR),
        plot_category_forecasts(cat_history, cat_future_fcs, FIGURES_DIR),
    ]
    for p in chart_paths:
        print(f"  Saved {p.name}")

    print("Pipeline complete!")
    return selected_summary


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps({
        "monthly_best": summary["monthly_total"]["model"],
        "monthly_metrics": summary["monthly_total"]["holdout_metrics"],
        "monthly_6m_expected": summary["monthly_total"]["future_6m_expected_usd"],
        "weekly_best": summary["weekly_total"]["model"],
        "weekly_metrics": summary["weekly_total"]["holdout_metrics"],
        "reconciliation_test": summary["reconciliation_test"],
    }, indent=2))
