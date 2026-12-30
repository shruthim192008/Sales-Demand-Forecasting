"""Evaluation metrics, chronological splits, expanding-origin CV, and category reconciliation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.features import FreqType
from src.models import ForecastResult


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    lower_80: np.ndarray | None = None,
    upper_80: np.ndarray | None = None,
    lower_95: np.ndarray | None = None,
    upper_95: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute business-friendly forecasting metrics (WMAPE primary, zero-safe MAPE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}")

    errors = yp - yt  # Positive = over-forecasting, negative = under-forecasting
    abs_err = np.abs(errors)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(errors**2)))
    sum_abs_actual = float(np.sum(np.abs(yt)))
    wmape = float(np.sum(abs_err) / sum_abs_actual * 100.0) if sum_abs_actual > 0 else np.nan
    bias = float(np.mean(errors))

    pos_mask = yt > 0
    mape_pos = float(np.mean(abs_err[pos_mask] / yt[pos_mask]) * 100.0) if pos_mask.any() else np.nan

    metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WMAPE_pct": round(wmape, 2),
        "MAPE_pos_pct": round(mape_pos, 2),
        "Bias": round(bias, 2),
    }

    if lower_80 is not None and upper_80 is not None:
        cov80 = float(np.mean((yt >= lower_80) & (yt <= upper_80)) * 100.0)
        metrics["Coverage_80_pct"] = round(cov80, 1)
    if lower_95 is not None and upper_95 is not None:
        cov95 = float(np.mean((yt >= lower_95) & (yt <= upper_95)) * 100.0)
        metrics["Coverage_95_pct"] = round(cov95, 1)

    return metrics


def chronological_split(series: pd.Series, test_size: int) -> tuple[pd.Series, pd.Series]:
    """Split strictly by time index and assert zero overlap."""
    s = series.sort_index()
    if test_size <= 0 or test_size >= len(s):
        raise ValueError(f"Invalid test_size={test_size} for series length {len(s)}")
    train = s.iloc[:-test_size].copy()
    test = s.iloc[-test_size:].copy()
    assert train.index.max() < test.index.min(), "Train/test chronological ordering violated"
    return train, test


def expanding_window_cv(
    series: pd.Series,
    model_registry: dict[str, Callable[[pd.Series, int, FreqType], ForecastResult]],
    freq: FreqType,
    min_train_size: int,
    horizon: int,
    step: int,
) -> pd.DataFrame:
    """Evaluate all models across multiple expanding-origin chronological folds."""
    s = series.sort_index()
    n = len(s)
    rows: list[dict] = []

    fold = 0
    for split_end in range(min_train_size, n - horizon + 1, step):
        fold += 1
        train = s.iloc[:split_end]
        val = s.iloc[split_end : split_end + horizon]
        assert train.index.max() < val.index.min()

        for name, fn in model_registry.items():
            fc = fn(train, horizon, freq)
            m = compute_metrics(
                val.values,
                fc.yhat,
                fc.lower_80,
                fc.upper_80,
                fc.lower_95,
                fc.upper_95,
            )
            rows.append(
                {
                    "fold": fold,
                    "train_end": train.index.max().strftime("%Y-%m-%d"),
                    "val_start": val.index.min().strftime("%Y-%m-%d"),
                    "val_end": val.index.max().strftime("%Y-%m-%d"),
                    "model": name,
                    **m,
                }
            )

    return pd.DataFrame(rows)


def benchmark_holdout(
    series: pd.Series,
    model_registry: dict[str, Callable[[pd.Series, int, FreqType], ForecastResult]],
    freq: FreqType,
    test_size: int,
) -> tuple[pd.DataFrame, dict[str, ForecastResult], pd.Series, pd.Series]:
    """Run all registered models on identical chronological hold-out window."""
    train, test = chronological_split(series, test_size)
    results: dict[str, ForecastResult] = {}
    rows: list[dict] = []

    for name, fn in model_registry.items():
        fc = fn(train, test_size, freq)
        results[name] = fc
        m = compute_metrics(
            test.values,
            fc.yhat,
            fc.lower_80,
            fc.upper_80,
            fc.lower_95,
            fc.upper_95,
        )
        rows.append({"model": name, **m})

    comp = pd.DataFrame(rows).sort_values("WMAPE_pct").reset_index(drop=True)
    return comp, results, train, test


def select_best_model(
    holdout_df: pd.DataFrame,
    cv_df: pd.DataFrame | None = None,
) -> str:
    """Select best model balancing expanding CV stability (if provided) and holdout WMAPE."""
    if cv_df is not None and not cv_df.empty:
        cv_mean = (
            cv_df.groupby("model", as_index=False)[["WMAPE_pct", "MAE"]]
            .mean()
            .rename(columns={"WMAPE_pct": "CV_WMAPE_pct", "MAE": "CV_MAE"})
        )
        merged = holdout_df.merge(cv_mean, on="model", how="left")
        # Blended ranking avoids chasing noise on a single 12-period holdout
        merged["blended_WMAPE"] = 0.6 * merged["CV_WMAPE_pct"].fillna(merged["WMAPE_pct"]) + 0.4 * merged["WMAPE_pct"]
        return str(merged.sort_values("blended_WMAPE").iloc[0]["model"])
    return str(holdout_df.sort_values("WMAPE_pct").iloc[0]["model"])


def reconcile_bottom_up(
    direct_total_fc: np.ndarray,
    category_forecasts: dict[str, np.ndarray],
    test_total: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare sum of category forecasts (bottom-up) against direct total forecast."""
    cat_sum = np.sum(np.vstack(list(category_forecasts.values())), axis=0)
    diff = cat_sum - direct_total_fc
    diff_pct = np.where(direct_total_fc > 0, diff / direct_total_fc * 100.0, 0.0)

    df = pd.DataFrame(
        {
            "direct_total": direct_total_fc,
            "bottom_up_sum": cat_sum,
            "diff_usd": diff,
            "diff_pct": diff_pct,
        }
    )
    summary: dict[str, float] = {
        "direct_sum_usd": round(float(np.sum(direct_total_fc)), 2),
        "bottom_up_sum_usd": round(float(np.sum(cat_sum)), 2),
        "gap_usd": round(float(np.sum(cat_sum) - np.sum(direct_total_fc)), 2),
        "gap_pct": round(
            float((np.sum(cat_sum) - np.sum(direct_total_fc)) / np.sum(direct_total_fc) * 100.0)
            if np.sum(direct_total_fc) > 0
            else 0.0,
            2,
        ),
    }

    if test_total is not None:
        df["actual_total"] = test_total
        m_direct = compute_metrics(test_total, direct_total_fc)
        m_bu = compute_metrics(test_total, cat_sum)
        summary["direct_test_WMAPE_pct"] = m_direct["WMAPE_pct"]
        summary["bottom_up_test_WMAPE_pct"] = m_bu["WMAPE_pct"]
        summary["direct_test_MAE"] = m_direct["MAE"]
        summary["bottom_up_test_MAE"] = m_bu["MAE"]

    return df, summary
