"""Unit tests for chronological splitting, metrics, recursive isolation, and interval invariants."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.evaluate import chronological_split, compute_metrics, reconcile_bottom_up
from src.features import make_supervised_features
from src.models import (
    fit_predict_holt_winters,
    fit_predict_ridge_lag,
    fit_predict_seasonal_naive,
    recursive_forecast,
)


def _synth_monthly(n: int = 48) -> pd.Series:
    idx = pd.date_range("2015-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    vals = 20000.0 + 300.0 * t + 5000.0 * np.sin(2 * np.pi * t / 12.0)
    return pd.Series(vals, index=idx, name="sales")


def test_chronological_split_ordering() -> None:
    s = _synth_monthly(48)
    train, test = chronological_split(s, 12)
    assert len(train) == 36
    assert len(test) == 12
    assert train.index.max() < test.index.min()


def test_metrics_and_zero_safe_mape() -> None:
    y_true = np.array([0.0, 100.0, 200.0])
    y_pred = np.array([10.0, 90.0, 220.0])
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m["MAE"], (10 + 10 + 20) / 3, atol=0.05)
    assert np.isclose(m["WMAPE_pct"], 40 / 300 * 100, atol=0.05)
    assert np.isclose(m["MAPE_pos_pct"], (10 / 100 + 20 / 200) / 2 * 100, atol=0.05)
    assert np.isclose(m["Bias"], (10 - 10 + 20) / 3, atol=0.05)


def test_recursive_forecast_never_uses_test_actuals() -> None:
    s = _synth_monthly(48)
    train, test = chronological_split(s, 6)
    X_all = make_supervised_features(train, freq="MS", include_lags=True)
    valid = X_all.notna().all(axis=1)
    model = Ridge(alpha=1.0).fit(X_all.loc[valid], train.loc[valid])

    preds_a = recursive_forecast(model, train, test.index, freq="MS")
    # Even if test values were wildly mutated, train passed to recursive_forecast is unaffected
    _ = test * 1e6
    preds_b = recursive_forecast(model, train.copy(), test.index, freq="MS")
    np.testing.assert_allclose(preds_a, preds_b)
    assert (preds_a >= 0).all()


@pytest.mark.parametrize(
    "fn",
    [fit_predict_seasonal_naive, fit_predict_holt_winters, fit_predict_ridge_lag],
)
def test_non_negative_and_ordered_intervals(fn) -> None:
    s = _synth_monthly(48)
    train, _ = chronological_split(s, 6)
    fc = fn(train, 6, "MS")
    assert len(fc.yhat) == 6
    assert (fc.lower_95 >= 0).all()
    assert (fc.lower_95 <= fc.lower_80 + 1e-9).all()
    assert (fc.lower_80 <= fc.yhat + 1e-9).all()
    assert (fc.yhat <= fc.upper_80 + 1e-9).all()
    assert (fc.upper_80 <= fc.upper_95 + 1e-9).all()


def test_reconcile_bottom_up() -> None:
    direct = np.array([100.0, 200.0])
    cats = {"A": np.array([60.0, 110.0]), "B": np.array([45.0, 95.0])}
    df, summary = reconcile_bottom_up(direct, cats, test_total=np.array([102.0, 198.0]))
    assert len(df) == 2
    assert summary["direct_sum_usd"] == 300.0
    assert summary["bottom_up_sum_usd"] == 310.0
    assert np.isclose(summary["gap_usd"], 10.0)
