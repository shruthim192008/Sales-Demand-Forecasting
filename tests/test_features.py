"""Hard leakage and feature integrity tests."""

import numpy as np
import pandas as pd

from src.features import make_supervised_features


def _make_series(n: int, freq: str) -> pd.Series:
    idx = pd.date_range("2015-01-01", periods=n, freq=freq)
    rng = np.random.default_rng(7)
    vals = 1000.0 + np.arange(n) * 10.0 + 150.0 * np.sin(np.arange(n) * 2 * np.pi / (12 if freq == "MS" else 52)) + rng.normal(0, 30, n)
    return pd.Series(vals, index=idx, name="sales")


def test_monthly_features_no_future_leakage() -> None:
    s = _make_series(48, "MS")
    cutoff = s.index[30]
    X_orig = make_supervised_features(s, freq="MS", include_lags=True)

    s_perturbed = s.copy()
    s_perturbed.loc[cutoff:] = s_perturbed.loc[cutoff:] + 1e9
    X_pert = make_supervised_features(s_perturbed, freq="MS", include_lags=True)

    # Features up to and including cutoff must NOT change when y[cutoff:] changes
    pd.testing.assert_frame_equal(X_orig.loc[:cutoff], X_pert.loc[:cutoff])
    assert not np.isinf(X_orig.to_numpy(dtype=float)).any()


def test_weekly_features_no_future_leakage() -> None:
    s = _make_series(160, "W-SUN")
    cutoff = s.index[110]
    X_orig = make_supervised_features(s, freq="W-SUN", include_lags=True)

    s_perturbed = s.copy()
    s_perturbed.loc[cutoff:] = s_perturbed.loc[cutoff:] + 1e9
    X_pert = make_supervised_features(s_perturbed, freq="W-SUN", include_lags=True)

    pd.testing.assert_frame_equal(X_orig.loc[:cutoff], X_pert.loc[:cutoff])
    assert not np.isinf(X_orig.to_numpy(dtype=float)).any()
