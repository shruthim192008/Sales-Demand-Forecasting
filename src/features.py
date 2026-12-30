"""Leak-free time-based feature engineering for monthly and weekly forecasting."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


FreqType = Literal["MS", "W-SUN"]


def make_calendar_features(
    index: pd.DatetimeIndex,
    freq: FreqType,
    trend_offset: int = 0,
) -> pd.DataFrame:
    """Create purely deterministic calendar & trend features (no target values used)."""
    idx = pd.DatetimeIndex(index)
    feats = pd.DataFrame(index=idx)
    feats["trend_idx"] = np.arange(trend_offset, trend_offset + len(idx), dtype=float)

    if freq == "MS":
        month = idx.month.astype(float)
        feats["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        feats["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
        feats["is_q4"] = idx.month.isin([10, 11, 12]).astype(float)
    elif freq == "W-SUN":
        doy = idx.day_of_year.astype(float)
        feats["woy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        feats["woy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        feats["woy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
        feats["woy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)
        feats["month"] = idx.month.astype(float)
        feats["is_quarter_end_month"] = idx.month.isin([3, 6, 9, 12]).astype(float)
        feats["is_nov_dec"] = idx.month.isin([11, 12]).astype(float)
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    return feats


def make_supervised_features(
    series: pd.Series,
    freq: FreqType,
    include_lags: bool = True,
) -> pd.DataFrame:
    """Build supervised feature matrix where every target-derived column depends strictly on y[:t-1]."""
    y = series.astype(float).copy()
    if not isinstance(y.index, pd.DatetimeIndex):
        raise TypeError("series index must be a pandas DatetimeIndex")

    feats = make_calendar_features(y.index, freq=freq, trend_offset=0)
    if not include_lags:
        return feats

    # Hard leakage barrier: rolling stats read exclusively from past values
    shifted = y.shift(1)

    if freq == "MS":
        # Parsimonious feature set sized for small monthly samples (~36-48 rows)
        feats["lag_1"] = y.shift(1)
        feats["lag_12"] = y.shift(12)
        feats["roll_mean_3"] = shifted.rolling(window=3, min_periods=3).mean()
    elif freq == "W-SUN":
        for lag in (1, 2, 4, 8, 52):
            feats[f"lag_{lag}"] = y.shift(lag)
        for win in (4, 12):
            feats[f"roll_mean_{win}"] = shifted.rolling(window=win, min_periods=win).mean()
            feats[f"roll_std_{win}"] = shifted.rolling(window=win, min_periods=win).std()
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    return feats
