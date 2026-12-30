"""Forecasting models with unified interval output and leak-free recursive multi-step prediction."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import RANDOM_STATE
from src.features import FreqType, make_calendar_features, make_supervised_features


Z_80 = float(stats.norm.ppf(0.90))   # ~1.2816
Z_95 = float(stats.norm.ppf(0.975))  # ~1.9600


@dataclass
class ForecastResult:
    model_name: str
    index: pd.DatetimeIndex
    yhat: np.ndarray
    lower_80: np.ndarray
    upper_80: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": self.index,
                "model": self.model_name,
                "predicted": self.yhat,
                "lower_80": self.lower_80,
                "upper_80": self.upper_80,
                "lower_95": self.lower_95,
                "upper_95": self.upper_95,
            }
        )


def _enforce_interval_invariants(
    yhat: np.ndarray,
    lower_80: np.ndarray,
    upper_80: np.ndarray,
    lower_95: np.ndarray,
    upper_95: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clip predictions/bounds to non-negative values and preserve ordering."""
    p = np.maximum(0.0, np.asarray(yhat, dtype=float))
    l80 = np.clip(np.asarray(lower_80, dtype=float), 0.0, p)
    u80 = np.maximum(p, np.asarray(upper_80, dtype=float))
    l95 = np.clip(np.asarray(lower_95, dtype=float), 0.0, l80)
    u95 = np.maximum(u80, np.asarray(upper_95, dtype=float))
    return p, l80, u80, l95, u95


def _empirical_intervals(
    yhat: np.ndarray,
    resid_std: float,
    horizon_growth: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build horizon-aware 80% / 95% symmetric intervals clipped at >= 0."""
    h = np.arange(1, len(yhat) + 1, dtype=float)
    # Gentle growth factor reflects compounding uncertainty over longer horizons
    scale = resid_std * np.sqrt(1.0 + horizon_growth * (h - 1.0))
    return _enforce_interval_invariants(
        yhat,
        yhat - Z_80 * scale,
        yhat + Z_80 * scale,
        yhat - Z_95 * scale,
        yhat + Z_95 * scale,
    )


def _seasonal_period(freq: FreqType) -> int:
    return 12 if freq == "MS" else 52


def _future_index(train: pd.Series, horizon: int, freq: FreqType) -> pd.DatetimeIndex:
    return pd.date_range(start=train.index[-1], periods=horizon + 1, freq=freq)[1:]


def _safe_resid_std(residuals: np.ndarray, fallback_series: pd.Series) -> float:
    clean = np.asarray(residuals, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) >= 3:
        std = float(np.std(clean, ddof=1))
        if std > 0:
            return std
    return float(np.std(fallback_series.values, ddof=1)) * 0.25


def fit_predict_naive(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    idx = _future_index(train, horizon, freq)
    yhat = np.repeat(float(train.iloc[-1]), horizon)
    resid = np.diff(train.values.astype(float))
    sigma = _safe_resid_std(resid, train)
    # Random-walk variance grows as sqrt(h)
    h = np.arange(1, horizon + 1, dtype=float)
    scale = sigma * np.sqrt(h)
    p, l80, u80, l95, u95 = _enforce_interval_invariants(
        yhat, yhat - Z_80 * scale, yhat + Z_80 * scale, yhat - Z_95 * scale, yhat + Z_95 * scale
    )
    return ForecastResult("Naive", idx, p, l80, u80, l95, u95)


def fit_predict_seasonal_naive(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    m = _seasonal_period(freq)
    idx = _future_index(train, horizon, freq)
    vals = train.values.astype(float)
    if len(vals) < m:
        return fit_predict_naive(train, horizon, freq)
    last_season = vals[-m:]
    yhat = np.array([last_season[i % m] for i in range(horizon)], dtype=float)
    resid = vals[m:] - vals[:-m]
    sigma = _safe_resid_std(resid, train)
    p, l80, u80, l95, u95 = _empirical_intervals(yhat, sigma, horizon_growth=0.05)
    return ForecastResult("SeasonalNaive", idx, p, l80, u80, l95, u95, extra={"seasonal_period": m})


def fit_predict_holt_winters(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    m = _seasonal_period(freq)
    idx = _future_index(train, horizon, freq)
    y = train.astype(float)
    positive = bool((y > 0).all())

    # Require >= 2 full seasons for stable seasonal ETS
    if len(y) < 2 * m:
        return fit_predict_seasonal_naive(train, horizon, freq)

    candidates: list[tuple[str | None, bool, str]] = [
        ("add", False, "add"),
        ("add", True, "add"),
        (None, False, "add"),
    ]
    if positive:
        candidates.extend([
            ("add", False, "mul"),
            ("add", True, "mul"),
            (None, False, "mul"),
        ])

    best_model = None
    best_aicc = np.inf
    best_cfg: dict[str, Any] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for trend, damped, seasonal in candidates:
            if trend is None and damped:
                continue
            try:
                fit = ExponentialSmoothing(
                    y,
                    trend=trend,
                    damped_trend=damped if trend is not None else False,
                    seasonal=seasonal,
                    seasonal_periods=m,
                    initialization_method="estimated",
                ).fit(optimized=True, use_brute=False)
                score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.sse)
                if score < best_aicc:
                    best_aicc = score
                    best_model = fit
                    best_cfg = {"trend": trend, "damped": damped, "seasonal": seasonal}
            except Exception:
                continue

    if best_model is None:
        return fit_predict_seasonal_naive(train, horizon, freq)

    yhat = best_model.forecast(horizon).to_numpy(dtype=float)
    sigma = _safe_resid_std(best_model.resid.to_numpy(dtype=float), y)
    p, l80, u80, l95, u95 = _empirical_intervals(yhat, sigma, horizon_growth=0.06)
    return ForecastResult("HoltWinters", idx, p, l80, u80, l95, u95, extra=best_cfg)


def fit_predict_sarima(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    """Fit compact AICc-selected SARIMAX (monthly) or Fourier-seasonal ARIMAX (weekly)."""
    idx = _future_index(train, horizon, freq)
    y = train.astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if freq == "MS":
            # Compact parsimonious candidate grid suitable for 36-48 monthly points
            specs = [
                ((0, 1, 1), (0, 1, 1, 12)),
                ((1, 1, 0), (0, 1, 1, 12)),
                ((0, 1, 1), (1, 1, 0, 12)),
                ((1, 0, 0), (0, 1, 1, 12)),
                ((0, 0, 1), (0, 1, 0, 12)),
                ((1, 1, 1), (0, 1, 0, 12)),
            ]
            best_fit = None
            best_aicc = np.inf
            best_spec = None
            for order, sorder in specs:
                try:
                    fit = SARIMAX(
                        y,
                        order=order,
                        seasonal_order=sorder,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False, maxiter=150)
                    score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.aic)
                    if np.isfinite(score) and score < best_aicc:
                        best_aicc = score
                        best_fit = fit
                        best_spec = {"order": order, "seasonal_order": sorder}
                except Exception:
                    continue

            if best_fit is None:
                return fit_predict_holt_winters(train, horizon, freq)

            fc = best_fit.get_forecast(steps=horizon)
            mean = fc.predicted_mean.to_numpy(dtype=float)
            ci80 = fc.conf_int(alpha=0.20).to_numpy(dtype=float)
            ci95 = fc.conf_int(alpha=0.05).to_numpy(dtype=float)
            p, l80, u80, l95, u95 = _enforce_interval_invariants(
                mean, ci80[:, 0], ci80[:, 1], ci95[:, 0], ci95[:, 1]
            )
            return ForecastResult("SARIMA", idx, p, l80, u80, l95, u95, extra=best_spec or {})

        # Weekly: use Fourier harmonic exog terms + ARMA(1,0,1)/(0,1,1) for speed & stability
        exog_train = make_calendar_features(y.index, freq="W-SUN", trend_offset=0)[
            ["woy_sin", "woy_cos", "woy_sin2", "woy_cos2", "is_nov_dec"]
        ]
        exog_fut = make_calendar_features(idx, freq="W-SUN", trend_offset=len(y))[
            ["woy_sin", "woy_cos", "woy_sin2", "woy_cos2", "is_nov_dec"]
        ]
        best_fit = None
        best_aicc = np.inf
        best_order = None
        for order in ((1, 0, 1), (1, 1, 1), (0, 1, 1), (2, 0, 0)):
            try:
                fit = SARIMAX(
                    y,
                    exog=exog_train,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=150)
                score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.aic)
                if np.isfinite(score) and score < best_aicc:
                    best_aicc = score
                    best_fit = fit
                    best_order = order
            except Exception:
                continue

        if best_fit is None:
            return fit_predict_holt_winters(train, horizon, freq)

        fc = best_fit.get_forecast(steps=horizon, exog=exog_fut)
        mean = fc.predicted_mean.to_numpy(dtype=float)
        ci80 = fc.conf_int(alpha=0.20).to_numpy(dtype=float)
        ci95 = fc.conf_int(alpha=0.05).to_numpy(dtype=float)
        p, l80, u80, l95, u95 = _enforce_interval_invariants(
            mean, ci80[:, 0], ci80[:, 1], ci95[:, 0], ci95[:, 1]
        )
        return ForecastResult("ARIMAX_Fourier", idx, p, l80, u80, l95, u95, extra={"order": best_order})


def fit_predict_ridge_calendar(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    """Pure trend + cyclical seasonal Ridge regression (zero rows lost to lags)."""
    idx = _future_index(train, horizon, freq)
    X_train = make_calendar_features(train.index, freq=freq, trend_offset=0)
    X_fut = make_calendar_features(idx, freq=freq, trend_offset=len(train))
    y_train = train.values.astype(float)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-2, 3, 25))),
    ])
    model.fit(X_train, y_train)
    yhat = model.predict(X_fut)
    resid = y_train - model.predict(X_train)
    sigma = _safe_resid_std(resid, train)
    p, l80, u80, l95, u95 = _empirical_intervals(yhat, sigma, horizon_growth=0.04)
    return ForecastResult(
        "RidgeCalendar",
        idx,
        p,
        l80,
        u80,
        l95,
        u95,
        extra={"alpha": float(model.named_steps["ridge"].alpha_)},
    )


def recursive_forecast(
    model: Any,
    history: pd.Series,
    future_index: pd.DatetimeIndex,
    freq: FreqType,
) -> np.ndarray:
    """Predict multi-step horizon recursively, feeding only predictions back (never test actuals)."""
    buf = history.copy().astype(float)
    preds: list[float] = []
    for dt in future_index:
        buf.loc[dt] = np.nan
        X_row = make_supervised_features(buf, freq=freq, include_lags=True).loc[[dt]]
        y_hat = max(0.0, float(model.predict(X_row)[0]))
        buf.loc[dt] = y_hat
        preds.append(y_hat)
    return np.asarray(preds, dtype=float)


def _fit_predict_recursive_ml(
    train: pd.Series,
    horizon: int,
    freq: FreqType,
    model_name: str,
    estimator_factory: Callable[[], Any],
) -> ForecastResult:
    idx = _future_index(train, horizon, freq)
    X_all = make_supervised_features(train, freq=freq, include_lags=True)
    valid = X_all.notna().all(axis=1)
    X_train = X_all.loc[valid]
    y_train = train.loc[valid].astype(float)

    if len(X_train) < 12:
        return fit_predict_ridge_calendar(train, horizon, freq)

    model = estimator_factory()
    model.fit(X_train, y_train)
    yhat = recursive_forecast(model, train, idx, freq=freq)

    # Use training residual std scaled by sqrt(1 + complexity penalty)
    resid = y_train.values - model.predict(X_train)
    sigma = _safe_resid_std(resid, y_train)
    # Mild upward inflation avoids over-narrow bands on tree/regularized ML models
    p, l80, u80, l95, u95 = _empirical_intervals(yhat, sigma * 1.15, horizon_growth=0.08)
    return ForecastResult(model_name, idx, p, l80, u80, l95, u95, extra={"train_rows_used": int(len(X_train))})


def fit_predict_ridge_lag(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    return _fit_predict_recursive_ml(
        train,
        horizon,
        freq,
        model_name="RidgeLag",
        estimator_factory=lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 4, 25))),
        ]),
    )


def fit_predict_random_forest(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    return _fit_predict_recursive_ml(
        train,
        horizon,
        freq,
        model_name="RandomForest",
        estimator_factory=lambda: RandomForestRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    )


def fit_predict_hist_gbr(train: pd.Series, horizon: int, freq: FreqType) -> ForecastResult:
    return _fit_predict_recursive_ml(
        train,
        horizon,
        freq,
        model_name="HistGBR",
        estimator_factory=lambda: HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=5,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    )


MONTHLY_MODELS: dict[str, Callable[[pd.Series, int, FreqType], ForecastResult]] = {
    "Naive": fit_predict_naive,
    "SeasonalNaive": fit_predict_seasonal_naive,
    "HoltWinters": fit_predict_holt_winters,
    "SARIMA": fit_predict_sarima,
    "RidgeCalendar": fit_predict_ridge_calendar,
    "RidgeLag": fit_predict_ridge_lag,
}

WEEKLY_MODELS: dict[str, Callable[[pd.Series, int, FreqType], ForecastResult]] = {
    "Naive": fit_predict_naive,
    "SeasonalNaive": fit_predict_seasonal_naive,
    "HoltWinters": fit_predict_holt_winters,
    "ARIMAX_Fourier": fit_predict_sarima,
    "RidgeCalendar": fit_predict_ridge_calendar,
    "RidgeLag": fit_predict_ridge_lag,
    "RandomForest": fit_predict_random_forest,
    "HistGBR": fit_predict_hist_gbr,
}
