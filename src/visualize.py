"""Stakeholder-ready business visualizations for Sales & Demand Forecasting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR
from src.models import ForecastResult


# Consistent colorblind-safe business palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2E86AB",
    "teal": "#0FA3B1",
    "amber": "#F18F01",
    "coral": "#E05A47",
    "slate": "#5C677D",
    "light_gray": "#E6EAF0",
    "bg": "#FFFFFF",
    "green": "#2A9D8F",
}

CAT_COLORS = {
    "Technology": "#1B365D",
    "Furniture": "#E05A47",
    "Office Supplies": "#2A9D8F",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "text.parse_math": False,
        }
    )


def _fmt_usd(x: float, pos: int | None = None) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:.0f}"


def _save(fig: plt.Figure, filename: str, out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_historical_sales_trend(monthly_total: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot monthly revenue trajectory, 12-month moving average, and annual totals."""
    _apply_style()
    df = monthly_total.copy().sort_values("date")
    df["ma12"] = df["sales"].rolling(12, min_periods=6).mean()
    annual = df.assign(year=df["date"].dt.year).groupby("year")["sales"].sum()
    yoy_text = " | ".join(
        f"{yr}: {_fmt_usd(val)}" + (
            f" ({(val / annual.loc[yr - 1] - 1) * 100:+.0f}%)" if (yr - 1) in annual.index else ""
        )
        for yr, val in annual.items()
    )

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.fill_between(df["date"], df["sales"], color=PALETTE["blue"], alpha=0.12)
    ax.plot(df["date"], df["sales"], color=PALETTE["blue"], marker="o", markersize=4, linewidth=2, label="Monthly Sales")
    ax.plot(df["date"], df["ma12"], color=PALETTE["navy"], linewidth=2.4, linestyle="--", label="12-Month Rolling Avg")

    # Annotate top 3 peak months
    top_peaks = df.nlargest(3, "sales")
    for _, row in top_peaks.iterrows():
        ax.annotate(
            f"{row['date'].strftime('%b %Y')}\n{_fmt_usd(row['sales'])}",
            xy=(row["date"], row["sales"]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    ax.set_title("Monthly Sales Show Strong Upward Growth & Recurring Q4 Peaks", loc="left", pad=18)
    ax.text(0, 1.02, f"Annual Revenue — {yoy_text}", transform=ax.transAxes, fontsize=9, color=PALETTE["slate"])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.set_ylabel("Monthly Revenue (USD)")
    ax.set_ylim(0, df["sales"].max() * 1.24)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, "01_historical_sales_trend.png", out_dir)


def plot_seasonality_heatmap(monthly_total: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Year x Month revenue matrix highlighting peak shopping seasons."""
    _apply_style()
    df = monthly_total.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    piv = df.pivot(index="year", columns="month", values="sales")
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    piv.columns = [month_labels[m - 1] for m in piv.columns]

    # Compute average monthly index relative to overall mean
    month_avg = piv.mean(axis=0)
    overall_avg = month_avg.mean()
    nov_dec_lift = (month_avg[["Nov", "Dec"]].mean() / overall_avg - 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    sns.heatmap(
        piv / 1000.0,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=1.2,
        linecolor="white",
        cbar_kws={"label": "Sales ($ Thousands)"},
        ax=ax,
    )
    ax.set_title(
        f"Nov–Dec Sales Average {nov_dec_lift:+.0f}% Above Typical Monthly Revenue",
        loc="left",
        pad=16,
    )
    ax.text(
        0,
        1.03,
        "Cell values show monthly revenue in thousands of USD ($K). Inventory & staffing should ramp up by October.",
        transform=ax.transAxes,
        fontsize=9,
        color=PALETTE["slate"],
    )
    ax.set_xlabel("")
    ax.set_ylabel("Year")
    plt.yticks(rotation=0)
    fig.tight_layout()
    return _save(fig, "02_seasonality_heatmap.png", out_dir)


def plot_category_region_breakdown(cleaned_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Two-panel breakdown: Category sales/profit margin & Regional sales/return rate."""
    _apply_style()
    cat = (
        cleaned_df.groupby("category", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=True)
    )
    cat["margin_pct"] = cat["profit"] / cat["sales"] * 100.0

    reg = (
        cleaned_df.groupby("region", as_index=False)
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            returned_sales=("sales", lambda s: s[cleaned_df.loc[s.index, "is_returned"]].sum()),
        )
        .sort_values("sales", ascending=True)
    )
    reg["margin_pct"] = reg["profit"] / reg["sales"] * 100.0
    reg["return_pct"] = reg["returned_sales"] / reg["sales"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    colors_cat = [CAT_COLORS.get(c, PALETTE["blue"]) for c in cat["category"]]
    bars1 = ax1.barh(cat["category"], cat["sales"], color=colors_cat, height=0.55)
    for bar, (_, row) in zip(bars1, cat.iterrows()):
        ax1.text(
            bar.get_width() + cat["sales"].max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{_fmt_usd(row['sales'])}  ({row['margin_pct']:.1f}% margin)",
            va="center",
            fontsize=9,
            color=PALETTE["navy"],
            fontweight="bold",
        )
    ax1.set_title("Revenue & Profit Margin by Category", loc="left")
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax1.set_xlim(0, cat["sales"].max() * 1.48)

    bars2 = ax2.barh(reg["region"], reg["sales"], color=PALETTE["teal"], height=0.55)
    for bar, (_, row) in zip(bars2, reg.iterrows()):
        ax2.text(
            bar.get_width() + reg["sales"].max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{_fmt_usd(row['sales'])}  ({row['margin_pct']:.1f}% mgn | {row['return_pct']:.1f}% ret)",
            va="center",
            fontsize=8.4,
            color=PALETTE["navy"],
            fontweight="bold",
        )
    ax2.set_title("Revenue, Margin & Return Rate by Region", loc="left")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax2.set_xlim(0, reg["sales"].max() * 1.62)

    fig.suptitle("Technology Drives Both Revenue & Margin While West Leads Regional Sales", fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    return _save(fig, "03_category_region_breakdown.png", out_dir)


def plot_model_comparison(
    comp_monthly: pd.DataFrame,
    comp_weekly: pd.DataFrame,
    selected_monthly: str,
    selected_weekly: str,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Compare holdout WMAPE across candidate models against SeasonalNaive baseline."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for ax, df, selected, title in (
        (ax1, comp_monthly, selected_monthly, "Monthly Forecast (12-Month Holdout)"),
        (ax2, comp_weekly, selected_weekly, "Weekly Forecast (12-Week Holdout)"),
    ):
        d = df.sort_values("WMAPE_pct", ascending=True).copy()
        colors = [
            PALETTE["green"] if m == selected else (PALETTE["amber"] if m == "SeasonalNaive" else PALETTE["slate"])
            for m in d["model"]
        ]
        bars = ax.barh(d["model"][::-1], d["WMAPE_pct"][::-1], color=colors[::-1], height=0.6)
        for bar, (_, row) in zip(bars, d[::-1].iterrows()):
            tag = " ★ Selected" if row["model"] == selected else ""
            ax.text(
                bar.get_width() + d["WMAPE_pct"].max() * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{row['WMAPE_pct']:.1f}% ({_fmt_usd(row['MAE'])} MAE){tag}",
                va="center",
                fontsize=8.3,
                fontweight="bold" if row["model"] == selected else "normal",
                color=PALETTE["navy"] if row["model"] == selected else "#334155",
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Holdout WMAPE % (lower is better)")
        ax.set_xlim(0, d["WMAPE_pct"].max() * 1.55)

    fig.suptitle("Model Benchmarking vs. Seasonal Naive Baseline", fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    return _save(fig, "04_model_comparison.png", out_dir)


def plot_test_actual_vs_predicted(
    train: pd.Series,
    test: pd.Series,
    fc_best: ForecastResult,
    fc_baseline: ForecastResult,
    metrics_best: dict[str, float],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot unseen 12-month test period validation with KPI box."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(11.5, 5.1))

    # Show last 24 training months for context
    hist_ctx = train.iloc[-24:]
    ax.plot(hist_ctx.index, hist_ctx.values, color="#94A3B8", linewidth=1.8, label="Training History (last 24m)")
    ax.plot(test.index, test.values, color=PALETTE["navy"], marker="o", linewidth=2.4, label="Actual Test Sales")
    ax.plot(fc_best.index, fc_best.yhat, color=PALETTE["green"], marker="s", markersize=5, linewidth=2.3, label=f"{fc_best.model_name} (Selected)")
    ax.plot(fc_baseline.index, fc_baseline.yhat, color=PALETTE["amber"], linestyle="--", linewidth=1.7, label="SeasonalNaive Baseline")
    ax.fill_between(fc_best.index, fc_best.lower_80, fc_best.upper_80, color=PALETTE["green"], alpha=0.16, label="80% Prediction Band")
    ax.axvline(test.index.min(), color=PALETTE["coral"], linestyle=":", linewidth=1.5)
    ax.text(test.index.min(), 0.96, "  Unseen Test →", transform=ax.get_xaxis_transform(), color=PALETTE["coral"], fontsize=9, fontweight="bold", va="top")

    kpi_text = (
        f"Selected: {fc_best.model_name}\n"
        f"WMAPE: {metrics_best['WMAPE_pct']:.1f}%\n"
        f"MAE: {_fmt_usd(metrics_best['MAE'])}/mo\n"
        f"Bias: {metrics_best['Bias']:+,.0f}\n"
        f"80% Cov: {metrics_best.get('Coverage_80_pct', 0):.0f}%"
    )
    ax.text(
        0.015,
        0.95,
        kpi_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    ax.set_title(
        f"Holdout Validation: {fc_best.model_name} Tracks Unseen 2018 Sales Within ±{_fmt_usd(metrics_best['MAE'])}/Month",
        loc="left",
        pad=14,
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.set_ylabel("Monthly Revenue (USD)")
    ax.set_ylim(0, max(float(test.max()), float(fc_best.upper_80.max())) * 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.8)
    fig.tight_layout()
    return _save(fig, "05_test_actual_vs_predicted.png", out_dir)


def plot_error_analysis(
    test: pd.Series,
    fc_best: ForecastResult,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Residuals over time and percentage error breakdown by month."""
    _apply_style()
    errors = fc_best.yhat - test.values
    pct_err = (errors / test.values) * 100.0
    months = [d.strftime("%b '%y") for d in test.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    from matplotlib.patches import Patch

    bar_colors = [PALETTE["coral"] if e < 0 else PALETTE["blue"] for e in errors]
    ax1.bar(months, errors, color=bar_colors, width=0.62)
    ax1.axhline(0, color=PALETTE["navy"], linewidth=1.2)
    ax1.set_title("Monthly Forecast Error (Predicted − Actual)", loc="left")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax1.tick_params(axis="x", rotation=45)
    max_abs = float(np.max(np.abs(errors)))
    ax1.set_ylim(-max_abs * 1.25, max_abs * 1.38)
    ax1.legend(
        handles=[
            Patch(color=PALETTE["blue"], label="Over-forecast (overstock risk)"),
            Patch(color=PALETTE["coral"], label="Under-forecast (stockout risk)"),
        ],
        loc="upper left",
        fontsize=8.2,
    )

    abs_pct_colors = [PALETTE["amber"] if abs(p) > 20 else PALETTE["teal"] for p in pct_err]
    ax2.bar(months, np.abs(pct_err), color=abs_pct_colors, width=0.62)
    ax2.axhline(np.mean(np.abs(pct_err)), color=PALETTE["navy"], linestyle="--", linewidth=1.5, label=f"Mean Abs % Err ({np.mean(np.abs(pct_err)):.1f}%)")
    ax2.set_title("Absolute % Error by Month (Holdout)", loc="left")
    ax2.set_ylabel("Absolute % Error (%)")
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(f"Error Diagnostics — {fc_best.model_name} (Unseen 12-Month Window)", fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    return _save(fig, "06_error_analysis.png", out_dir)


def plot_future_forecast(
    full_monthly: pd.Series,
    future_fc: ForecastResult,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Executive forecast chart showing historical context + 6-month outlook with 80%/95% bands."""
    _apply_style()
    ctx = full_monthly.iloc[-24:]
    total_expected = float(np.sum(future_fc.yhat))
    total_low = float(np.sum(future_fc.lower_80))
    total_high = float(np.sum(future_fc.upper_80))
    period_label = f"{future_fc.index[0].strftime('%b %Y')} – {future_fc.index[-1].strftime('%b %Y')}"

    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    ax.plot(ctx.index, ctx.values, color=PALETTE["navy"], linewidth=2.2, marker="o", markersize=4, label="Historical Sales")

    # Connect last actual point smoothly to first forecast point
    conn_x = pd.DatetimeIndex([ctx.index[-1]] + list(future_fc.index))
    conn_y = np.concatenate([[ctx.values[-1]], future_fc.yhat])
    ax.plot(conn_x, conn_y, color=PALETTE["green"], linewidth=2.5, marker="s", markersize=5.5, label=f"Forecast ({future_fc.model_name})")

    ax.fill_between(future_fc.index, future_fc.lower_95, future_fc.upper_95, color=PALETTE["green"], alpha=0.14, label="95% Confidence Band")
    ax.fill_between(future_fc.index, future_fc.lower_80, future_fc.upper_80, color=PALETTE["green"], alpha=0.28, label="80% Confidence Band")

    for dt, val in zip(future_fc.index, future_fc.yhat):
        ax.annotate(
            _fmt_usd(val),
            xy=(dt, val),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    ax.axvline(ctx.index[-1], color=PALETTE["slate"], linestyle=":", linewidth=1.4)
    ax.set_title(
        f"Next 6-Month Revenue Outlook ({period_label}): {_fmt_usd(total_expected)} Expected",
        loc="left",
        pad=18,
    )
    ax.text(
        0,
        1.02,
        f"80% Planning Range: {_fmt_usd(total_low)} – {_fmt_usd(total_high)}  |  Model: {future_fc.model_name} (refit on all 48 historical months)",
        transform=ax.transAxes,
        fontsize=9.2,
        color=PALETTE["slate"],
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.set_ylabel("Monthly Revenue (USD)")
    ymax = max(float(ctx.max()), float(future_fc.upper_95.max())) * 1.15
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left", ncol=2, fontsize=8.8)
    fig.tight_layout()
    return _save(fig, "07_future_forecast.png", out_dir)


def plot_category_forecasts(
    cat_history: dict[str, pd.Series],
    cat_forecasts: dict[str, ForecastResult],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Small multiples showing historical sales + 6-month forecast for each category."""
    _apply_style()
    cats = list(cat_forecasts.keys())
    fig, axes = plt.subplots(1, len(cats), figsize=(13.5, 4.4), sharey=False)
    if len(cats) == 1:
        axes = [axes]

    for ax, cat in zip(axes, cats):
        hist = cat_history[cat].iloc[-18:]
        fc = cat_forecasts[cat]
        color = CAT_COLORS.get(cat, PALETTE["blue"])
        ax.plot(hist.index, hist.values, color=color, linewidth=2.0, label="Actual")
        conn_x = pd.DatetimeIndex([hist.index[-1]] + list(fc.index))
        conn_y = np.concatenate([[hist.values[-1]], fc.yhat])
        ax.plot(conn_x, conn_y, color=color, linestyle="--", marker="o", markersize=4, linewidth=2.0, label=f"Forecast ({fc.model_name})")
        ax.fill_between(fc.index, fc.lower_80, fc.upper_80, color=color, alpha=0.18)
        ax.axvline(hist.index[-1], color="#94A3B8", linestyle=":", linewidth=1.2)
        tot = float(np.sum(fc.yhat))
        ax.set_title(f"{cat}\n6m Expected: {_fmt_usd(tot)}", loc="left", fontsize=11)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("6-Month Demand Outlook by Product Category (with 80% Band)", fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.03)
    fig.tight_layout()
    return _save(fig, "08_category_forecasts.png", out_dir)
