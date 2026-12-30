"""Data loading, cleaning, validation, and continuous time-series aggregation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    MONTHLY_FREQ,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    REQUIRED_RAW_COLUMNS,
    WEEKLY_FREQ,
)


def _to_snake(name: str) -> str:
    s = name.strip()
    s = re.sub(r"[\s\-/]+", "_", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower().strip("_")


def load_raw_csv(path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Load CSV with encoding fallback (UTF-8 -> cp1252 -> latin-1)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python -m src.download_data` first."
        )
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            df.columns = [c.strip() for c in df.columns]
            missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
            return df, enc
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Failed to decode {path} using UTF-8, cp1252, or latin-1") from last_err


def split_embedded_sheets(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate Orders from embedded People and Returns footer blocks if present."""
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Detect concatenated 'Person' / 'Returned' header rows inside Row ID column
    orders_end = len(df)
    people_df = pd.DataFrame(columns=["person", "region"])
    returns_df = pd.DataFrame(columns=["returned", "order_id"])

    if "Row ID" in df.columns:
        row_id_str = df["Row ID"].astype("string").str.strip()
        person_idx = df.index[row_id_str == "Person"].tolist()
        returned_idx = df.index[row_id_str == "Returned"].tolist()

        if person_idx:
            p_start = person_idx[0]
            orders_end = min(orders_end, p_start)
            p_end = returned_idx[0] if returned_idx and returned_idx[0] > p_start else len(df)
            people_block = df.iloc[p_start + 1 : p_end][["Row ID", "Order ID"]].copy()
            people_block.columns = ["person", "region"]
            people_df = people_block.dropna().reset_index(drop=True)
            for c in ("person", "region"):
                people_df[c] = people_df[c].astype("string").str.strip()

        if returned_idx:
            r_start = returned_idx[0]
            orders_end = min(orders_end, r_start)
            ret_block = df.iloc[r_start + 1 :][["Row ID", "Order ID"]].copy()
            ret_block.columns = ["returned", "order_id"]
            returns_df = ret_block.dropna().reset_index(drop=True)
            for c in ("returned", "order_id"):
                returns_df[c] = returns_df[c].astype("string").str.strip()

    orders_df = df.iloc[:orders_end].copy()
    return orders_df, people_df, returns_df


def clean_transactions(
    raw_df: pd.DataFrame,
    encoding: str = "unknown",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw transaction records and return cleaned DataFrame + audit summary."""
    raw_rows_total = len(raw_df)
    orders_df, people_df, returns_df = split_embedded_sheets(raw_df)
    embedded_non_order_rows = raw_rows_total - len(orders_df)

    df = orders_df.copy()
    raw_rows = len(df)
    df.columns = [_to_snake(c) for c in df.columns]

    # Parse dates strictly on order rows
    for col in ("order_date", "ship_date"):
        parsed = pd.to_datetime(df[col], format="mixed", errors="coerce")
        bad_count = int(parsed.isna().sum())
        if bad_count > 0:
            raise ValueError(f"Found {bad_count} unparseable dates in '{col}'")
        df[col] = parsed

    # Numeric coercion
    for col in ("sales", "quantity", "discount", "profit"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains non-numeric/missing values after coercion")

    # Strip whitespace in string columns
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip()

    # Check missing values before handling
    null_counts = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    if "postal_code" in df.columns:
        postal_num = pd.to_numeric(df["postal_code"], errors="coerce")
        df["postal_code"] = postal_num.fillna(0).astype("Int64").astype(str).str.zfill(5)

    # Remove exact duplicate rows ignoring row_id
    dedup_subset = [c for c in df.columns if c != "row_id"]
    dup_count = int(df.duplicated(subset=dedup_subset, keep="first").sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=dedup_subset, keep="first").copy()

    # Validate sales / profit signs
    non_positive_sales = int((df["sales"] <= 0).sum())
    if non_positive_sales > 0:
        df = df[df["sales"] > 0].copy()

    negative_profit_rows = int((df["profit"] < 0).sum())  # Legitimate discount losses; retained!

    # Enrich with Returns flag if embedded returns sheet existed
    if not returns_df.empty and "order_id" in df.columns:
        returned_ids = set(returns_df.loc[returns_df["returned"].str.lower() == "yes", "order_id"].tolist())
        df["is_returned"] = df["order_id"].isin(returned_ids)
    else:
        df["is_returned"] = False

    # Enrich with regional manager if embedded people sheet existed
    if not people_df.empty and "region" in df.columns:
        mgr_map = dict(zip(people_df["region"], people_df["person"]))
        df["regional_manager"] = df["region"].map(mgr_map)

    # Outlier audit (documented, retained because bulk B2B orders represent real revenue)
    p99_sales = float(df["sales"].quantile(0.99))
    high_value_orders = int((df["sales"] > p99_sales).sum())

    # Shipping lead time feature
    df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days
    df = df.sort_values(["order_date", "order_id"] if "order_id" in df.columns else ["order_date"]).reset_index(drop=True)

    returned_sales = float(df.loc[df["is_returned"], "sales"].sum())
    total_sales = float(df["sales"].sum())

    summary: dict[str, Any] = {
        "encoding_used": encoding,
        "raw_csv_rows_total": raw_rows_total,
        "embedded_non_order_rows_split": embedded_non_order_rows,
        "embedded_people_rows": int(len(people_df)),
        "embedded_returns_rows": int(len(returns_df)),
        "raw_order_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "duplicates_removed": dup_count,
        "non_positive_sales_removed": non_positive_sales,
        "null_counts_raw": null_counts,
        "negative_profit_rows_retained": negative_profit_rows,
        "returned_order_lines": int(df["is_returned"].sum()),
        "returned_unique_orders": int(df.loc[df["is_returned"], "order_id"].nunique()) if "order_id" in df.columns else 0,
        "returned_sales": round(returned_sales, 2),
        "return_rate_sales_pct": round(returned_sales / total_sales * 100, 2) if total_sales > 0 else 0.0,
        "p99_order_line_sales": round(p99_sales, 2),
        "high_value_order_lines_gt_p99_retained": high_value_orders,
        "date_min": df["order_date"].min().strftime("%Y-%m-%d"),
        "date_max": df["order_date"].max().strftime("%Y-%m-%d"),
        "distinct_orders": int(df["order_id"].nunique()) if "order_id" in df.columns else None,
        "distinct_customers": int(df["customer_id"].nunique()) if "customer_id" in df.columns else None,
        "total_sales": round(total_sales, 2),
        "net_sales_excl_returns": round(total_sales - returned_sales, 2),
        "total_profit": round(float(df["profit"].sum()), 2),
        "profit_margin_pct": round(float(df["profit"].sum() / total_sales * 100), 2),
    }
    return df, summary


def _aggregate_group(df: pd.DataFrame, date_col: str, freq: str, group_col: str | None) -> pd.DataFrame:
    agg_spec: dict[str, tuple[str, str]] = {
        "sales": ("sales", "sum"),
        "profit": ("profit", "sum"),
        "quantity": ("quantity", "sum"),
        "avg_discount": ("discount", "mean"),
    }
    if "order_id" in df.columns:
        agg_spec["orders"] = ("order_id", "nunique")
    else:
        agg_spec["orders"] = ("sales", "count")

    if group_col is None:
        grouped = (
            df.set_index(date_col)
            .resample(freq)
            .agg(**agg_spec)
        )
        full_idx = pd.date_range(grouped.index.min(), grouped.index.max(), freq=freq)
        grouped = grouped.reindex(full_idx)
        grouped.index.name = "date"
        for col in ("sales", "profit", "quantity", "orders"):
            grouped[col] = grouped[col].fillna(0.0)
        grouped["avg_discount"] = grouped["avg_discount"].fillna(0.0)
        return grouped.reset_index()

    min_d = df[date_col].min()
    max_d = df[date_col].max()
    # Compute global calendar index matching resample(freq) bounds
    anchor = df.set_index(date_col).resample(freq).size()
    full_idx = pd.date_range(anchor.index.min(), anchor.index.max(), freq=freq)
    frames: list[pd.DataFrame] = []
    for grp_val, sub in df.groupby(group_col, observed=True):
        g = sub.set_index(date_col).resample(freq).agg(**agg_spec)
        g = g.reindex(full_idx)
        g.index.name = "date"
        for col in ("sales", "profit", "quantity", "orders"):
            g[col] = g[col].fillna(0.0)
        g["avg_discount"] = g["avg_discount"].fillna(0.0)
        g[group_col] = str(grp_val)
        frames.append(g.reset_index())
    _ = (min_d, max_d)
    return pd.concat(frames, ignore_index=True).sort_values([group_col, "date"]).reset_index(drop=True)


def build_monthly_series(
    df: pd.DataFrame,
    group_col: str | None = None,
    min_coverage_days: int = 25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate transactions to continuous month-start (MS) calendar."""
    min_d = df["order_date"].min()
    max_d = df["order_date"].max()

    trimmed_df = df.copy()
    trimmed_first = False
    trimmed_last = False

    # Check coverage of first month
    first_month_end = (min_d + pd.offsets.MonthEnd(0))
    if (first_month_end - min_d).days + 1 < min_coverage_days:
        trimmed_df = trimmed_df[trimmed_df["order_date"] > first_month_end]
        trimmed_first = True

    # Check coverage of last month
    last_month_start = max_d.replace(day=1)
    if (max_d - last_month_start).days + 1 < min_coverage_days:
        trimmed_df = trimmed_df[trimmed_df["order_date"] < last_month_start]
        trimmed_last = True

    out = _aggregate_group(trimmed_df, "order_date", MONTHLY_FREQ, group_col)
    meta = {
        "freq": MONTHLY_FREQ,
        "trimmed_first_month": trimmed_first,
        "trimmed_last_month": trimmed_last,
        "start_date": out["date"].min().strftime("%Y-%m-%d"),
        "end_date": out["date"].max().strftime("%Y-%m-%d"),
        "n_periods": int(out["date"].nunique()),
        "total_sales": round(float(out["sales"].sum()), 2),
    }
    return out, meta


def build_weekly_series(
    df: pd.DataFrame,
    group_col: str | None = None,
    trim_partial_edges: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate transactions to complete Mon-Sun weeks (W-SUN)."""
    min_d = df["order_date"].min()
    max_d = df["order_date"].max()

    if trim_partial_edges:
        first_monday = min_d if min_d.weekday() == 0 else min_d + pd.Timedelta(days=7 - min_d.weekday())
        last_sunday = max_d if max_d.weekday() == 6 else max_d - pd.Timedelta(days=max_d.weekday() + 1)
        filtered = df[(df["order_date"] >= first_monday) & (df["order_date"] <= last_sunday)].copy()
        trimmed_rows = int(len(df) - len(filtered))
    else:
        first_monday = min_d
        last_sunday = max_d
        filtered = df.copy()
        trimmed_rows = 0

    out = _aggregate_group(filtered, "order_date", WEEKLY_FREQ, group_col)
    meta = {
        "freq": WEEKLY_FREQ,
        "trim_partial_edges": trim_partial_edges,
        "first_complete_monday": first_monday.strftime("%Y-%m-%d"),
        "last_complete_sunday": last_sunday.strftime("%Y-%m-%d"),
        "edge_rows_trimmed": trimmed_rows,
        "start_date": out["date"].min().strftime("%Y-%m-%d"),
        "end_date": out["date"].max().strftime("%Y-%m-%d"),
        "n_periods": int(out["date"].nunique()),
        "total_sales": round(float(out["sales"].sum()), 2),
    }
    return out, meta


def prepare_all_datasets(
    raw_path: Path = RAW_DATA_PATH,
    out_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Run full cleaning & aggregation pipeline and persist processed CSVs + summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df, enc = load_raw_csv(raw_path)
    cleaned, summary = clean_transactions(raw_df, encoding=enc)

    monthly_total, m_meta = build_monthly_series(cleaned, group_col=None)
    monthly_cat, _ = build_monthly_series(cleaned, group_col="category")
    monthly_reg, _ = build_monthly_series(cleaned, group_col="region")

    weekly_total, w_meta = build_weekly_series(cleaned, group_col=None, trim_partial_edges=True)
    weekly_cat, _ = build_weekly_series(cleaned, group_col="category", trim_partial_edges=True)

    # Verify conservation of revenue across segments
    assert np.isclose(monthly_total["sales"].sum(), monthly_cat["sales"].sum(), atol=1e-2), (
        "Monthly category sales do not sum to monthly total sales"
    )
    assert np.isclose(weekly_total["sales"].sum(), weekly_cat["sales"].sum(), atol=1e-2), (
        "Weekly category sales do not sum to weekly total sales"
    )

    cleaned.to_csv(out_dir / "superstore_cleaned.csv", index=False)
    monthly_total.to_csv(out_dir / "monthly_total.csv", index=False)
    monthly_cat.to_csv(out_dir / "monthly_by_category.csv", index=False)
    monthly_reg.to_csv(out_dir / "monthly_by_region.csv", index=False)
    weekly_total.to_csv(out_dir / "weekly_total.csv", index=False)
    weekly_cat.to_csv(out_dir / "weekly_by_category.csv", index=False)

    _, people_df, returns_df = split_embedded_sheets(raw_df)
    if not people_df.empty:
        people_df.to_csv(out_dir / "people.csv", index=False)
    if not returns_df.empty:
        returns_df.to_csv(out_dir / "returns.csv", index=False)

    summary["monthly_series"] = m_meta
    summary["weekly_series"] = w_meta

    with (out_dir / "cleaning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    info = prepare_all_datasets()
    print(json.dumps(info, indent=2))
