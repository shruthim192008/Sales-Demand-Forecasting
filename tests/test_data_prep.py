"""Unit tests for data loading, encoding fallback, embedded sheet splitting, and aggregation."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import (
    build_monthly_series,
    build_weekly_series,
    clean_transactions,
    load_raw_csv,
    split_embedded_sheets,
)


def _sample_orders_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Row ID": [1, 2, 3, 4, 5],
            "Order ID": ["O-1", "O-2", "O-2", "O-3", "O-4"],
            "Order Date": ["2020-01-03", "2020-01-06", "2020-01-06", "2020-01-19", "2020-01-22"],
            "Ship Date": ["2020-01-05", "2020-01-08", "2020-01-08", "2020-01-21", "2020-01-25"],
            "Category": ["Furniture", "Technology", "Technology", "Office Supplies", "Furniture"],
            "Sub-Category": ["Chairs", "Phones", "Phones", "Paper", "Tables"],
            "Region": ["West", "East", "East", "Central", "South"],
            "Sales": [100.0, 250.0, 250.0, 50.0, 400.0],
            "Quantity": [2, 1, 1, 5, 2],
            "Discount": [0.0, 0.2, 0.2, 0.0, 0.5],
            "Profit": [20.0, -15.0, -15.0, 10.0, -80.0],
            "Postal Code": [90001, np.nan, np.nan, 60601, 30301],
            "Product Name": ["Café Chair", "Pro Phone", "Pro Phone", "Paper Pack", "Oak Table"],
        }
    )


def test_cp1252_encoding_fallback(tmp_path: Path) -> None:
    df = _sample_orders_df()
    csv_path = tmp_path / "cp1252_superstore.csv"
    df.to_csv(csv_path, index=False, encoding="cp1252")

    loaded, enc = load_raw_csv(csv_path)
    assert enc in ("cp1252", "latin-1")
    assert len(loaded) == 5
    assert "Café Chair" in loaded["Product Name"].values


def test_split_embedded_sheets_and_clean() -> None:
    orders = _sample_orders_df().astype(object)
    extra = pd.DataFrame(
        [
            {"Row ID": "Person", "Order ID": "Region"},
            {"Row ID": "Alice", "Order ID": "West"},
            {"Row ID": "Returned", "Order ID": "Order ID"},
            {"Row ID": "Yes", "Order ID": "O-1"},
        ]
    )
    combined = pd.concat([orders, extra], ignore_index=True)

    o_part, p_part, r_part = split_embedded_sheets(combined)
    assert len(o_part) == 5
    assert len(p_part) == 1 and p_part.iloc[0]["person"] == "Alice"
    assert len(r_part) == 1 and r_part.iloc[0]["order_id"] == "O-1"

    cleaned, summary = clean_transactions(combined, encoding="utf-8")
    # 1 duplicate row (O-2) removed; negative profit rows retained
    assert len(cleaned) == 4
    assert summary["duplicates_removed"] == 1
    assert summary["negative_profit_rows_retained"] == 2
    assert summary["returned_order_lines"] == 1
    assert cleaned.loc[cleaned["order_id"] == "O-1", "is_returned"].iloc[0] == True


def test_weekly_boundary_trim_and_continuity() -> None:
    df, _ = clean_transactions(_sample_orders_df())
    # Dates: 2020-01-03 (Fri, trimmed), 2020-01-06 (Mon), 2020-01-19 (Sun), 2020-01-22 (Wed, trimmed)
    weekly, meta = build_weekly_series(df, group_col=None, trim_partial_edges=True)
    assert meta["edge_rows_trimmed"] == 2
    assert len(weekly) == 2
    assert np.isclose(weekly["sales"].sum(), 300.0)
    diffs = weekly["date"].diff().dropna().dt.days.unique()
    assert list(diffs) == [7]


def test_monthly_continuity() -> None:
    df, _ = clean_transactions(_sample_orders_df())
    # Add a March order so February is an empty gap month
    mar_row = df.iloc[[0]].copy()
    mar_row["order_date"] = pd.Timestamp("2020-03-10")
    mar_row["sales"] = 99.0
    combined = pd.concat([df, mar_row], ignore_index=True)

    monthly, _ = build_monthly_series(combined, group_col=None, min_coverage_days=1)
    assert list(monthly["date"].dt.strftime("%Y-%m-%d")) == [
        "2020-01-01",
        "2020-02-01",
        "2020-03-01",
    ]
    assert monthly.loc[monthly["date"] == "2020-02-01", "sales"].iloc[0] == 0.0
