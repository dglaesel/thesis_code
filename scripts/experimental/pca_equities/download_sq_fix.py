#!/usr/bin/env python3
"""Fix missing SQ data in the payment basket CSV.

Square Inc renamed to Block Inc and changed ticker from SQ to XYZ
in December 2025. yfinance can't find SQ anymore.

Strategy: download XYZ (which has SQ's full history under the new ticker),
merge into the existing daily_close.csv under the column name 'SQ'.

Usage:
    python scripts/experimental/pca_equities/download_sq_fix.py
"""
import os
import sys

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance not installed. Run: pip install yfinance")
    sys.exit(1)

import pandas as pd

BASKET_PATH = os.path.join("data", "equities", "payment_basket", "daily_close.csv")


def main():
    if not os.path.exists(BASKET_PATH):
        print(f"ERROR: {BASKET_PATH} not found. Run download_basket.py first.")
        sys.exit(1)

    basket = pd.read_csv(BASKET_PATH, index_col="date", parse_dates=True)
    print(f"Loaded basket: {basket.shape}")
    print(f"SQ NaN count: {basket['SQ'].isna().sum()} / {len(basket)}")

    # Try XYZ (Block Inc, formerly Square)
    print("\nDownloading XYZ (Block Inc, formerly SQ)...")
    xyz = yf.download("XYZ", start="2015-11-01", end="2025-12-31", auto_adjust=True)

    if isinstance(xyz.columns, pd.MultiIndex):
        close = xyz["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        close = xyz["Close"]

    print(f"  XYZ rows: {len(close)}")
    print(f"  Date range: {close.index[0].date()} to {close.index[-1].date()}")

    # If XYZ fails too, try SQ with different params
    if len(close) < 100:
        print("  XYZ has too few rows, trying SQ with period='max'...")
        sq = yf.download("SQ", period="max", auto_adjust=True)
        if isinstance(sq.columns, pd.MultiIndex):
            close = sq["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            close = sq["Close"]
        print(f"  SQ rows: {len(close)}")

    if len(close) < 100:
        print("\nFAILED: Could not download SQ/XYZ data.")
        print("Proceeding without SQ is fine — 7 stocks is enough for PCA (k=2-3).")
        print("To remove SQ column entirely:")
        basket_clean = basket.drop(columns=["SQ"])
        out_path = BASKET_PATH.replace(".csv", "_no_sq.csv")
        basket_clean.to_csv(out_path)
        print(f"  Saved 7-stock basket to {out_path}")
        return

    # Merge into basket
    close.index = pd.to_datetime(close.index).tz_localize(None)
    basket.index = pd.to_datetime(basket.index).tz_localize(None)

    # Fill SQ column with XYZ data
    matched = 0
    for date in basket.index:
        if date in close.index:
            basket.loc[date, "SQ"] = close.loc[date]
            matched += 1

    remaining_nan = basket["SQ"].isna().sum()
    print(f"\n  Matched {matched} dates, remaining NaN: {remaining_nan}")
    print(f"  SQ first valid: {basket['SQ'].first_valid_index().date()}")
    print(f"  SQ last valid: {basket['SQ'].last_valid_index().date()}")

    basket.to_csv(BASKET_PATH)
    print(f"\n  Updated {BASKET_PATH}")
    print(f"  File size: {os.path.getsize(BASKET_PATH) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
