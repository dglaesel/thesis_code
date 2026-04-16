#!/usr/bin/env python3
"""Download payment-sector basket daily close prices via yfinance.

Basket: V, MA, PYPL, SQ, AXP, FIS, FISV, GPN
Period: 2013-01-01 to 2025-12-31
Output: data/equities/payment_basket/daily_close.csv

Note: PYPL IPO Jul 2015, SQ IPO Nov 2015 — those columns are NaN before IPO.

Usage:
    python scripts/experimental/pca_equities/download_basket.py
"""
import os
import sys

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance not installed. Run: pip install yfinance")
    sys.exit(1)

import pandas as pd

TICKERS = ["V", "MA", "PYPL", "SQ", "AXP", "FIS", "FISV", "GPN"]
START = "2015-01-01"
END = "2025-12-31"

OUT_DIR = os.path.join("data", "equities", "payment_basket")
OUT_PATH = os.path.join(OUT_DIR, "daily_close.csv")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Downloading {len(TICKERS)} tickers: {TICKERS}")
    print(f"Period: {START} to {END}")

    data = yf.download(TICKERS, start=START, end=END, auto_adjust=True)

    # yfinance returns MultiIndex columns (Price, Ticker) — extract Close
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data

    # Ensure all tickers present
    for t in TICKERS:
        if t not in close.columns:
            print(f"WARNING: {t} not found in downloaded data")

    close.index.name = "date"
    close = close[TICKERS]  # enforce column order

    # Report
    print(f"\nShape: {close.shape}")
    print(f"Date range: {close.index[0].date()} to {close.index[-1].date()}")
    print(f"\nFirst valid date per ticker:")
    for t in TICKERS:
        first_valid = close[t].first_valid_index()
        print(f"  {t:5s}: {first_valid.date() if first_valid else 'MISSING'}")

    print(f"\nNaN counts:")
    print(close.isna().sum().to_string())

    close.to_csv(OUT_PATH)
    print(f"\nSaved to {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
