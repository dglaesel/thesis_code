#!/usr/bin/env python3
"""
Preprocess raw Databento 1-minute equity CSVs for the pairs trading pipeline.

Adapts the petroleum prepare_historical_data.py pattern for equities:
  - No contract rolls (cash equities / ETFs)
  - ET timezone (America/New_York)
  - NYSE regular trading hours: 9:30-16:00 ET

Pipeline (per pair):
  1. Load raw 1-min CSVs (Databento ohlcv-1m)
  2. Convert timestamps to ET, filter to NYSE RTH
  3. Aggregate to requested intraday frequencies (5min, 15min, 30min)
  4. Inner-join paired legs on timestamp
  5. Extract daily closes (last RTH bar per day)
  6. Compute gap-aware 5-min returns and daily realized variance
  7. Output: aligned.csv per frequency, daily.csv, daily_rv.csv,
     preprocessing_report.json

Usage:
  python scripts/equities_prepare_data.py [--pairs V_MA XLF_VFH] \\
      [--raw-dir DIR] [--out-dir DIR] [--frequencies 5min 15min 30min]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ET = "America/New_York"

PAIR_MAP = {
    "V_MA": ("V", "MA"),
    "XLF_VFH": ("XLF", "VFH"),
    "XLE_VDE": ("XLE", "VDE"),
    "QQQ_XLK": ("QQQ", "XLK"),
    "SPY_IVV": ("SPY", "IVV"),
    "KO_PEP": ("KO", "PEP"),
    "XOM_CVX": ("XOM", "CVX"),
}


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_databento_1min(path: str) -> pd.DataFrame:
    """Load a Databento equity ohlcv-1m CSV, parse timestamps as UTC."""
    df = pd.read_csv(
        path,
        usecols=["timestamp", "open", "high", "low", "close", "volume"],
        parse_dates=["timestamp"],
    )
    # Ensure UTC
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Timezone conversion + RTH filter
# ---------------------------------------------------------------------------
def convert_to_et_and_filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Convert timestamps to ET and filter to NYSE RTH (9:30-16:00 ET)."""
    df = df.copy()
    df["ts_et"] = df["timestamp"].dt.tz_convert(ET)

    # RTH mask: 9:30-15:59 (bars starting at these times)
    hour = df["ts_et"].dt.hour
    minute = df["ts_et"].dt.minute
    rth_mask = ((hour == 9) & (minute >= 30)) | ((hour >= 10) & (hour <= 15))

    df = df[rth_mask].copy()
    df = df.sort_values("ts_et").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Intraday aggregation
# ---------------------------------------------------------------------------
def aggregate_to_frequency(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Aggregate 1-min RTH bars to the specified frequency using pandas resample.

    OHLCV aggregation: open=first, high=max, low=min, close=last, volume=sum.
    Also counts n_bars per bin. Drops bins with n_bars == 0.
    """
    work = df.set_index("ts_et")[["open", "high", "low", "close", "volume"]].copy()

    agg = work.resample(freq, closed="left", label="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        n_bars=("open", "count"),
    )

    # Drop empty bins
    agg = agg[agg["n_bars"] > 0].copy()
    agg = agg.reset_index()
    agg.rename(columns={"ts_et": "timestamp"}, inplace=True)

    return agg


# ---------------------------------------------------------------------------
# 4. Pair alignment
# ---------------------------------------------------------------------------
def align_pair(
    df_a: pd.DataFrame, df_b: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Inner-join two aggregated DataFrames on timestamp. Returns merged df + report."""
    merged = pd.merge(df_a, df_b, on="timestamp", suffixes=("_a", "_b"))

    report = {
        "bars_a": len(df_a),
        "bars_b": len(df_b),
        "aligned_bars": len(merged),
        "alignment_pct": round(
            len(merged) / max(len(df_a), len(df_b)) * 100, 1
        ),
    }
    return merged, report


# ---------------------------------------------------------------------------
# 5. Daily closes
# ---------------------------------------------------------------------------
def extract_daily_closes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract daily closing prices: group RTH 1-min bars by date,
    take the last close per day.
    """
    work = df.copy()
    work["date"] = work["ts_et"].dt.date
    daily = work.groupby("date").agg(close=("close", "last")).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


# ---------------------------------------------------------------------------
# 6. Gap-aware 5-minute returns
# ---------------------------------------------------------------------------
def compute_5min_returns(
    df: pd.DataFrame, max_gap_minutes: int = 10
) -> pd.DataFrame:
    """
    Compute 5-min log-returns from 1-min RTH bars, discarding any return
    that spans a gap longer than max_gap_minutes (overnight / between-day).
    """
    work = df.set_index("ts_et")[["close"]].copy()

    # Resample to 5-min: last close in each 5-min bin
    close_5m = work["close"].resample("5min").last().dropna()

    bars = pd.DataFrame({"close": close_5m}).reset_index()
    bars.columns = ["ts_et", "close"]

    # Time gap between consecutive 5-min bars (minutes)
    bars["dt_minutes"] = bars["ts_et"].diff().dt.total_seconds() / 60.0

    # Log returns
    bars["log_return"] = np.log(bars["close"]).diff()

    # Flag returns spanning a gap (session break, overnight)
    bars["gap_flag"] = bars["dt_minutes"] > max_gap_minutes

    # NaN out gap-spanning returns
    bars.loc[bars["gap_flag"], "log_return"] = np.nan

    # First row has no return
    bars.loc[bars.index[0], "log_return"] = np.nan

    # Assign date for daily grouping
    bars["date"] = bars["ts_et"].dt.date

    return bars[["ts_et", "close", "log_return", "dt_minutes", "gap_flag", "date"]]


# ---------------------------------------------------------------------------
# 7. Daily realized variance
# ---------------------------------------------------------------------------
def compute_daily_rv(
    bars_5m: pd.DataFrame, min_returns_per_day: int = 30
) -> pd.DataFrame:
    """
    Daily realized variance = sum of squared 5-min log-returns.
    Days with fewer than min_returns_per_day valid returns get RV = NaN.
    """
    valid = bars_5m.dropna(subset=["log_return"]).copy()

    rv = valid.groupby("date").agg(
        rv=("log_return", lambda x: (x**2).sum()),
        n_returns=("log_return", "count"),
    ).reset_index()

    rv["date"] = pd.to_datetime(rv["date"])

    # Require minimum observation count
    rv.loc[rv["n_returns"] < min_returns_per_day, "rv"] = np.nan

    return rv


# ---------------------------------------------------------------------------
# 8. Full pipeline for one pair
# ---------------------------------------------------------------------------
def process_pair(
    raw_dir: str,
    out_dir: str,
    pair_name: str,
    ticker_a: str,
    ticker_b: str,
    frequencies: list[str],
) -> dict:
    """Full preprocessing pipeline for one equity pair."""
    print(f"\n{'='*60}")
    print(f"Processing pair: {pair_name} ({ticker_a}/{ticker_b})")
    print(f"{'='*60}")

    pair_dir = os.path.join(out_dir, pair_name)
    os.makedirs(pair_dir, exist_ok=True)

    pair_report: dict = {
        "pair_name": pair_name,
        "leg_a": ticker_a,
        "leg_b": ticker_b,
    }

    # --- Load ---
    print(f"\nLoading {ticker_a}...")
    path_a = os.path.join(raw_dir, f"{ticker_a}.csv")
    if not os.path.exists(path_a):
        print(f"ERROR: Raw file not found: {path_a}", file=sys.stderr)
        sys.exit(1)
    df_a_raw = load_databento_1min(path_a)
    print(f"  {len(df_a_raw):,} rows loaded")

    print(f"Loading {ticker_b}...")
    path_b = os.path.join(raw_dir, f"{ticker_b}.csv")
    if not os.path.exists(path_b):
        print(f"ERROR: Raw file not found: {path_b}", file=sys.stderr)
        sys.exit(1)
    df_b_raw = load_databento_1min(path_b)
    print(f"  {len(df_b_raw):,} rows loaded")

    pair_report["raw_rows"] = {
        ticker_a: len(df_a_raw),
        ticker_b: len(df_b_raw),
    }

    # --- Convert to ET + RTH filter ---
    print(f"\nConverting to ET and filtering to NYSE RTH (9:30-16:00)...")
    df_a = convert_to_et_and_filter_rth(df_a_raw)
    df_b = convert_to_et_and_filter_rth(df_b_raw)
    print(f"  {ticker_a}: {len(df_a):,} RTH bars (from {len(df_a_raw):,} raw)")
    print(f"  {ticker_b}: {len(df_b):,} RTH bars (from {len(df_b_raw):,} raw)")

    pair_report["rth_rows"] = {
        ticker_a: len(df_a),
        ticker_b: len(df_b),
    }

    # --- Per-frequency aggregation + alignment ---
    pair_report["frequencies"] = {}
    for freq in frequencies:
        print(f"\nAggregating to {freq}...")
        agg_a = aggregate_to_frequency(df_a, freq)
        agg_b = aggregate_to_frequency(df_b, freq)
        print(f"  {ticker_a}: {len(agg_a):,} bars")
        print(f"  {ticker_b}: {len(agg_b):,} bars")

        print(f"  Aligning {ticker_a}/{ticker_b} at {freq}...")
        aligned, align_report = align_pair(agg_a, agg_b)

        n_trading_days = aligned["timestamp"].dt.date.nunique()
        bars_per_day = len(aligned) / max(n_trading_days, 1)

        print(
            f"  Aligned: {align_report['aligned_bars']:,} bars "
            f"({align_report['alignment_pct']}%), "
            f"{n_trading_days} trading days, "
            f"{bars_per_day:.1f} bars/day"
        )

        # Save
        freq_dir = os.path.join(pair_dir, freq)
        os.makedirs(freq_dir, exist_ok=True)
        aligned_path = os.path.join(freq_dir, "aligned.csv")
        aligned.to_csv(aligned_path, index=False)
        print(f"  Saved {aligned_path}")

        pair_report["frequencies"][freq] = {
            **align_report,
            "trading_days": n_trading_days,
            "bars_per_day": round(bars_per_day, 1),
        }

    # --- Daily closes ---
    print(f"\nExtracting daily closes...")
    daily_a = extract_daily_closes(df_a)
    daily_b = extract_daily_closes(df_b)
    print(f"  {ticker_a}: {len(daily_a)} trading days")
    print(f"  {ticker_b}: {len(daily_b)} trading days")

    daily_merged = pd.merge(
        daily_a, daily_b, on="date", suffixes=("_a", "_b")
    )
    daily_path = os.path.join(pair_dir, "daily.csv")
    daily_merged.to_csv(daily_path, index=False)
    print(f"  Saved {daily_path} ({len(daily_merged)} aligned trading days)")

    pair_report["daily_closes"] = {
        ticker_a: len(daily_a),
        ticker_b: len(daily_b),
        "aligned_days": len(daily_merged),
        "date_range_start": str(daily_merged["date"].min()),
        "date_range_end": str(daily_merged["date"].max()),
    }

    # --- 5-min returns (gap-aware) ---
    print(f"\nComputing gap-aware 5-min returns for {ticker_a}...")
    ret5_a = compute_5min_returns(df_a)
    n_valid_a = ret5_a["log_return"].notna().sum()
    n_gap_a = ret5_a["gap_flag"].sum()
    print(
        f"  Total 5-min bars: {len(ret5_a):,}, "
        f"valid returns: {n_valid_a:,}, "
        f"gap-spanning: {n_gap_a:,}"
    )

    print(f"Computing gap-aware 5-min returns for {ticker_b}...")
    ret5_b = compute_5min_returns(df_b)
    n_valid_b = ret5_b["log_return"].notna().sum()
    n_gap_b = ret5_b["gap_flag"].sum()
    print(
        f"  Total 5-min bars: {len(ret5_b):,}, "
        f"valid returns: {n_valid_b:,}, "
        f"gap-spanning: {n_gap_b:,}"
    )

    # --- Daily RV ---
    print(f"\nComputing daily realized variance...")
    rv_a = compute_daily_rv(ret5_a)
    rv_b = compute_daily_rv(ret5_b)
    n_rv_valid_a = rv_a["rv"].notna().sum()
    n_rv_valid_b = rv_b["rv"].notna().sum()
    print(f"  {ticker_a}: {len(rv_a)} trading days, {n_rv_valid_a} with valid RV")
    print(f"  {ticker_b}: {len(rv_b)} trading days, {n_rv_valid_b} with valid RV")

    # Merge RV for both legs (inner join on date)
    rv_merged = rv_a.merge(rv_b, on="date", suffixes=("_a", "_b"))
    rv_path = os.path.join(pair_dir, "daily_rv.csv")
    rv_merged.to_csv(rv_path, index=False)
    print(f"  Saved {rv_path} ({len(rv_merged)} aligned trading days)")

    pair_report["daily_rv"] = {
        ticker_a: {
            "days": len(rv_a),
            "valid": int(n_rv_valid_a),
            "mean_rv": float(rv_a["rv"].mean()) if n_rv_valid_a > 0 else None,
        },
        ticker_b: {
            "days": len(rv_b),
            "valid": int(n_rv_valid_b),
            "mean_rv": float(rv_b["rv"].mean()) if n_rv_valid_b > 0 else None,
        },
        "aligned_days": len(rv_merged),
    }

    pair_report["returns_5m"] = {
        ticker_a: {"total": len(ret5_a), "valid": int(n_valid_a), "gaps": int(n_gap_a)},
        ticker_b: {"total": len(ret5_b), "valid": int(n_valid_b), "gaps": int(n_gap_b)},
    }

    # --- Save report ---
    report_path = os.path.join(pair_dir, "preprocessing_report.json")
    with open(report_path, "w") as f:
        json.dump(pair_report, f, indent=2, default=str)
    print(f"\n  Report saved to {report_path}")

    return pair_report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Databento 1-min equity CSVs for pairs trading"
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=["V_MA", "XLF_VFH"],
        help="Which pairs to process (e.g. V_MA XLF_VFH XOM_CVX). "
             "Default: V_MA XLF_VFH.",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/equities/databento_1m",
        help="Directory containing raw {TICKER}.csv files",
    )
    parser.add_argument(
        "--out-dir",
        default="data/equities/processed",
        help="Output directory (pair subdirs created automatically)",
    )
    parser.add_argument(
        "--frequencies",
        nargs="*",
        default=["5min", "15min", "30min"],
        help="Intraday frequencies to aggregate to (default: 5min 15min 30min)",
    )
    args = parser.parse_args()

    # Validate pair names
    for pair in args.pairs:
        if pair not in PAIR_MAP:
            print(
                f"ERROR: Unknown pair '{pair}'. "
                f"Available: {', '.join(PAIR_MAP.keys())}",
                file=sys.stderr,
            )
            sys.exit(1)

    print(f"Equity data preparation")
    print(f"  Pairs: {args.pairs}")
    print(f"  Raw dir: {args.raw_dir}")
    print(f"  Out dir: {args.out_dir}")
    print(f"  Frequencies: {args.frequencies}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Process each pair
    all_reports = {}
    for pair_name in args.pairs:
        ticker_a, ticker_b = PAIR_MAP[pair_name]
        report = process_pair(
            args.raw_dir,
            args.out_dir,
            pair_name,
            ticker_a,
            ticker_b,
            args.frequencies,
        )
        all_reports[pair_name] = report

    # Print final summary
    print(f"\n{'='*60}")
    print(f"Preprocessing complete.")
    print(f"{'='*60}")
    for pair_name, report in all_reports.items():
        ticker_a = report["leg_a"]
        ticker_b = report["leg_b"]
        daily_info = report.get("daily_closes", {})
        print(
            f"  {pair_name}: {daily_info.get('aligned_days', '?')} trading days, "
            f"{daily_info.get('date_range_start', '?')} to "
            f"{daily_info.get('date_range_end', '?')}"
        )
        for freq, finfo in report.get("frequencies", {}).items():
            print(
                f"    {freq}: {finfo['aligned_bars']:,} aligned bars, "
                f"{finfo['bars_per_day']} bars/day"
            )


if __name__ == "__main__":
    main()
