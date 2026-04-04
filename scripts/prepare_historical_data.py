#!/usr/bin/env python3
"""
Preprocess raw Databento 1-minute CSVs for the historical study.

Pipeline (per pair):
  1. Load raw 1-min CSVs (Databento GLBX.MDP3, ohlcv-1m)
  2. Validate: duplicates, OHLC violations, extreme returns
  3. Detect contract rolls via instrument_id
  4. Convert to CT (America/Chicago), assign CME trading dates
  5. Compute gap-aware 5-min returns (NaN across session breaks)
  6. Compute daily realized variance from valid 5-min returns
  7. Aggregate to hourly OHLCV with partial-bar flags
  8. Inner-join paired instruments on hour_bin
  9. Output: hourly.csv, returns_5m.csv, daily_rv.csv, validation_report.json

Reference documents:
  - prompts/historical/historical_study_plan.md  (§2.3–2.6, §4.1)
  - prompts/historical/gap_handling_reference_v2.md (§3–§8)

Usage:
  python scripts/prepare_historical_data.py [--raw-dir DIR] [--out-dir DIR]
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
CT = "America/Chicago"

# Pair definitions: (name, leg_a_file, leg_b_file, exchange)
PAIRS = [
    ("soybean_crush", "ZS_1m.csv", "ZL_1m.csv", "CBOT"),
    ("petroleum", "HO_1m.csv", "RB_1m.csv", "NYMEX"),
]

# NYMEX day-session hours (CT) for Whittle/ESTAR: 8 AM – 2 PM (7 full bars)
NYMEX_DAY_HOURS = list(range(8, 15))  # 8,9,10,11,12,13,14
# CBOT day-session hours (CT) for Whittle/ESTAR: 9 AM – 12 PM (4 full bars)
CBOT_DAY_HOURS = list(range(9, 13))   # 9,10,11,12


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_databento_1min(path: str) -> pd.DataFrame:
    """Load a Databento ohlcv-1m CSV, parse timestamps as UTC."""
    df = pd.read_csv(
        path,
        usecols=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"],
        parse_dates=["ts_event"],
    )
    # Ensure UTC
    if df["ts_event"].dt.tz is None:
        df["ts_event"] = df["ts_event"].dt.tz_localize("UTC")
    df = df.sort_values("ts_event").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Validation
# ---------------------------------------------------------------------------
def validate_raw(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Run validation checks on raw 1-min data. Returns cleaned df + report."""
    report: dict = {"instrument": name}

    # Duplicate timestamps
    dupes = df.duplicated(subset=["ts_event"], keep=False)
    report["duplicate_timestamps"] = int(dupes.sum())
    df = df.drop_duplicates(subset=["ts_event"], keep="first").copy()

    # OHLC consistency
    ohlc_bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )
    report["ohlc_violations"] = int(ohlc_bad.sum())

    # Non-positive prices (CL went negative Apr 2020 — flag, don't remove)
    bad_price = df["close"] <= 0
    report["nonpositive_prices"] = int(bad_price.sum())

    # Zero-volume bars
    report["zero_volume_bars"] = int((df["volume"] == 0).sum())

    # Extreme 1-min returns (>3%)
    pct_chg = df["close"].pct_change().abs()
    extreme = pct_chg > 0.03
    report["extreme_1min_returns"] = int(extreme.sum())

    # Summary
    n_days = (df["ts_event"].max() - df["ts_event"].min()).days
    report["total_bars"] = len(df)
    report["calendar_days"] = n_days
    report["bars_per_day"] = round(len(df) / max(n_days, 1), 1)

    return df, report


# ---------------------------------------------------------------------------
# 3. Roll detection
# ---------------------------------------------------------------------------
def detect_rolls(df: pd.DataFrame) -> pd.DataFrame:
    """Mark roll events where instrument_id changes between bars."""
    df = df.copy()
    df["is_roll"] = df["instrument_id"] != df["instrument_id"].shift(1)
    df.loc[df.index[0], "is_roll"] = False
    n_rolls = int(df["is_roll"].sum())
    print(f"  Detected {n_rolls} contract rolls")
    return df


# ---------------------------------------------------------------------------
# 4. Timezone conversion + trading date assignment
# ---------------------------------------------------------------------------
def add_ct_and_trading_date(df: pd.DataFrame, exchange: str) -> pd.DataFrame:
    """Add ts_ct (CT timestamp) and trading_date columns."""
    df = df.copy()
    df["ts_ct"] = df["ts_event"].dt.tz_convert(CT)

    # CME trading date: bars before midnight belong to NEXT day's session
    # NYMEX session starts 5 PM CT, CBOT evening starts 7 PM CT
    cutoff_hour = 17 if exchange == "NYMEX" else 19
    evening_mask = df["ts_ct"].dt.hour >= cutoff_hour
    dates = df["ts_ct"].dt.date.copy()
    # Evening bars → next calendar day's trading date
    dates[evening_mask] = (df.loc[evening_mask, "ts_ct"] + pd.Timedelta(days=1)).dt.date
    df["trading_date"] = pd.to_datetime(dates)
    return df


# ---------------------------------------------------------------------------
# 5. Gap-aware 5-minute returns
# ---------------------------------------------------------------------------
def compute_5min_returns(
    df: pd.DataFrame, exchange: str, max_gap_minutes: int = 10
) -> pd.DataFrame:
    """
    Compute 5-min log-returns from 1-min bars, discarding any return
    that spans a gap longer than max_gap_minutes.

    Also NaN-out returns at contract roll bars.
    """
    work = df.set_index("ts_ct")[["close", "is_roll", "trading_date"]].copy()

    # Resample to 5-min: last close in each 5-min bin
    close_5m = work["close"].resample("5min").last().dropna()
    # Track if any roll occurred in each 5-min bin
    roll_5m = work["is_roll"].resample("5min").max().astype(bool)
    # Trading date: take the last value in each bin
    tdate_5m = work["trading_date"].resample("5min").last().dropna()

    bars = pd.DataFrame({
        "close": close_5m,
        "has_roll": roll_5m.reindex(close_5m.index, fill_value=False),
        "trading_date": tdate_5m.reindex(close_5m.index),
    })
    bars = bars.reset_index()
    bars.columns = ["ts_ct", "close", "has_roll", "trading_date"]

    # Time gap between consecutive 5-min bars (minutes)
    bars["dt_minutes"] = bars["ts_ct"].diff().dt.total_seconds() / 60.0

    # Log returns
    bars["log_return"] = np.log(bars["close"]).diff()

    # Flag returns spanning a gap (session break, missing data)
    bars["gap_flag"] = bars["dt_minutes"] > max_gap_minutes

    # NaN out gap-spanning returns and roll-spanning returns
    invalid = bars["gap_flag"] | bars["has_roll"]
    bars.loc[invalid, "log_return"] = np.nan

    # First row has no return
    bars.loc[bars.index[0], "log_return"] = np.nan

    return bars[["ts_ct", "close", "log_return", "dt_minutes", "gap_flag",
                 "has_roll", "trading_date"]]


# ---------------------------------------------------------------------------
# 6. Daily realized variance
# ---------------------------------------------------------------------------
def compute_daily_rv(
    bars_5m: pd.DataFrame, min_returns_per_day: int = 30
) -> pd.DataFrame:
    """
    Daily realized variance = sum of squared 5-min log-returns.
    Days with fewer than min_returns_per_day valid returns get RV = NaN.
    """
    valid = bars_5m.dropna(subset=["log_return"]).copy()

    rv = valid.groupby("trading_date").agg(
        rv=("log_return", lambda x: (x**2).sum()),
        n_returns=("log_return", "count"),
    ).reset_index()

    # Require minimum observation count
    rv.loc[rv["n_returns"] < min_returns_per_day, "rv"] = np.nan

    return rv


# ---------------------------------------------------------------------------
# 7. Hourly aggregation
# ---------------------------------------------------------------------------
def aggregate_to_bars(df: pd.DataFrame, exchange: str, freq: str = "1h") -> pd.DataFrame:
    """Aggregate 1-min bars to the given frequency OHLCV.

    Args:
        df: DataFrame with 1-min bars (must have 'ts_ct', 'open', 'high', 'low', 'close', 'volume').
        exchange: "NYMEX" or "CBOT" (for maintenance bin filtering).
        freq: Pandas frequency string, e.g. "1h", "15min", "30min".

    Returns:
        Aggregated DataFrame with columns: hour_bin, open, high, low, close,
        volume, n_bars, is_partial, is_day_session.
    """
    work = df.copy()
    work["hour_bin"] = work["ts_ct"].dt.floor(freq)

    agg = work.groupby("hour_bin").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        n_bars=("open", "count"),
    ).reset_index()

    # Drop NYMEX 4 PM CT maintenance bin (only for hourly — sub-hourly bins
    # within that hour are near-empty too)
    if exchange == "NYMEX":
        mask_4pm = agg["hour_bin"].dt.tz_convert(CT).dt.hour == 16
        n_dropped = mask_4pm.sum()
        agg = agg[~mask_4pm].copy()
        if n_dropped:
            print(f"  Dropped {n_dropped} NYMEX 4 PM CT maintenance bins")

    # Flag partial bars (expected count depends on frequency)
    freq_minutes = pd.tseries.frequencies.to_offset(freq).nanos // 60_000_000_000
    expected_per_bin = max(freq_minutes - 1, 1)
    agg["is_partial"] = agg["n_bars"] < (expected_per_bin * 0.9)

    # Day-session flag
    hour_ct = agg["hour_bin"].dt.tz_convert(CT).dt.hour
    if exchange == "CBOT":
        agg["is_day_session"] = hour_ct.isin(CBOT_DAY_HOURS)
    else:
        agg["is_day_session"] = hour_ct.isin(NYMEX_DAY_HOURS)

    # Drop empty bins
    agg = agg[agg["n_bars"] > 0].reset_index(drop=True)

    return agg


def aggregate_to_hourly(df: pd.DataFrame, exchange: str) -> pd.DataFrame:
    """Aggregate 1-min bars to hourly OHLCV (backward-compatible wrapper)."""
    return aggregate_to_bars(df, exchange, freq="1h")


# ---------------------------------------------------------------------------
# 8. Pair alignment
# ---------------------------------------------------------------------------
def align_pair(
    hourly_a: pd.DataFrame, hourly_b: pd.DataFrame, name_a: str, name_b: str
) -> tuple[pd.DataFrame, dict]:
    """Inner-join two hourly DataFrames on hour_bin. Returns merged df + report."""
    merged = hourly_a.merge(
        hourly_b, on="hour_bin", suffixes=(f"_{name_a}", f"_{name_b}")
    )

    report = {
        f"bars_{name_a}": len(hourly_a),
        f"bars_{name_b}": len(hourly_b),
        "aligned_bars": len(merged),
        "alignment_pct": round(
            len(merged) / max(len(hourly_a), len(hourly_b)) * 100, 1
        ),
    }
    print(
        f"  Alignment: {report['aligned_bars']} common hourly bars "
        f"({report['alignment_pct']}%)"
    )
    return merged, report


# ---------------------------------------------------------------------------
# 9. Full pipeline for one pair
# ---------------------------------------------------------------------------
def process_pair(
    raw_dir: str,
    out_dir: str,
    pair_name: str,
    file_a: str,
    file_b: str,
    exchange: str,
    extra_freqs: list[str] | None = None,
) -> dict:
    """Full preprocessing pipeline for one pair."""
    name_a = file_a.split("_")[0]  # e.g. "ZS"
    name_b = file_b.split("_")[0]  # e.g. "ZL"
    print(f"\n{'='*60}")
    print(f"Processing pair: {pair_name} ({name_a}/{name_b}, {exchange})")
    print(f"{'='*60}")

    pair_dir = os.path.join(out_dir, pair_name)
    os.makedirs(pair_dir, exist_ok=True)

    pair_report: dict = {
        "pair_name": pair_name,
        "exchange": exchange,
        "leg_a": name_a,
        "leg_b": name_b,
    }

    # --- Load ---
    print(f"\nLoading {name_a}...")
    df_a = load_databento_1min(os.path.join(raw_dir, file_a))
    print(f"  {len(df_a):,} rows")

    print(f"Loading {name_b}...")
    df_b = load_databento_1min(os.path.join(raw_dir, file_b))
    print(f"  {len(df_b):,} rows")

    # --- Validate ---
    print(f"\nValidating {name_a}...")
    df_a, val_a = validate_raw(df_a, name_a)
    print(f"  dupes={val_a['duplicate_timestamps']}, "
          f"ohlc_bad={val_a['ohlc_violations']}, "
          f"extreme={val_a['extreme_1min_returns']}")

    print(f"Validating {name_b}...")
    df_b, val_b = validate_raw(df_b, name_b)
    print(f"  dupes={val_b['duplicate_timestamps']}, "
          f"ohlc_bad={val_b['ohlc_violations']}, "
          f"extreme={val_b['extreme_1min_returns']}")

    pair_report["validation"] = {name_a: val_a, name_b: val_b}

    # --- Roll detection ---
    print(f"\nDetecting rolls...")
    df_a = detect_rolls(df_a)
    df_b = detect_rolls(df_b)

    # --- Timezone + trading date ---
    print(f"Converting to CT and assigning trading dates...")
    df_a = add_ct_and_trading_date(df_a, exchange)
    df_b = add_ct_and_trading_date(df_b, exchange)

    # --- 5-min returns (gap-aware) ---
    print(f"\nComputing gap-aware 5-min returns for {name_a}...")
    ret5_a = compute_5min_returns(df_a, exchange)
    n_valid_a = ret5_a["log_return"].notna().sum()
    n_gap_a = ret5_a["gap_flag"].sum()
    n_roll_a = ret5_a["has_roll"].sum()
    print(f"  Total 5-min bars: {len(ret5_a):,}, "
          f"valid returns: {n_valid_a:,}, "
          f"gap-spanning: {n_gap_a:,}, "
          f"roll-spanning: {n_roll_a:,}")

    print(f"Computing gap-aware 5-min returns for {name_b}...")
    ret5_b = compute_5min_returns(df_b, exchange)
    n_valid_b = ret5_b["log_return"].notna().sum()
    n_gap_b = ret5_b["gap_flag"].sum()
    n_roll_b = ret5_b["has_roll"].sum()
    print(f"  Total 5-min bars: {len(ret5_b):,}, "
          f"valid returns: {n_valid_b:,}, "
          f"gap-spanning: {n_gap_b:,}, "
          f"roll-spanning: {n_roll_b:,}")

    pair_report["returns_5m"] = {
        name_a: {"total": len(ret5_a), "valid": int(n_valid_a),
                 "gaps": int(n_gap_a), "rolls": int(n_roll_a)},
        name_b: {"total": len(ret5_b), "valid": int(n_valid_b),
                 "gaps": int(n_gap_b), "rolls": int(n_roll_b)},
    }

    # Save 5-min returns (both legs — needed for daily RV per leg)
    ret5_a_path = os.path.join(pair_dir, f"returns_5m_{name_a}.csv")
    ret5_b_path = os.path.join(pair_dir, f"returns_5m_{name_b}.csv")
    ret5_a.to_csv(ret5_a_path, index=False)
    ret5_b.to_csv(ret5_b_path, index=False)
    print(f"  Saved {ret5_a_path}")
    print(f"  Saved {ret5_b_path}")

    # --- Daily RV ---
    print(f"\nComputing daily realized variance...")
    rv_a = compute_daily_rv(ret5_a)
    rv_b = compute_daily_rv(ret5_b)
    n_rv_valid_a = rv_a["rv"].notna().sum()
    n_rv_valid_b = rv_b["rv"].notna().sum()
    print(f"  {name_a}: {len(rv_a)} trading days, {n_rv_valid_a} with valid RV")
    print(f"  {name_b}: {len(rv_b)} trading days, {n_rv_valid_b} with valid RV")

    # Merge RV for both legs (inner join on trading date)
    rv_merged = rv_a.merge(
        rv_b, on="trading_date", suffixes=(f"_{name_a}", f"_{name_b}")
    )
    rv_path = os.path.join(pair_dir, "daily_rv.csv")
    rv_merged.to_csv(rv_path, index=False)
    print(f"  Saved {rv_path} ({len(rv_merged)} aligned trading days)")

    pair_report["daily_rv"] = {
        name_a: {"days": len(rv_a), "valid": int(n_rv_valid_a),
                 "mean_rv": float(rv_a["rv"].mean()) if n_rv_valid_a > 0 else None},
        name_b: {"days": len(rv_b), "valid": int(n_rv_valid_b),
                 "mean_rv": float(rv_b["rv"].mean()) if n_rv_valid_b > 0 else None},
        "aligned_days": len(rv_merged),
    }

    # --- Hourly aggregation ---
    print(f"\nAggregating to hourly OHLCV...")
    hourly_a = aggregate_to_hourly(df_a, exchange)
    hourly_b = aggregate_to_hourly(df_b, exchange)
    n_partial_a = hourly_a["is_partial"].sum()
    n_partial_b = hourly_b["is_partial"].sum()
    n_day_a = hourly_a["is_day_session"].sum()
    n_day_b = hourly_b["is_day_session"].sum()
    print(f"  {name_a}: {len(hourly_a):,} hourly bars "
          f"({n_partial_a:,} partial, {n_day_a:,} day-session)")
    print(f"  {name_b}: {len(hourly_b):,} hourly bars "
          f"({n_partial_b:,} partial, {n_day_b:,} day-session)")

    # --- Pair alignment ---
    print(f"\nAligning {name_a}/{name_b}...")
    aligned, align_report = align_pair(hourly_a, hourly_b, name_a, name_b)
    pair_report["hourly_alignment"] = align_report

    # Save aligned hourly (both legs side-by-side)
    hourly_path = os.path.join(pair_dir, "hourly.csv")
    aligned.to_csv(hourly_path, index=False)
    print(f"  Saved {hourly_path} ({len(aligned):,} rows)")

    # --- Summary stats ---
    n_trading_days = aligned["hour_bin"].dt.date.nunique()
    bars_per_day = len(aligned) / max(n_trading_days, 1)
    pair_report["summary"] = {
        "aligned_hourly_bars": len(aligned),
        "trading_days": n_trading_days,
        "bars_per_day": round(bars_per_day, 1),
        "date_range_start": str(aligned["hour_bin"].min()),
        "date_range_end": str(aligned["hour_bin"].max()),
        "partial_bars_a": int(n_partial_a),
        "partial_bars_b": int(n_partial_b),
        "day_session_bars_a": int(n_day_a),
        "day_session_bars_b": int(n_day_b),
    }

    # Quick sanity: print day-session bar distribution for CBOT
    if exchange == "CBOT":
        hour_ct = aligned["hour_bin"].dt.tz_convert(CT).dt.hour
        day_mask = hour_ct.isin(CBOT_DAY_HOURS)
        n_day_aligned = day_mask.sum()
        print(f"  Day-session aligned bars: {n_day_aligned:,} "
              f"(for Whittle/ESTAR estimation)")

    # --- Extra frequency aggregation (e.g. 15min, 30min) ---
    if extra_freqs:
        for freq in extra_freqs:
            print(f"\nAggregating to {freq} OHLCV...")
            freq_a = aggregate_to_bars(df_a, exchange, freq=freq)
            freq_b = aggregate_to_bars(df_b, exchange, freq=freq)
            print(f"  {name_a}: {len(freq_a):,} {freq} bars")
            print(f"  {name_b}: {len(freq_b):,} {freq} bars")

            freq_aligned, freq_align_report = align_pair(freq_a, freq_b, name_a, name_b)
            freq_path = os.path.join(pair_dir, f"{freq}.csv")
            freq_aligned.to_csv(freq_path, index=False)
            print(f"  Saved {freq_path} ({len(freq_aligned):,} rows)")

            pair_report[f"{freq}_alignment"] = freq_align_report

    return pair_report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Databento 1-min CSVs for historical study"
    )
    parser.add_argument(
        "--raw-dir",
        default="data/historical/raw",
        help="Directory containing raw *_1m.csv files",
    )
    parser.add_argument(
        "--out-dir",
        default="data/historical",
        help="Output directory (pair subdirs created automatically)",
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Which pairs to process (e.g. soybean_crush petroleum). "
             "Default: all pairs.",
    )
    parser.add_argument(
        "--extra-freqs",
        nargs="*",
        default=None,
        help="Additional bar frequencies to produce (e.g. 15min 30min). "
             "Hourly is always produced. Each produces a separate CSV.",
    )
    args = parser.parse_args()

    raw_dir = args.raw_dir
    out_dir = args.out_dir

    # Check raw files exist (only for requested pairs)
    pairs_to_process = [p for p in PAIRS if not args.pairs or p[0] in args.pairs]
    for _, file_a, file_b, _ in pairs_to_process:
        for f in (file_a, file_b):
            path = os.path.join(raw_dir, f)
            if not os.path.exists(path):
                print(f"ERROR: Raw file not found: {path}", file=sys.stderr)
                sys.exit(1)

    # Process each pair
    all_reports = {}
    for pair_name, file_a, file_b, exchange in PAIRS:
        if args.pairs and pair_name not in args.pairs:
            continue
        report = process_pair(raw_dir, out_dir, pair_name, file_a, file_b, exchange,
                              extra_freqs=args.extra_freqs)
        all_reports[pair_name] = report

    # Save combined validation report
    report_path = os.path.join(out_dir, "preprocessing_report.json")
    with open(report_path, "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
    print(f"\n{'='*60}")
    print(f"Preprocessing complete. Report saved to {report_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
