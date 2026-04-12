#!/usr/bin/env python3
"""Recompute daily realized variance of the SPREAD process and add it as a
new column `rv_spread` to existing daily_rv.csv files.

Background
==========
The CIR process in our SDE drives the variance of the spread

    Z_t = log(p_a_t) - alpha_t - beta_t * log(p_b_t)
    dZ_t = dlog(p_a_t) - beta_t * dlog(p_b_t)        (alpha drops out)

The previous calibration code fed SINGLE-LEG realized variance
(rv_HO for petroleum, rv_a for equities) to the CIR MLE. This is a model
mismatch: single-leg variance includes the common-factor component that
the hedge cancels. The hedge removes the slow-moving common factor,
leaving a residual that has different (and typically faster + lower-
magnitude) dynamics than either leg.

Empirical consequence diagnosed in `notes/tsrv_failure_analysis.md`:

  theta_cir was being fit to ~0.10-0.13 (the annualized variance of
  HO daily returns) instead of the spread variance of ~0.005-0.02
  (literature for HO/RB). The MLE absorbed the resulting noise as a
  high alpha (~200), giving a half-life < 1 trading day that is
  physically implausible. The right input is spread RV.

This is the FUNDAMENTAL fix for the alpha_cir = 200 issue, separate
from (and superseding) the TSRV detour. TSRV was trying to denoise
the wrong RV. Spread RV is the right RV.

What this script does
=====================
For each asset class (petroleum + equities V_MA):

  1. Read existing 5-min returns:
       - Petroleum: data/historical/petroleum/returns_5m_HO.csv  +  returns_5m_RB.csv
       - Equities:  re-derive from data/equities/databento_1m/V.csv  +  MA.csv
                    via convert_to_et_and_filter_rth + aggregate_to_frequency
                    (the same helpers used by equities_prepare_data.py)
  2. Synchronize the two legs by timestamp.
  3. Read the existing calibrations.json (already on HPC, has rolling
     Kalman beta_t per day from the previous calibration run).
  4. Compute spread RV per day via compute_daily_spread_rv:
         dZ_bar = log_return_a - beta_day * log_return_b
         rv_spread_day = sum_{bars in day} dZ_bar^2
  5. Add the rv_spread column to daily_rv.csv (additive — single-leg
     RV columns rv_HO/rv_RB or rv_a/rv_b are kept as diagnostics).

Existing daily_rv.csv files are backed up to .bak_<timestamp> first.

Usage
=====
    # Both asset classes (default)
    python scripts/recompute_daily_rv_spread.py

    # Just petroleum
    python scripts/recompute_daily_rv_spread.py --asset petroleum

    # Just equities V_MA
    python scripts/recompute_daily_rv_spread.py --asset equities --pair V_MA

    # Diagnostic mode: print stats but don't write
    python scripts/recompute_daily_rv_spread.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Allow importing helpers from the same scripts/ dir
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from historical_data import compute_daily_spread_rv, compute_block_spread_rv


# ===========================================================================
# Petroleum: read existing returns_5m_*.csv files and merge by ts_ct
# ===========================================================================

def recompute_petroleum_spread_rv(
    data_dir: str = "data/historical/petroleum",
    cal_path: str = "results/historical/petroleum/calibrations.json",
    dry_run: bool = False,
) -> dict:
    """Add rv_spread column to data/historical/petroleum/daily_rv.csv.

    The petroleum 5-min returns files (returns_5m_HO.csv and
    returns_5m_RB.csv) are produced by prepare_historical_data.py and
    have columns:

        ts_ct, close, log_return, dt_minutes, gap_flag, has_roll, trading_date

    We merge them on ts_ct + trading_date to get synchronized HO+RB
    log returns at each 5-min bar, then call compute_daily_spread_rv.

    The hedge ratio beta_t is read from the existing calibrations.json
    (one beta per calibration date). For 5-min bars on a given trading
    date, we use the calibration's beta for that date (constant within
    the day). Bars on dates that predate the first calibration are
    dropped (no beta available).
    """
    print()
    print("=" * 70)
    print(" PETROLEUM spread-RV recompute")
    print("=" * 70)

    ho_path = os.path.join(data_dir, "returns_5m_HO.csv")
    rb_path = os.path.join(data_dir, "returns_5m_RB.csv")
    out_path = os.path.join(data_dir, "daily_rv.csv")

    if not os.path.exists(ho_path):
        raise FileNotFoundError(f"missing {ho_path}")
    if not os.path.exists(rb_path):
        raise FileNotFoundError(f"missing {rb_path}")
    if not os.path.exists(cal_path):
        raise FileNotFoundError(
            f"missing {cal_path} — run historical_calibrate.sbatch first to "
            "produce a calibrations.json with rolling Kalman beta"
        )

    print(f"  reading {ho_path}")
    df_ho = pd.read_csv(ho_path, parse_dates=["ts_ct"])
    print(f"  reading {rb_path}")
    df_rb = pd.read_csv(rb_path, parse_dates=["ts_ct"])
    print(f"    HO 5-min rows: {len(df_ho):,}")
    print(f"    RB 5-min rows: {len(df_rb):,}")

    # Merge by ts_ct (inner join on synchronized 5-min bars)
    merged = pd.merge(
        df_ho[["ts_ct", "log_return", "trading_date"]],
        df_rb[["ts_ct", "log_return"]],
        on="ts_ct",
        suffixes=("_HO", "_RB"),
        how="inner",
    )
    print(f"  synchronized HO+RB bars: {len(merged):,}")

    # Drop rows with NaN log returns in either leg (gap days, first bars, etc.)
    n_pre = len(merged)
    merged = merged.dropna(subset=["log_return_HO", "log_return_RB"])
    print(f"  after dropping NaN returns: {len(merged):,} ({n_pre - len(merged)} dropped)")

    # Read calibrations.json for the per-day Kalman beta
    print(f"  reading {cal_path}")
    with open(cal_path) as f:
        cal_data = json.load(f)
    cs = cal_data["calibrations"]
    beta_by_date = {c["date"]: float(c["hedge_ratio"]) for c in cs
                    if c.get("hedge_ratio") is not None}
    print(f"  beta_by_date entries: {len(beta_by_date)}  "
          f"(range: {min(beta_by_date):s} to {max(beta_by_date):s})")
    beta_vals = np.array(list(beta_by_date.values()))
    print(f"  beta range:  [{beta_vals.min():.4f}, {beta_vals.max():.4f}]  "
          f"median {np.median(beta_vals):.4f}")

    # Coerce trading_date to string for the dict lookup
    merged["trading_date"] = merged["trading_date"].astype(str).str[:10]

    # Compute spread RV per day
    rv_spread_df = compute_daily_spread_rv(
        log_returns_a=merged["log_return_HO"].values,
        log_returns_b=merged["log_return_RB"].values,
        trading_dates=merged["trading_date"].values,
        beta_by_date=beta_by_date,
        min_returns_per_day=30,
    )

    # Read existing daily_rv.csv and merge in the new rv_spread column
    print()
    print(f"  reading existing {out_path}")
    daily_rv = pd.read_csv(out_path)
    daily_rv["trading_date"] = daily_rv["trading_date"].astype(str).str[:10]
    n_existing = len(daily_rv)
    print(f"    existing rows: {n_existing}")

    # Merge — left join on existing daily_rv (preserve its row order/dates)
    merged_rv = daily_rv.merge(rv_spread_df, on="trading_date", how="left",
                                suffixes=("", "_new"))
    if "rv_spread_new" in merged_rv.columns:
        # Existing rv_spread column was already there — overwrite it
        merged_rv["rv_spread"] = merged_rv["rv_spread_new"]
        merged_rv = merged_rv.drop(columns=["rv_spread_new"])
    if "n_returns_spread_new" in merged_rv.columns:
        merged_rv["n_returns_spread"] = merged_rv["n_returns_spread_new"]
        merged_rv = merged_rv.drop(columns=["n_returns_spread_new"])

    n_with_spread = int(merged_rv["rv_spread"].notna().sum())
    print(f"    daily_rv rows with new rv_spread: {n_with_spread} / {n_existing}")

    # Stats
    rv_spread_vals = merged_rv["rv_spread"].dropna().values
    print()
    print("  Comparison: legacy single-leg rv_HO vs new rv_spread")
    if "rv_HO" in merged_rv.columns:
        rv_HO = merged_rv["rv_HO"].dropna().values
        print(f"    rv_HO     mean = {rv_HO.mean():.6f}  std = {rv_HO.std():.6f}")
    print(f"    rv_spread mean = {rv_spread_vals.mean():.6f}  std = {rv_spread_vals.std():.6f}")
    if "rv_HO" in merged_rv.columns:
        ratio = rv_spread_vals.mean() / max(rv_HO.mean(), 1e-30)
        print(f"    ratio (spread / HO) = {ratio:.4f}  "
              f"(literature: spread RV ~ 0.05-0.20 of single-leg RV)")
    print()

    rho1 = _ar1(rv_spread_vals)
    print(f"  Lag-1 autocorrelation of new daily rv_spread: rho_1 = {rho1:.4f}")
    print(f"    (literature commodity spread vol: rho_1 ~ 0.85-0.95, alpha ~ 5-15)")
    print(f"    (legacy single-leg rv_HO had rho_1 ~ 0.45, fitted alpha ~ 200)")
    if rho1 > 0.85:
        print(f"    ✓  alpha should drop to literature range (5-15)")
    elif rho1 > 0.65:
        print(f"    ?  partial improvement — 5-day block aggregation should fix")
    elif rho1 > 0.45:
        print(f"    ?  marginal improvement — relying on 5-day block aggregation")
    else:
        print(f"    ✗  spread RV still highly noisy — relying on 5-day blocks")

    # ----- 5-day non-overlapping block aggregation -----
    # Aggregates daily rv_spread into rv_spread_5d. Sparse — only the
    # last day of each block has a value. The calibration script
    # auto-detects rv_spread_5d and switches dt = 5/252.
    print()
    print("  computing rv_spread_5d (non-overlapping 5-day blocks)...")
    # Drop stale block columns from a previous run so the merge doesn't
    # create suffixed duplicates (rv_spread_5d_x / _y).
    for _stale in ("rv_spread_5d", "n_days_5d"):
        if _stale in merged_rv.columns:
            merged_rv = merged_rv.drop(columns=[_stale])
    block_df = compute_block_spread_rv(
        merged_rv, rv_col="rv_spread", date_col="trading_date",
        block_size=5, min_days_per_block=4,
    )
    merged_rv = merged_rv.merge(block_df, on="trading_date", how="left")

    rv_5d_vals = merged_rv["rv_spread_5d"].dropna().values
    if len(rv_5d_vals) >= 10:
        rho1_5d = _ar1(rv_5d_vals)
        print(f"  rv_spread_5d: n_blocks={len(rv_5d_vals)}  "
              f"mean={rv_5d_vals.mean():.6f}  std={rv_5d_vals.std():.6f}  "
              f"rho_1={rho1_5d:.4f}")
        print(f"    (with dt=5/252, rho_1=exp(-alpha*5/252) so:")
        print(f"     rho_1=0.90 => alpha~5,  rho_1=0.80 => alpha~11,  rho_1=0.70 => alpha~18)")
    else:
        rho1_5d = float("nan")
        print(f"  rv_spread_5d: only {len(rv_5d_vals)} blocks — too few to estimate rho_1")

    if dry_run:
        print()
        print("  DRY RUN: not writing daily_rv.csv")
        return {"rho1_spread": float(rho1),
                "rho1_spread_5d": float(rho1_5d),
                "spread_mean": float(rv_spread_vals.mean()),
                "spread_std": float(rv_spread_vals.std())}

    # Backup the existing file
    if os.path.exists(out_path):
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = f"{out_path}.bak_{ts}"
        shutil.copy2(out_path, backup_path)
        print()
        print(f"  backed up: {backup_path}")

    merged_rv.to_csv(out_path, index=False)
    print(f"  wrote: {out_path}")
    print(f"  columns: {list(merged_rv.columns)}")

    return {"rho1_spread": float(rho1),
            "rho1_spread_5d": float(rho1_5d),
            "spread_mean": float(rv_spread_vals.mean()),
            "spread_std": float(rv_spread_vals.std())}


# ===========================================================================
# Equities: re-derive 5-min returns from raw 1-min Databento data
# ===========================================================================

def recompute_equities_spread_rv(
    pair: str = "V_MA",
    raw_dir: str = "data/equities/databento_1m",
    out_dir: str = "data/equities/processed",
    cal_path: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Add rv_spread column to data/equities/processed/{pair}/daily_rv.csv.

    Uses convert_to_et_and_filter_rth + aggregate_to_frequency from
    equities_prepare_data.py to re-derive 5-min RTH bars from the raw
    1-min Databento files. Computes spread RV using the per-day Kalman
    beta from the existing equities calibrations.json.
    """
    print()
    print("=" * 70)
    print(f" EQUITIES spread-RV recompute (pair={pair})")
    print("=" * 70)

    if "_" not in pair:
        raise ValueError(f"--pair must be ticker_ticker form (got {pair!r})")
    ticker_a, ticker_b = pair.split("_", 1)

    # The equities calibrations.json actually lives at
    # results/equities/{pair}/15min/calibrations.json (NOT under data/...).
    # Older paths under {out_dir}/{pair}/15min are kept as fallback.
    if cal_path is None:
        primary = os.path.join("results", "equities", pair, "15min", "calibrations.json")
        legacy  = os.path.join(out_dir, pair, "15min", "calibrations.json")
        if os.path.exists(primary):
            cal_path = primary
        elif os.path.exists(legacy):
            cal_path = legacy
        else:
            cal_path = primary  # use primary in the FileNotFoundError below

    raw_a = os.path.join(raw_dir, f"{ticker_a}.csv")
    raw_b = os.path.join(raw_dir, f"{ticker_b}.csv")
    out_path = os.path.join(out_dir, pair, "daily_rv.csv")

    if not os.path.exists(raw_a):
        raise FileNotFoundError(f"missing {raw_a}")
    if not os.path.exists(raw_b):
        raise FileNotFoundError(f"missing {raw_b}")
    if not os.path.exists(cal_path):
        raise FileNotFoundError(
            f"missing {cal_path} — run equities_calibrate.sbatch first to "
            "produce a calibrations.json with rolling Kalman beta"
        )

    # Lazy import — equities_prepare_data has its own dependencies
    from equities_prepare_data import (
        convert_to_et_and_filter_rth,
        aggregate_to_frequency,
    )

    print(f"  reading raw 1-min: {raw_a}")
    df_a_raw = pd.read_csv(raw_a, parse_dates=["timestamp"])
    print(f"  reading raw 1-min: {raw_b}")
    df_b_raw = pd.read_csv(raw_b, parse_dates=["timestamp"])
    print(f"    {ticker_a} 1-min raw rows: {len(df_a_raw):,}")
    print(f"    {ticker_b} 1-min raw rows: {len(df_b_raw):,}")

    # Pre-clean: convert UTC -> ET, filter to RTH (9:30-16:00)
    print(f"  converting to ET and filtering to RTH...")
    df_a_clean = convert_to_et_and_filter_rth(df_a_raw)
    df_b_clean = convert_to_et_and_filter_rth(df_b_raw)
    print(f"    {ticker_a} RTH rows: {len(df_a_clean):,}")
    print(f"    {ticker_b} RTH rows: {len(df_b_clean):,}")

    # Aggregate to 15-min bars (matching the calibration frequency that
    # produced the per-day Kalman beta). Using 5-min bars with a 15-min
    # beta injects a frequency-dependent hedge error on every bar that
    # destroys the autocorrelation of rv_spread (observed rho_1 = 0.045
    # at 5-min vs rv_a rho_1 = 0.65).
    print(f"  aggregating to 15-min bars (matching calibration frequency)...")
    bars_a = aggregate_to_frequency(df_a_clean, "15min")
    bars_b = aggregate_to_frequency(df_b_clean, "15min")
    print(f"    {ticker_a} 15-min bars: {len(bars_a):,}")
    print(f"    {ticker_b} 15-min bars: {len(bars_b):,}")

    # Compute log returns from close prices
    bars_a["log_return"] = np.log(bars_a["close"]).diff()
    bars_b["log_return"] = np.log(bars_b["close"]).diff()
    bars_a["trading_date"] = bars_a["timestamp"].dt.date.astype(str)
    bars_b["trading_date"] = bars_b["timestamp"].dt.date.astype(str)

    # NaN out the first bar of each day (no preceding return)
    bars_a.loc[bars_a.groupby("trading_date").head(1).index, "log_return"] = np.nan
    bars_b.loc[bars_b.groupby("trading_date").head(1).index, "log_return"] = np.nan

    # Synchronize by timestamp (inner join)
    merged = pd.merge(
        bars_a[["timestamp", "log_return", "trading_date"]],
        bars_b[["timestamp", "log_return"]],
        on="timestamp",
        suffixes=("_a", "_b"),
        how="inner",
    )
    print(f"  synchronized {ticker_a}+{ticker_b} bars: {len(merged):,}")

    n_pre = len(merged)
    merged = merged.dropna(subset=["log_return_a", "log_return_b"])
    print(f"  after dropping NaN: {len(merged):,} ({n_pre - len(merged)} dropped)")

    # Read calibrations.json for the per-day Kalman beta
    print(f"  reading {cal_path}")
    with open(cal_path) as f:
        cal_data = json.load(f)
    cs = cal_data["calibrations"]
    beta_by_date = {c["date"]: float(c["hedge_ratio"]) for c in cs
                    if c.get("hedge_ratio") is not None}
    print(f"  beta_by_date entries: {len(beta_by_date)}")
    beta_vals = np.array(list(beta_by_date.values()))
    print(f"  beta range:  [{beta_vals.min():.4f}, {beta_vals.max():.4f}]  "
          f"median {np.median(beta_vals):.4f}")

    # Compute spread RV (15-min bars give ~26 bars/day; threshold of 15
    # allows partial days through while rejecting severely truncated ones)
    rv_spread_df = compute_daily_spread_rv(
        log_returns_a=merged["log_return_a"].values,
        log_returns_b=merged["log_return_b"].values,
        trading_dates=merged["trading_date"].values,
        beta_by_date=beta_by_date,
        min_returns_per_day=15,
    )

    # Merge into existing daily_rv.csv
    print()
    print(f"  reading existing {out_path}")
    daily_rv = pd.read_csv(out_path)
    # Equities uses "date" column, not "trading_date"
    daily_rv["date"] = daily_rv["date"].astype(str).str[:10]
    rv_spread_df = rv_spread_df.rename(columns={"trading_date": "date"})
    n_existing = len(daily_rv)
    print(f"    existing rows: {n_existing}")

    merged_rv = daily_rv.merge(rv_spread_df, on="date", how="left",
                                suffixes=("", "_new"))
    if "rv_spread_new" in merged_rv.columns:
        merged_rv["rv_spread"] = merged_rv["rv_spread_new"]
        merged_rv = merged_rv.drop(columns=["rv_spread_new"])
    if "n_returns_spread_new" in merged_rv.columns:
        merged_rv["n_returns_spread"] = merged_rv["n_returns_spread_new"]
        merged_rv = merged_rv.drop(columns=["n_returns_spread_new"])

    n_with_spread = int(merged_rv["rv_spread"].notna().sum())
    print(f"    daily_rv rows with new rv_spread: {n_with_spread} / {n_existing}")

    rv_spread_vals = merged_rv["rv_spread"].dropna().values
    print()
    print("  Comparison: legacy single-leg rv_a vs new rv_spread")
    if "rv_a" in merged_rv.columns:
        rv_a = merged_rv["rv_a"].dropna().values
        print(f"    rv_a      mean = {rv_a.mean():.6f}  std = {rv_a.std():.6f}")
    print(f"    rv_spread mean = {rv_spread_vals.mean():.6f}  std = {rv_spread_vals.std():.6f}")
    if "rv_a" in merged_rv.columns:
        ratio = rv_spread_vals.mean() / max(rv_a.mean(), 1e-30)
        print(f"    ratio (spread / a) = {ratio:.4f}")
    print()

    rho1 = _ar1(rv_spread_vals)
    print(f"  Lag-1 autocorrelation of new daily rv_spread: rho_1 = {rho1:.4f}")
    if rho1 > 0.85:
        print(f"    ✓  alpha should drop to literature range")
    elif rho1 > 0.65:
        print(f"    ?  partial improvement — 5-day block aggregation should fix")
    else:
        print(f"    ✗  spread RV still highly noisy — relying on 5-day blocks")

    # ----- 5-day non-overlapping block aggregation -----
    # Equities branch uses "date" as the trading-date column (not
    # "trading_date" like petroleum).
    print()
    print("  computing rv_spread_5d (non-overlapping 5-day blocks)...")
    # Drop stale block columns from a previous run so the merge doesn't
    # create suffixed duplicates (rv_spread_5d_x / _y).
    for _stale in ("rv_spread_5d", "n_days_5d"):
        if _stale in merged_rv.columns:
            merged_rv = merged_rv.drop(columns=[_stale])
    block_df = compute_block_spread_rv(
        merged_rv, rv_col="rv_spread", date_col="date",
        block_size=5, min_days_per_block=4,
    )
    merged_rv = merged_rv.merge(block_df, on="date", how="left")

    rv_5d_vals = merged_rv["rv_spread_5d"].dropna().values
    if len(rv_5d_vals) >= 10:
        rho1_5d = _ar1(rv_5d_vals)
        print(f"  rv_spread_5d: n_blocks={len(rv_5d_vals)}  "
              f"mean={rv_5d_vals.mean():.6f}  std={rv_5d_vals.std():.6f}  "
              f"rho_1={rho1_5d:.4f}")
        print(f"    (with dt=5/252, rho_1=exp(-alpha*5/252) so:")
        print(f"     rho_1=0.90 => alpha~5,  rho_1=0.80 => alpha~11,  rho_1=0.70 => alpha~18)")
    else:
        rho1_5d = float("nan")
        print(f"  rv_spread_5d: only {len(rv_5d_vals)} blocks — too few to estimate rho_1")

    if dry_run:
        print()
        print("  DRY RUN: not writing daily_rv.csv")
        return {"rho1_spread": float(rho1),
                "rho1_spread_5d": float(rho1_5d),
                "spread_mean": float(rv_spread_vals.mean()),
                "spread_std": float(rv_spread_vals.std())}

    if os.path.exists(out_path):
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = f"{out_path}.bak_{ts}"
        shutil.copy2(out_path, backup_path)
        print()
        print(f"  backed up: {backup_path}")

    merged_rv.to_csv(out_path, index=False)
    print(f"  wrote: {out_path}")
    print(f"  columns: {list(merged_rv.columns)}")

    return {"rho1_spread": float(rho1),
            "rho1_spread_5d": float(rho1_5d),
            "spread_mean": float(rv_spread_vals.mean()),
            "spread_std": float(rv_spread_vals.std())}


# ===========================================================================
# Helpers
# ===========================================================================

def _ar1(x: np.ndarray) -> float:
    """Empirical lag-1 autocorrelation, ignoring NaN."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan")
    x = x - x.mean()
    num = float(np.sum(x[:-1] * x[1:]))
    den = float(np.sum(x * x))
    return num / max(den, 1e-30)


# ===========================================================================
# CLI
# ===========================================================================

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", choices=["petroleum", "equities", "both"],
                   default="both")
    p.add_argument("--pair", default="V_MA")
    p.add_argument("--petroleum-data-dir", default="data/historical/petroleum")
    p.add_argument("--petroleum-cal-path",
                   default="results/historical/petroleum/calibrations.json")
    p.add_argument("--equities-raw-dir", default="data/equities/databento_1m")
    p.add_argument("--equities-out-dir", default="data/equities/processed")
    p.add_argument("--equities-cal-path", default=None,
                   help="defaults to results/equities/{pair}/15min/calibrations.json "
                        "(falls back to {out_dir}/{pair}/15min/calibrations.json)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print stats but don't write")
    args = p.parse_args()

    summary: dict = {}

    if args.asset in ("petroleum", "both"):
        try:
            summary["petroleum"] = recompute_petroleum_spread_rv(
                data_dir=args.petroleum_data_dir,
                cal_path=args.petroleum_cal_path,
                dry_run=args.dry_run,
            )
        except FileNotFoundError as e:
            print(f"\nERROR (petroleum): {e}", file=sys.stderr)
            if args.asset == "petroleum":
                return 2
            print("  continuing with equities...", file=sys.stderr)

    if args.asset in ("equities", "both"):
        try:
            summary["equities"] = recompute_equities_spread_rv(
                pair=args.pair,
                raw_dir=args.equities_raw_dir,
                out_dir=args.equities_out_dir,
                cal_path=args.equities_cal_path,
                dry_run=args.dry_run,
            )
        except FileNotFoundError as e:
            print(f"\nERROR (equities): {e}", file=sys.stderr)
            if args.asset == "equities":
                return 2
            print("  petroleum result preserved", file=sys.stderr)
        except ImportError as e:
            print(f"\nERROR (equities): {e}", file=sys.stderr)
            if args.asset == "equities":
                return 3

    print()
    print("=" * 70)
    print(" SUMMARY")
    print("=" * 70)
    for asset, stats in summary.items():
        print(f"  {asset}:")
        print(f"    rv_spread mean = {stats.get('spread_mean', float('nan')):.6f}")
        print(f"    rv_spread std  = {stats.get('spread_std', float('nan')):.6f}")
        print(f"    rho_1          = {stats.get('rho1_spread', float('nan')):.4f}")
    print()
    print("Next steps (run via the master sbatch):")
    print("  sbatch scripts/slurm/full_recalibrate_pipeline.sbatch")
    print("OR step-by-step:")
    print("  sbatch scripts/slurm/historical_calibrate.sbatch")
    print("  sbatch scripts/slurm/equities_calibrate.sbatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
