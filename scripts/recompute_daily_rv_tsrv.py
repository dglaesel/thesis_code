#!/usr/bin/env python3
"""Recompute daily realized variance using Two-Scale Realized Variance.

The default `compute_daily_rv` in both `prepare_historical_data.py` and
`equities_prepare_data.py` computes daily RV as the simple sum of squared
5-min log returns:

    RV_day = sum_i r_i^2

This noisy estimator inflates the CIR exact-MLE alpha by a factor of ~10
(median alpha ~ 200 vs literature ~13) because the maximum-likelihood
optimizer attributes the microstructure-noise contribution of squared
returns to fast variance mean reversion. See `notes/alpha_cir_200_recommendations.md`
for the full diagnosis.

The fix is the Two-Scale Realized Variance (TSRV) estimator from
Zhang, Mykland & Aït-Sahalia (JASA 2005), which combines fast-scale RV
with subsample-averaged slow-scale RV minus a noise bias correction:

    TSRV = (1/K) sum_k RV_slow^(k) - (n_bar / n) * RV_fast

The implementation lives in `scripts/historical_data.compute_daily_tsrv`
and is K-parametrized (default K=5, suitable for ~80 returns/day).

This script is a one-shot rebuilder for `daily_rv.csv` files. It
processes both petroleum (NYMEX HO/RB) and equities (V/MA, etc.)
asset classes via subcommands. Existing `daily_rv.csv` files are
backed up first to `daily_rv.csv.bak_<timestamp>` so the legacy version
is recoverable. Other prepared-data outputs (hourly bars, aligned
files, daily.csv) are left untouched.

Usage
-----
    # All defaults: petroleum + equities V_MA, K=5
    python scripts/recompute_daily_rv_tsrv.py

    # Just petroleum, K=3
    python scripts/recompute_daily_rv_tsrv.py --asset petroleum --K 3

    # Just equities V_MA, custom K
    python scripts/recompute_daily_rv_tsrv.py --asset equities --pair V_MA --K 5

    # Diagnostic mode: print before/after stats without overwriting anything
    python scripts/recompute_daily_rv_tsrv.py --dry-run

This script is read-only with respect to the source 5-min / 1-min data
files. It only writes to `daily_rv.csv` (after backing up the prior
version). Output goes to stdout — no logs, no other side effects.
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

# Allow importing the calibration helpers from the same scripts/ dir.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from historical_data import compute_daily_tsrv  # the new TSRV utility


# ===========================================================================
# Petroleum: read existing returns_5m_*.csv files (already on disk)
# ===========================================================================

def recompute_petroleum_rv(
    data_dir: str = "data/historical/petroleum",
    K: int = 5,
    dry_run: bool = False,
) -> dict:
    """Rebuild data/historical/petroleum/daily_rv.csv using TSRV.

    Reads:
        {data_dir}/returns_5m_HO.csv  (columns: ts_ct, close, log_return,
                                                 trading_date, ...)
        {data_dir}/returns_5m_RB.csv

    Writes:
        {data_dir}/daily_rv.csv  (columns: trading_date, rv_HO, n_returns_HO,
                                            rv_RB, n_returns_RB)

    Backs up the existing daily_rv.csv to
        {data_dir}/daily_rv.csv.bak_<timestamp>

    Returns a dict with before/after RV stats for diagnostic logging.
    """
    print()
    print("=" * 70)
    print(f" PETROLEUM TSRV recompute (K={K})")
    print("=" * 70)

    ho_path = os.path.join(data_dir, "returns_5m_HO.csv")
    rb_path = os.path.join(data_dir, "returns_5m_RB.csv")
    out_path = os.path.join(data_dir, "daily_rv.csv")

    if not os.path.exists(ho_path):
        raise FileNotFoundError(f"missing {ho_path}")
    if not os.path.exists(rb_path):
        raise FileNotFoundError(f"missing {rb_path}")

    print(f"  reading {ho_path}")
    df_ho = pd.read_csv(ho_path)
    print(f"  reading {rb_path}")
    df_rb = pd.read_csv(rb_path)
    print(f"    HO 5-min rows: {len(df_ho):,}")
    print(f"    RB 5-min rows: {len(df_rb):,}")

    # Group 5-min returns by trading_date and apply TSRV per asset.
    rv_ho = _aggregate_tsrv_per_day(df_ho, K=K, asset_name="HO")
    rv_rb = _aggregate_tsrv_per_day(df_rb, K=K, asset_name="RB")

    # Merge on trading_date
    merged = rv_ho.merge(rv_rb, on="trading_date", suffixes=("_HO", "_RB"),
                          how="outer", validate="one_to_one")
    merged = merged.rename(columns={
        "rv_HO": "rv_HO", "n_returns_HO": "n_returns_HO",
        "rv_RB": "rv_RB", "n_returns_RB": "n_returns_RB",
    })
    merged = merged[["trading_date", "rv_HO", "n_returns_HO",
                     "rv_RB", "n_returns_RB"]]
    merged = merged.sort_values("trading_date").reset_index(drop=True)
    print(f"  merged daily-RV rows: {len(merged)}")

    # Compare to existing daily_rv.csv
    existing_stats: Optional[dict] = None
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        if "rv_HO" in existing.columns:
            existing_stats = {
                "n_rows":      int(len(existing)),
                "rv_HO_mean":  float(existing["rv_HO"].mean()),
                "rv_HO_std":   float(existing["rv_HO"].std()),
                "rv_RB_mean":  float(existing["rv_RB"].mean()),
                "rv_RB_std":   float(existing["rv_RB"].std()),
            }
            print()
            print(f"  EXISTING daily_rv.csv (legacy sum-of-squares):")
            print(f"    rv_HO: mean={existing_stats['rv_HO_mean']:.6f}  std={existing_stats['rv_HO_std']:.6f}")
            print(f"    rv_RB: mean={existing_stats['rv_RB_mean']:.6f}  std={existing_stats['rv_RB_std']:.6f}")

    new_stats = {
        "n_rows":      int(len(merged)),
        "rv_HO_mean":  float(merged["rv_HO"].mean()),
        "rv_HO_std":   float(merged["rv_HO"].std()),
        "rv_RB_mean":  float(merged["rv_RB"].mean()),
        "rv_RB_std":   float(merged["rv_RB"].std()),
    }
    print()
    print(f"  NEW daily_rv.csv (TSRV K={K}):")
    print(f"    rv_HO: mean={new_stats['rv_HO_mean']:.6f}  std={new_stats['rv_HO_std']:.6f}")
    print(f"    rv_RB: mean={new_stats['rv_RB_mean']:.6f}  std={new_stats['rv_RB_std']:.6f}")
    if existing_stats is not None:
        print(f"    rv_HO ratio (new / old): {new_stats['rv_HO_mean'] / max(existing_stats['rv_HO_mean'], 1e-30):.4f}")
        print(f"    rv_RB ratio (new / old): {new_stats['rv_RB_mean'] / max(existing_stats['rv_RB_mean'], 1e-30):.4f}")

    # Empirical AR(1) of the new daily RV — the smoking gun the alpha=200
    # diagnosis hinges on. After TSRV, this should be much closer to 1.
    rho1 = _ar1(merged["rv_HO"].values)
    print()
    print(f"  Lag-1 autocorrelation of new TSRV daily RV (HO): rho_1 = {rho1:.4f}")
    print(f"    (literature commodity vol: rho_1 ~ 0.95+, alpha ~ 13)")
    print(f"    (legacy sum-of-squares had rho_1 ~ 0.45, alpha ~ 200)")
    if rho1 > 0.85:
        print(f"    ✓  TSRV got rho_1 above 0.85 — alpha should drop to literature range")
    elif rho1 > 0.65:
        print(f"    ?  rho_1 in 0.65-0.85 range — alpha likely 30-80, partial improvement")
    else:
        print(f"    ✗  rho_1 < 0.65 — TSRV insufficient at this K, consider Fallback A")

    if dry_run:
        print()
        print("  DRY RUN: not writing daily_rv.csv")
        return {"existing": existing_stats, "new": new_stats, "rho1_HO": rho1}

    # Backup the existing file
    if os.path.exists(out_path):
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = f"{out_path}.bak_{ts}"
        shutil.copy2(out_path, backup_path)
        print()
        print(f"  backed up: {backup_path}")

    merged.to_csv(out_path, index=False)
    print(f"  wrote: {out_path}")

    return {"existing": existing_stats, "new": new_stats, "rho1_HO": rho1}


# ===========================================================================
# Equities: re-derive 5-min returns from raw 1-min data, then apply TSRV
# ===========================================================================

def recompute_equities_rv(
    pair: str,
    raw_dir: str = "data/equities/databento_1m",
    out_dir: str = "data/equities/processed",
    K: int = 5,
    dry_run: bool = False,
) -> dict:
    """Rebuild data/equities/processed/{pair}/daily_rv.csv using TSRV.

    The pair name (e.g. "V_MA") is split into the two ticker symbols
    (e.g. "V" and "MA"). The raw 1-min data lives in
    `{raw_dir}/{ticker}.csv`. We re-derive 5-min returns via the same
    `compute_5min_returns` helper that the prepare script uses, then
    apply TSRV per day per ticker.

    Reads:
        {raw_dir}/{ticker_a}.csv
        {raw_dir}/{ticker_b}.csv

    Writes:
        {out_dir}/{pair}/daily_rv.csv

    Returns a dict with before/after RV stats.
    """
    print()
    print("=" * 70)
    print(f" EQUITIES TSRV recompute: pair={pair}, K={K}")
    print("=" * 70)

    # Lazy import — equities_prepare_data has its own dependencies
    from equities_prepare_data import compute_5min_returns

    if "_" not in pair:
        raise ValueError(f"--pair must be ticker_ticker form (got {pair!r})")
    ticker_a, ticker_b = pair.split("_", 1)

    raw_a = os.path.join(raw_dir, f"{ticker_a}.csv")
    raw_b = os.path.join(raw_dir, f"{ticker_b}.csv")
    if not os.path.exists(raw_a):
        raise FileNotFoundError(f"missing {raw_a}")
    if not os.path.exists(raw_b):
        raise FileNotFoundError(f"missing {raw_b}")

    print(f"  reading raw 1-min: {raw_a}")
    df_a = pd.read_csv(raw_a)
    print(f"  reading raw 1-min: {raw_b}")
    df_b = pd.read_csv(raw_b)
    print(f"    {ticker_a} 1-min rows: {len(df_a):,}")
    print(f"    {ticker_b} 1-min rows: {len(df_b):,}")

    # Re-derive 5-min returns the same way the prepare script does.
    print(f"  computing 5-min returns ({ticker_a})...")
    ret5_a = compute_5min_returns(df_a)
    print(f"  computing 5-min returns ({ticker_b})...")
    ret5_b = compute_5min_returns(df_b)

    # Aggregate to daily TSRV per ticker.
    rv_a = _aggregate_tsrv_per_day(
        ret5_a.dropna(subset=["log_return"]), K=K,
        asset_name=ticker_a, date_col="date",
    )
    rv_b = _aggregate_tsrv_per_day(
        ret5_b.dropna(subset=["log_return"]), K=K,
        asset_name=ticker_b, date_col="date",
    )

    # Merge — equities prepare uses ticker-name-suffixed columns
    rv_a = rv_a.rename(columns={
        "rv_" + ticker_a: f"rv_{ticker_a}",
        "n_returns_" + ticker_a: f"n_returns_{ticker_a}",
        "trading_date": "date",
    })
    rv_b = rv_b.rename(columns={
        "rv_" + ticker_b: f"rv_{ticker_b}",
        "n_returns_" + ticker_b: f"n_returns_{ticker_b}",
        "trading_date": "date",
    })
    merged = rv_a.merge(rv_b, on="date", how="outer", validate="one_to_one")
    merged = merged.sort_values("date").reset_index(drop=True)
    print(f"  merged daily-RV rows: {len(merged)}")

    pair_dir = os.path.join(out_dir, pair)
    out_path = os.path.join(pair_dir, "daily_rv.csv")

    existing_stats: Optional[dict] = None
    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        existing_stats = {
            "n_rows":              int(len(existing)),
            f"rv_{ticker_a}_mean": float(existing[f"rv_{ticker_a}"].mean())
                                    if f"rv_{ticker_a}" in existing.columns else None,
            f"rv_{ticker_b}_mean": float(existing[f"rv_{ticker_b}"].mean())
                                    if f"rv_{ticker_b}" in existing.columns else None,
        }
        print()
        print(f"  EXISTING daily_rv.csv (legacy sum-of-squares):")
        for k, v in existing_stats.items():
            if v is not None:
                print(f"    {k}: {v:.6f}" if isinstance(v, float) else f"    {k}: {v}")

    new_stats = {
        "n_rows":              int(len(merged)),
        f"rv_{ticker_a}_mean": float(merged[f"rv_{ticker_a}"].mean()),
        f"rv_{ticker_b}_mean": float(merged[f"rv_{ticker_b}"].mean()),
    }
    print()
    print(f"  NEW daily_rv.csv (TSRV K={K}):")
    for k, v in new_stats.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.6f}")
        else:
            print(f"    {k}: {v}")

    rho1 = _ar1(merged[f"rv_{ticker_a}"].values)
    print()
    print(f"  Lag-1 autocorrelation of new TSRV daily RV ({ticker_a}): rho_1 = {rho1:.4f}")
    print(f"    (target: rho_1 > 0.85 for alpha to land in literature range)")

    if dry_run:
        print()
        print("  DRY RUN: not writing daily_rv.csv")
        return {"existing": existing_stats, "new": new_stats, "rho1": rho1}

    if os.path.exists(out_path):
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = f"{out_path}.bak_{ts}"
        shutil.copy2(out_path, backup_path)
        print()
        print(f"  backed up: {backup_path}")
    else:
        os.makedirs(pair_dir, exist_ok=True)

    merged.to_csv(out_path, index=False)
    print(f"  wrote: {out_path}")

    return {"existing": existing_stats, "new": new_stats, "rho1": rho1}


# ===========================================================================
# Helpers
# ===========================================================================

def _aggregate_tsrv_per_day(
    df_returns: pd.DataFrame,
    K: int,
    asset_name: str,
    date_col: str = "trading_date",
) -> pd.DataFrame:
    """Group 5-min returns by trading date and apply compute_daily_tsrv per group.

    Returns a DataFrame with columns [date_col, rv_{asset_name}, n_returns_{asset_name}].
    """
    work = df_returns.dropna(subset=["log_return"]).copy()

    # Coerce date column to a string for stable grouping
    if work[date_col].dtype != "object":
        work[date_col] = work[date_col].astype(str)

    rv_col = f"rv_{asset_name}"
    n_col = f"n_returns_{asset_name}"

    out_rows: list[dict] = []
    n_groups = 0
    n_too_short = 0
    for date_str, sub in work.groupby(date_col, sort=True):
        n_groups += 1
        log_returns = sub["log_return"].values.astype(np.float64)
        n_returns = len(log_returns)
        if n_returns < 30:
            # Match the existing min_returns_per_day=30 behaviour
            n_too_short += 1
            out_rows.append({date_col: date_str, rv_col: np.nan, n_col: int(n_returns)})
            continue
        rv = compute_daily_tsrv(log_returns, K=K)
        out_rows.append({date_col: date_str, rv_col: float(rv), n_col: int(n_returns)})

    print(f"    {asset_name}: {n_groups} trading days, {n_too_short} below min_returns_per_day=30")
    return pd.DataFrame(out_rows)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=["petroleum", "equities", "both"],
                        default="both",
                        help="Which asset class to process (default: both)")
    parser.add_argument("--pair", default="V_MA",
                        help="Equities pair (default: V_MA, ignored for petroleum)")
    parser.add_argument("--K", type=int, default=5,
                        help="TSRV subsample count (default: 5)")
    parser.add_argument("--petroleum-data-dir", default="data/historical/petroleum")
    parser.add_argument("--equities-raw-dir", default="data/equities/databento_1m")
    parser.add_argument("--equities-out-dir", default="data/equities/processed")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats and rho_1 but don't write files")
    args = parser.parse_args()

    summary: dict = {}

    if args.asset in ("petroleum", "both"):
        try:
            summary["petroleum"] = recompute_petroleum_rv(
                data_dir=args.petroleum_data_dir,
                K=args.K,
                dry_run=args.dry_run,
            )
        except FileNotFoundError as e:
            print(f"\nERROR (petroleum): {e}", file=sys.stderr)
            if args.asset == "petroleum":
                return 2
            print("  continuing with equities...", file=sys.stderr)

    if args.asset in ("equities", "both"):
        try:
            summary["equities"] = recompute_equities_rv(
                pair=args.pair,
                raw_dir=args.equities_raw_dir,
                out_dir=args.equities_out_dir,
                K=args.K,
                dry_run=args.dry_run,
            )
        except FileNotFoundError as e:
            print(f"\nERROR (equities): {e}", file=sys.stderr)
            if args.asset == "equities":
                return 2
            print("  petroleum result preserved", file=sys.stderr)
        except ImportError as e:
            print(f"\nERROR (equities): could not import compute_5min_returns: {e}",
                  file=sys.stderr)
            if args.asset == "equities":
                return 3

    print()
    print("=" * 70)
    print(" SUMMARY")
    print("=" * 70)
    for asset, stats in summary.items():
        print(f"  {asset}:")
        if "rho1_HO" in stats:
            print(f"    HO lag-1 autocorrelation = {stats['rho1_HO']:.4f}")
        elif "rho1" in stats:
            print(f"    lag-1 autocorrelation    = {stats['rho1']:.4f}")
    print()
    print("Next step: re-run the calibration sbatches:")
    print("  sbatch scripts/slurm/historical_calibrate.sbatch")
    print("  sbatch scripts/slurm/equities_calibrate.sbatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
