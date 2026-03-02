#!/usr/bin/env python3
"""
H Estimation Comparison: Whittle MLE vs log_qv vs seg_sig_w100.

Runs rolling 60-day H estimates on both pairs using day-session bars,
comparing three estimators on real commodity spread data.

Usage:
  python scripts/historical_h_comparison.py \
      --data-dir data/historical --out-dir results/historical
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

# Reuse existing Whittle estimator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from historical_data import estimate_hurst_whittle, construct_spread

# ---------------------------------------------------------------------------
# Polynomial coefficients from h_estimator aggregate (97 synthetic H values)
# Format: [c0, c1, c2, c3] for H = c0 + c1*x + c2*x^2 + c3*x^3
# np.polyval expects [c3, c2, c1, c0] (highest degree first)
# ---------------------------------------------------------------------------
# Tier 2 log_qv poly_deg3 (RMSE=0.028, R²=0.990)
LOG_QV_COEFFS_T2 = np.array([0.000231, 0.001720, -0.078662, 0.233155])
# Tier 2 seg_sig_w100 log_poly_deg3 (RMSE=0.031, R²=0.988)
SEG_SIG_W100_COEFFS_T2 = np.array([0.002104, 0.030056, -0.031219, -0.224082])

# Tier 1 for reference
LOG_QV_COEFFS_T1 = np.array([0.000185, 0.001099, -0.080761, 0.237887])
SEG_SIG_W100_COEFFS_T1 = np.array([0.001693, 0.021970, -0.081593, -0.313298])

# Day-session hours (CT)
CBOT_DAY_HOURS = list(range(9, 13))   # 9,10,11,12
NYMEX_DAY_HOURS = list(range(8, 15))  # 8-14


def estimate_H_log_qv(spread: np.ndarray, coeffs: np.ndarray) -> float:
    """H from quadratic variation via cubic polynomial. ~1268 FLOPs."""
    qv = np.sum(np.diff(spread) ** 2)
    if qv <= 0:
        return np.nan
    return float(np.clip(np.polyval(coeffs, np.log(qv)), 0.05, 0.95))


def estimate_H_seg_sig_w100(spread: np.ndarray, coeffs: np.ndarray) -> float:
    """H from segmented log-signature (W=100 segments) via cubic polynomial.

    Matches h_estimator_worker.py (Eq. 7.61): sum of absolute Levy areas
    across W=100 contiguous segments.  The Levy area is the level-2
    log-signature component [e_0, e_1] of the time-augmented path.
    The polynomial maps log(sum) → H.
    """
    try:
        import iisignature
    except ImportError:
        return np.nan

    n = len(spread)
    W = 100          # number of segments (matches WINDOWS_SEG entry)
    ws = n // W      # steps per segment
    if ws < 2:
        return np.nan

    # Build time-augmented path
    t = np.linspace(0, 1, n)
    path = np.column_stack([t, spread])

    # Level-2 logsig: components [L^1_0, L^1_1, L^2_{[0,1]}]
    # L^2_{[0,1]} = Levy area = 0.5*(S^{01} - S^{10})
    s_prep = iisignature.prepare(2, 2)

    # Sum of absolute Levy areas across W contiguous segments
    acc = 0.0
    for w_idx in range(W):
        i0 = w_idx * ws
        i1 = min(i0 + ws, n - 1) + 1
        ls = iisignature.logsig(path[i0:i1], s_prep)  # (3,)
        acc += abs(ls[2])                               # |Levy area|

    if acc <= 0:
        return np.nan

    return float(np.clip(np.polyval(coeffs, np.log(acc)), 0.05, 0.95))


def load_hourly_pair(data_dir: str, pair_name: str, exchange: str):
    """Load aligned hourly data and extract day-session bars."""
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)

    # Determine leg names from columns
    close_cols = [c for c in df.columns if c.startswith("close_")]
    if len(close_cols) < 2:
        raise ValueError(f"Expected 2 close columns, got {close_cols}")
    name_a = close_cols[0].split("_", 1)[1]
    name_b = close_cols[1].split("_", 1)[1]

    # Day-session filter
    hours = CBOT_DAY_HOURS if exchange == "CBOT" else NYMEX_DAY_HOURS
    hour_ct = df["hour_bin"].dt.tz_convert("America/Chicago").dt.hour
    day_mask = hour_ct.isin(hours)
    day_df = df[day_mask].copy()

    return day_df, name_a, name_b


def run_rolling_comparison(
    day_df: pd.DataFrame,
    name_a: str,
    name_b: str,
    pair_name: str,
    lookback_days: int = 60,
    step_days: int = 5,
):
    """Rolling H estimation comparison over day-session bars."""
    # Construct spread (full-sample hedge ratio for this comparison)
    p1 = day_df[f"close_{name_a}"].values
    p2 = day_df[f"close_{name_b}"].values
    spread, hedge_ratio, coint_p = construct_spread(p1, p2)
    print(f"  Hedge ratio: {hedge_ratio:.4f}, coint p-value: {coint_p:.4f}")

    # Get unique trading dates
    day_df = day_df.copy()
    day_df["date"] = day_df["hour_bin"].dt.date
    dates = sorted(day_df["date"].unique())

    # Rolling windows
    results = []
    n_dates = len(dates)

    for i in range(lookback_days, n_dates, step_days):
        window_dates = dates[i - lookback_days : i]
        mask = day_df["date"].isin(window_dates)
        window_spread = spread[mask.values]

        if len(window_spread) < 50:
            continue

        date_str = str(dates[i])

        # Whittle
        t0 = time.perf_counter()
        H_whittle = estimate_hurst_whittle(window_spread)
        t_whittle = time.perf_counter() - t0

        # log_qv
        t0 = time.perf_counter()
        H_log_qv = estimate_H_log_qv(window_spread, LOG_QV_COEFFS_T2)
        t_log_qv = time.perf_counter() - t0

        # seg_sig_w100
        t0 = time.perf_counter()
        H_seg_sig = estimate_H_seg_sig_w100(window_spread, SEG_SIG_W100_COEFFS_T2)
        t_seg_sig = time.perf_counter() - t0

        results.append({
            "date": date_str,
            "n_bars": len(window_spread),
            "H_whittle": round(H_whittle, 4) if np.isfinite(H_whittle) else None,
            "H_log_qv": round(H_log_qv, 4) if np.isfinite(H_log_qv) else None,
            "H_seg_sig_w100": round(H_seg_sig, 4) if np.isfinite(H_seg_sig) else None,
            "time_whittle_ms": round(t_whittle * 1000, 2),
            "time_log_qv_ms": round(t_log_qv * 1000, 4),
            "time_seg_sig_ms": round(t_seg_sig * 1000, 2),
        })

    return pd.DataFrame(results), hedge_ratio, coint_p


def summarize(df: pd.DataFrame, pair_name: str) -> dict:
    """Compute summary statistics for the comparison."""
    valid = df.dropna(subset=["H_whittle", "H_log_qv"])
    summary = {
        "pair": pair_name,
        "n_windows": len(df),
        "n_valid": len(valid),
    }

    for col in ["H_whittle", "H_log_qv", "H_seg_sig_w100"]:
        vals = df[col].dropna()
        if len(vals) > 0:
            summary[f"{col}_mean"] = round(float(vals.mean()), 4)
            summary[f"{col}_std"] = round(float(vals.std()), 4)
            summary[f"{col}_median"] = round(float(vals.median()), 4)
            summary[f"{col}_q05"] = round(float(vals.quantile(0.05)), 4)
            summary[f"{col}_q95"] = round(float(vals.quantile(0.95)), 4)

    # Cross-estimator correlations
    if len(valid) > 10:
        corr_wq = np.corrcoef(valid["H_whittle"], valid["H_log_qv"])[0, 1]
        summary["corr_whittle_log_qv"] = round(float(corr_wq), 4)

        valid2 = df.dropna(subset=["H_whittle", "H_seg_sig_w100"])
        if len(valid2) > 10:
            corr_ws = np.corrcoef(
                valid2["H_whittle"], valid2["H_seg_sig_w100"]
            )[0, 1]
            summary["corr_whittle_seg_sig"] = round(float(corr_ws), 4)

    # Timing
    for col in ["time_whittle_ms", "time_log_qv_ms", "time_seg_sig_ms"]:
        vals = df[col].dropna()
        if len(vals) > 0:
            summary[f"{col}_mean"] = round(float(vals.mean()), 4)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare H estimators on historical commodity spreads"
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--out-dir", default="results/historical")
    parser.add_argument("--lookback", type=int, default=60,
                        help="Lookback window in trading days")
    parser.add_argument("--step", type=int, default=5,
                        help="Step between rolling windows in trading days")
    args = parser.parse_args()

    pairs = [
        ("petroleum", "NYMEX"),
    ]

    all_summaries = {}

    for pair_name, exchange in pairs:
        print(f"\n{'='*60}")
        print(f"H Estimation Comparison: {pair_name} ({exchange})")
        print(f"{'='*60}")

        pair_data_dir = os.path.join(args.data_dir, pair_name)
        if not os.path.exists(os.path.join(pair_data_dir, "hourly.csv")):
            print(f"  SKIP: {pair_data_dir}/hourly.csv not found")
            continue

        day_df, name_a, name_b = load_hourly_pair(
            args.data_dir, pair_name, exchange
        )
        print(f"  Day-session bars: {len(day_df)}")

        results_df, hedge_ratio, coint_p = run_rolling_comparison(
            day_df, name_a, name_b, pair_name,
            lookback_days=args.lookback, step_days=args.step,
        )

        summary = summarize(results_df, pair_name)
        summary["hedge_ratio"] = round(hedge_ratio, 4)
        summary["coint_pvalue"] = round(coint_p, 6)
        all_summaries[pair_name] = summary

        # Save
        pair_out = os.path.join(args.out_dir, pair_name)
        os.makedirs(pair_out, exist_ok=True)
        csv_path = os.path.join(pair_out, "h_comparison.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"  Saved {csv_path} ({len(results_df)} windows)")

        # Print summary
        print(f"\n  Summary:")
        for k, v in summary.items():
            print(f"    {k}: {v}")

    # Save combined summary
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "h_comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
