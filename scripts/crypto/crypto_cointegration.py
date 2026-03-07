"""Cointegration analysis for SOL/ETH crypto pair.

Tests: Engle-Granger and Johansen on full sample + rolling windows.

Usage:
    python scripts/crypto/crypto_cointegration.py --config config/crypto.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def engle_granger_crypto(df: pd.DataFrame, window_days: int | None = None) -> dict:
    """Engle-Granger cointegration test on log-prices.

    Subsamples to hourly (step=12) to avoid OOM on 500k+ bars.
    """
    from statsmodels.tsa.stattools import coint

    lp_a = np.log(df["close_a"].values)
    lp_b = np.log(df["close_b"].values)

    if window_days is not None:
        bars_per_day = 288
        n = window_days * bars_per_day
        lp_a = lp_a[-n:]
        lp_b = lp_b[-n:]

    # Subsample to hourly to keep ADF tractable
    step = 12  # 5min * 12 = 1 hour
    lp_a = lp_a[::step]
    lp_b = lp_b[::step]

    t_stat, p_value, crit_values = coint(lp_a, lp_b)
    return {
        "method": "engle_granger",
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "critical_values": {
            "1pct": float(crit_values[0]),
            "5pct": float(crit_values[1]),
            "10pct": float(crit_values[2]),
        },
        "n_obs": len(lp_a),
        "reject_5pct": bool(p_value < 0.05),
    }


def johansen_crypto(df: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 5) -> dict:
    """Johansen cointegration test."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    lp_a = np.log(df["close_a"].values)
    lp_b = np.log(df["close_b"].values)
    data = np.column_stack([lp_a, lp_b])

    # Subsample to daily to avoid memory issues with 5-min data
    step = 288
    data_daily = data[::step]
    if len(data_daily) < k_ar_diff + 10:
        return {"method": "johansen", "error": "insufficient_data"}

    result = coint_johansen(data_daily, det_order, k_ar_diff)
    trace_stats = result.lr1.tolist()
    trace_crit = result.cvt.tolist()  # [90%, 95%, 99%] for each r
    max_eigen_stats = result.lr2.tolist()
    max_eigen_crit = result.cvm.tolist()

    return {
        "method": "johansen",
        "n_obs_daily": len(data_daily),
        "trace_stats": trace_stats,
        "trace_crit_95": [row[1] for row in trace_crit],
        "max_eigen_stats": max_eigen_stats,
        "max_eigen_crit_95": [row[1] for row in max_eigen_crit],
        "n_cointegrating": sum(
            1 for ts, cv in zip(trace_stats, [row[1] for row in trace_crit])
            if ts > cv
        ),
    }


def rolling_cointegration(
    df: pd.DataFrame,
    window_days: int = 90,
    step_days: int = 7,
    bars_per_day: int = 288,
) -> list[dict]:
    """Rolling Engle-Granger test with breakdown detection."""
    from statsmodels.tsa.stattools import coint

    window_bars = window_days * bars_per_day
    step_bars = step_days * bars_per_day
    n = len(df)

    lp_a = np.log(df["close_a"].values)
    lp_b = np.log(df["close_b"].values)

    results = []
    consecutive_fail = 0
    breakdown_periods = []
    current_breakdown_start = None

    for start in range(0, n - window_bars, step_bars):
        end = start + window_bars
        ts_start = str(df["timestamp"].iloc[start])
        ts_end = str(df["timestamp"].iloc[end - 1])

        try:
            # Subsample to hourly within window
            step_sub = 12
            t_stat, p_value, _ = coint(lp_a[start:end:step_sub], lp_b[start:end:step_sub])
        except Exception:
            p_value = 1.0
            t_stat = 0.0

        reject = bool(p_value < 0.10)
        record = {
            "start": ts_start,
            "end": ts_end,
            "t_stat": float(t_stat),
            "p_value": float(p_value),
            "reject_10pct": reject,
        }
        results.append(record)

        if not reject:
            consecutive_fail += 1
            if current_breakdown_start is None:
                current_breakdown_start = ts_start
        else:
            if consecutive_fail > 0 and current_breakdown_start is not None:
                breakdown_periods.append({
                    "start": current_breakdown_start,
                    "end": ts_start,
                    "consecutive_windows": consecutive_fail,
                })
            consecutive_fail = 0
            current_breakdown_start = None

    # Close any open breakdown
    if consecutive_fail > 0 and current_breakdown_start is not None:
        breakdown_periods.append({
            "start": current_breakdown_start,
            "end": results[-1]["end"] if results else "unknown",
            "consecutive_windows": consecutive_fail,
        })

    for r in results:
        r["n_breakdown_periods"] = len(breakdown_periods)

    return results, breakdown_periods


def main():
    parser = argparse.ArgumentParser(description="Cointegration analysis for crypto pair")
    parser.add_argument("--config", default="config/crypto.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    bars_path = os.path.join(proc_dir, config["data"]["bars_file"])
    print(f"Loading bars from {bars_path}...")
    df = pd.read_parquet(bars_path)
    print(f"  {len(df)} bars")

    # Full-sample tests
    print("\n=== Full-sample Engle-Granger ===")
    eg = engle_granger_crypto(df)
    print(f"  t-stat={eg['t_stat']:.4f}, p={eg['p_value']:.4f}, reject@5%={eg['reject_5pct']}")

    print("\n=== Full-sample Johansen ===")
    joh = johansen_crypto(df)
    if "error" not in joh:
        print(f"  Trace stats: {joh['trace_stats']}")
        print(f"  95% critical: {joh['trace_crit_95']}")
        print(f"  Cointegrating relations: {joh['n_cointegrating']}")
    else:
        print(f"  {joh['error']}")

    # Rolling test
    print("\n=== Rolling Engle-Granger (90-day, weekly step) ===")
    rolling_results, breakdowns = rolling_cointegration(df)
    n_reject = sum(1 for r in rolling_results if r["reject_10pct"])
    print(f"  {len(rolling_results)} windows, {n_reject} reject H0 (cointegrated)")
    print(f"  {len(breakdowns)} breakdown periods")
    for bp in breakdowns:
        print(f"    {bp['start']} to {bp['end']} ({bp['consecutive_windows']} consecutive)")

    # Save results
    output = {
        "engle_granger_full": eg,
        "johansen_full": joh,
        "rolling": {
            "n_windows": len(rolling_results),
            "n_reject_10pct": n_reject,
            "fraction_cointegrated": n_reject / max(len(rolling_results), 1),
            "breakdown_periods": breakdowns,
            "windows": rolling_results,
        },
    }
    out_path = os.path.join(results_dir, config["results"]["cointegration"])
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
