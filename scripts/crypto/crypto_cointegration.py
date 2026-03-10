"""Cointegration analysis for SOL/ETH crypto pair.

Tests: Engle-Granger and Johansen on full sample + rolling windows.
Supports multi-frequency testing (5min, 15min, 30min, 1h, daily).

Usage:
    python scripts/crypto/crypto_cointegration.py --config config/crypto.yaml
    python scripts/crypto/crypto_cointegration.py --config config/crypto.yaml --frequencies 5min,1h,daily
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

# Frequency label -> subsampling step from 5-min bars
FREQ_STEP_MAP = {
    "5min": 1,
    "15min": 3,
    "30min": 6,
    "1h": 12,
    "daily": 288,
}

# For high-frequency data: cap total bars fed to statsmodels coint()
# to avoid OOM.  Also use smaller rolling window at 5-min.
_EG_MAX_BARS = {
    "5min": 50_000,
    "15min": None,
    "30min": None,
    "1h": None,
    "daily": None,
}

# Rolling window size in days, per frequency
_ROLLING_WINDOW_DAYS = {
    "5min": 30,     # 30 days = 8640 bars at 5-min
    "15min": 60,
    "30min": 60,
    "1h": 90,       # current default
    "daily": 90,
}


def engle_granger_crypto(
    df: pd.DataFrame,
    window_days: int | None = None,
    subsample_step: int = 12,
    max_bars: int | None = None,
) -> dict:
    """Engle-Granger cointegration test on log-prices.

    Parameters
    ----------
    df : DataFrame with close_a, close_b columns (5-min bars).
    window_days : if set, use only the last *window_days* of raw bars
        before subsampling.
    subsample_step : stride for subsampling raw 5-min bars (default 12 = hourly).
    max_bars : if set, cap the *subsampled* series to the last max_bars
        observations to avoid OOM in statsmodels coint().
    """
    from statsmodels.tsa.stattools import coint

    lp_a = np.log(df["close_a"].values)
    lp_b = np.log(df["close_b"].values)

    if window_days is not None:
        bars_per_day = 288
        n = window_days * bars_per_day
        lp_a = lp_a[-n:]
        lp_b = lp_b[-n:]

    # Subsample
    lp_a = lp_a[::subsample_step]
    lp_b = lp_b[::subsample_step]

    # Cap to max_bars if requested (take tail to keep most recent data)
    if max_bars is not None and len(lp_a) > max_bars:
        lp_a = lp_a[-max_bars:]
        lp_b = lp_b[-max_bars:]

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
        "subsample_step": subsample_step,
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
    subsample_step: int = 12,
) -> list[dict]:
    """Rolling Engle-Granger test with breakdown detection.

    Parameters
    ----------
    subsample_step : stride for subsampling the 5-min bars within each
        rolling window before calling statsmodels coint().
    """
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
            # Subsample within window
            t_stat, p_value, _ = coint(
                lp_a[start:end:subsample_step],
                lp_b[start:end:subsample_step],
            )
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


def _parse_frequencies(freq_str: str) -> dict[str, int]:
    """Parse comma-separated frequency labels into {label: step} dict."""
    freq_map = {}
    for label in freq_str.split(","):
        label = label.strip()
        if label not in FREQ_STEP_MAP:
            raise ValueError(
                f"Unknown frequency '{label}'. "
                f"Valid options: {', '.join(FREQ_STEP_MAP.keys())}"
            )
        freq_map[label] = FREQ_STEP_MAP[label]
    return freq_map


def main():
    parser = argparse.ArgumentParser(description="Cointegration analysis for crypto pair")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument(
        "--frequencies",
        default="5min,15min,30min,1h,daily",
        help="Comma-separated frequency labels to test. "
             "Options: 5min,15min,30min,1h,daily (default: all)",
    )
    args = parser.parse_args()

    freq_map = _parse_frequencies(args.frequencies)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    bars_path = os.path.join(proc_dir, config["data"]["bars_file"])
    print(f"Loading bars from {bars_path}...")
    df = pd.read_csv(bars_path)
    print(f"  {len(df)} bars")

    output: dict = {}

    # --- Multi-frequency Engle-Granger + rolling tests ---
    for freq_label, step in freq_map.items():
        max_bars = _EG_MAX_BARS.get(freq_label)
        window_days = _ROLLING_WINDOW_DAYS.get(freq_label, 90)

        # Full-sample Engle-Granger
        print(f"\n=== Engle-Granger @ {freq_label} (step={step}) ===")
        eg = engle_granger_crypto(
            df, subsample_step=step, max_bars=max_bars,
        )
        print(f"  t-stat={eg['t_stat']:.4f}, p={eg['p_value']:.4f}, "
              f"reject@5%={eg['reject_5pct']}, n_obs={eg['n_obs']}")
        output[f"engle_granger_{freq_label}"] = eg

        # Rolling Engle-Granger
        print(f"\n=== Rolling EG @ {freq_label} "
              f"(window={window_days}d, step=7d) ===")
        rolling_results, breakdowns = rolling_cointegration(
            df, window_days=window_days, subsample_step=step,
        )
        n_reject = sum(1 for r in rolling_results if r["reject_10pct"])
        frac = n_reject / max(len(rolling_results), 1)
        print(f"  {len(rolling_results)} windows, {n_reject} reject H0 "
              f"({frac:.1%} cointegrated)")
        print(f"  {len(breakdowns)} breakdown periods")
        for bp in breakdowns:
            print(f"    {bp['start']} to {bp['end']} "
                  f"({bp['consecutive_windows']} consecutive)")

        output[f"rolling_{freq_label}"] = {
            "window_days": window_days,
            "n_windows": len(rolling_results),
            "n_reject_10pct": n_reject,
            "fraction_cointegrated": frac,
            "breakdown_periods": breakdowns,
            "windows": rolling_results,
        }

    # --- Backward-compatible aliases (point to 1h if available) ---
    if "engle_granger_1h" in output:
        output["engle_granger_full"] = output["engle_granger_1h"]
    if "rolling_1h" in output:
        output["rolling"] = output["rolling_1h"]

    # --- Johansen (always at daily — needs daily for VAR lag structure) ---
    print("\n=== Full-sample Johansen (daily) ===")
    joh = johansen_crypto(df)
    if "error" not in joh:
        print(f"  Trace stats: {joh['trace_stats']}")
        print(f"  95% critical: {joh['trace_crit_95']}")
        print(f"  Cointegrating relations: {joh['n_cointegrating']}")
    else:
        print(f"  {joh['error']}")
    output["johansen_full"] = joh

    # --- Frequency comparison summary table ---
    freq_comparison = {}
    for freq_label in freq_map:
        eg_key = f"engle_granger_{freq_label}"
        roll_key = f"rolling_{freq_label}"
        eg_data = output.get(eg_key, {})
        roll_data = output.get(roll_key, {})
        freq_comparison[freq_label] = {
            "eg_t_stat": eg_data.get("t_stat"),
            "eg_p_value": eg_data.get("p_value"),
            "eg_reject_5pct": eg_data.get("reject_5pct"),
            "eg_n_obs": eg_data.get("n_obs"),
            "rolling_frac_cointegrated": roll_data.get("fraction_cointegrated"),
            "rolling_n_windows": roll_data.get("n_windows"),
            "n_breakdowns": len(roll_data.get("breakdown_periods", [])),
        }
    output["frequency_comparison"] = freq_comparison

    # Print summary table
    print("\n=== Frequency Comparison Summary ===")
    print(f"  {'freq':<8} {'EG t-stat':>10} {'EG p':>8} {'EG rej@5%':>10} "
          f"{'roll frac':>10} {'breakdowns':>11}")
    for freq_label, row in freq_comparison.items():
        t_s = f"{row['eg_t_stat']:.3f}" if row["eg_t_stat"] is not None else "N/A"
        p_s = f"{row['eg_p_value']:.4f}" if row["eg_p_value"] is not None else "N/A"
        rej = str(row["eg_reject_5pct"]) if row["eg_reject_5pct"] is not None else "N/A"
        frac = (f"{row['rolling_frac_cointegrated']:.1%}"
                if row["rolling_frac_cointegrated"] is not None else "N/A")
        nbd = str(row["n_breakdowns"])
        print(f"  {freq_label:<8} {t_s:>10} {p_s:>8} {rej:>10} {frac:>10} {nbd:>11}")

    # Save results
    out_path = os.path.join(results_dir, config["results"]["cointegration"])
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
