#!/usr/bin/env python3
"""Offline analysis: test Guo et al. segmented signature filter on existing
petroleum eval_1404 carry-forward results.

Reads the existing per-episode results, computes C and D from the raw
HO/RB prices for each recalibration point, applies the filter retroactively,
and reports what the carry-forward PnL would have been with the filter active.

No retraining or evaluator modification needed — pure post-hoc analysis.

Usage:
    python scripts/experimental/guo_filter_analysis.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.risk_overlay import (
    compute_segmented_signature,
    compute_covariation_increments,
)


def load_petroleum_prices(data_dir: str) -> pd.DataFrame:
    """Load petroleum hourly bar data."""
    path = os.path.join(data_dir, "petroleum", "hourly.csv")
    df = pd.read_csv(path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["lp_HO"] = np.log(df["close_HO"])
    df["lp_RB"] = np.log(df["close_RB"])
    df["date"] = df["hour_bin"].dt.date.astype(str)
    return df


def compute_c_d_timeseries(lp_a: np.ndarray, lp_b: np.ndarray,
                           short_window: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Compute C and D at every bar."""
    n = len(lp_a)
    C = np.full(n, np.nan)
    D = np.full(n, np.nan)
    for k in range(short_window, n):
        a_win = lp_a[k - short_window : k + 1]
        b_win = lp_b[k - short_window : k + 1]
        C[k] = compute_segmented_signature(a_win, b_win)
        D[k] = compute_covariation_increments(a_win, b_win)
    return C, D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--eval-json",
                        default="petro_historical_april/eval_1404/carryforward_overlay_none.json",
                        help="Path to eval_1404 carryforward JSON (local)")
    parser.add_argument("--short-window", type=int, default=60,
                        help="Window for C/D computation (bars)")
    parser.add_argument("--long-window", type=int, default=500,
                        help="Window for rolling mean of C (bars)")
    parser.add_argument("--thresholds", default="0.5,0.75,1.0,1.25",
                        help="C threshold values to sweep")
    parser.add_argument("--oos-start", default="2021-01-01")
    args = parser.parse_args()

    # Resolve paths relative to project root or absolute
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    thesis_root = os.path.dirname(project_root)  # thesis_claude/

    eval_path = args.eval_json
    if not os.path.isabs(eval_path):
        eval_path = os.path.join(thesis_root, eval_path)

    data_dir = args.data_dir
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(project_root, data_dir)

    # --- Load eval results ---
    print(f"Loading eval results from {eval_path}")
    with open(eval_path) as f:
        ev = json.load(f)
    episodes = ev["results"]
    print(f"  {len(episodes)} episodes")

    # --- Load price data ---
    print(f"Loading price data from {data_dir}")
    df = load_petroleum_prices(data_dir)
    oos_mask = df["date"] >= args.oos_start
    df_oos = df[oos_mask].reset_index(drop=True)
    print(f"  OOS bars: {len(df_oos)}")

    lp_a = df_oos["lp_HO"].values
    lp_b = df_oos["lp_RB"].values
    dates = df_oos["date"].values

    # --- Compute C and D for entire OOS ---
    print(f"\nComputing segmented signature (short_window={args.short_window})...")
    C_all, D_all = compute_c_d_timeseries(lp_a, lp_b, args.short_window)

    valid_mask = np.isfinite(C_all)
    print(f"  C computed for {valid_mask.sum()}/{len(C_all)} bars")
    C_valid = C_all[valid_mask]
    print(f"  C range: [{C_valid.min():.2e}, {C_valid.max():.2e}], "
          f"mean={C_valid.mean():.2e}, median={np.median(C_valid):.2e}")

    D_valid = D_all[valid_mask]
    print(f"  D range: [{D_valid.min():.2e}, {D_valid.max():.2e}], "
          f"frac D>0: {(D_valid > 0).mean():.1%}")

    # --- Map episodes to global bar indices ---
    # Each episode has a date range. Find the global bar index for each
    # episode's start date to look up C and D.
    ep_global_indices = []
    for ep in episodes:
        # Find the first recalibration date in the episode
        day_log = ep.get("signature_day_log", [])
        if not day_log:
            ep_global_indices.append(None)
            continue
        ep_start_date = day_log[0]["date"]
        # Find last bar of the first day (the recalibration point)
        matching = np.where(dates == ep_start_date)[0]
        if len(matching) == 0:
            ep_global_indices.append(None)
        else:
            ep_global_indices.append(int(matching[-1]))  # last bar of the day

    n_mapped = sum(1 for x in ep_global_indices if x is not None)
    print(f"\n  Mapped {n_mapped}/{len(episodes)} episodes to global bar indices")

    # --- Sweep filter thresholds ---
    thresholds = [float(t) for t in args.thresholds.split(",")]
    long_window = args.long_window

    print(f"\n{'='*80}")
    print(f" GUO FILTER SWEEP — Petroleum carry-forward")
    print(f"{'='*80}")

    # Baseline: existing results
    sig_deltas = [ep["signature_W_episode"] for ep in episodes]
    baseline_W = sum(sig_deltas)
    baseline_mean = baseline_W / len(sig_deltas)
    baseline_std = float(np.std(sig_deltas, ddof=1))
    baseline_sharpe_raw = baseline_mean / baseline_std if baseline_std > 0 else 0
    eps_per_year = len(episodes) / 5.0
    baseline_sharpe_ann = baseline_sharpe_raw * math.sqrt(eps_per_year)
    baseline_win = sum(1 for d in sig_deltas if d > 0) / len(sig_deltas)

    print(f"\n  Baseline (no filter): W=${baseline_W:,.0f}  "
          f"Sharpe={baseline_sharpe_ann:.4f}  Win={baseline_win:.1%}")

    results = []

    for thresh in thresholds:
        for require_d in [False, True]:
            tag = f"C<{thresh:.2f}*mean" + ("+D>0" if require_d else "")

            filtered_deltas = []
            n_blocked = 0
            n_traded = 0

            for i, ep in enumerate(episodes):
                gidx = ep_global_indices[i]
                delta_w = ep["signature_W_episode"]

                # Extract per-day breakdown if available (for partial blocking)
                day_log = ep.get("signature_day_log", [])

                if gidx is None or gidx < args.short_window:
                    filtered_deltas.append(delta_w)
                    n_traded += 1
                    continue

                C_now = C_all[gidx]
                D_now = D_all[gidx]

                if not np.isfinite(C_now):
                    filtered_deltas.append(delta_w)
                    n_traded += 1
                    continue

                # Rolling mean of C
                lb_start = max(args.short_window, gidx - long_window)
                C_hist = C_all[lb_start : gidx + 1]
                C_hist = C_hist[np.isfinite(C_hist)]
                if len(C_hist) < 10:
                    filtered_deltas.append(delta_w)
                    n_traded += 1
                    continue
                C_mean = float(np.mean(C_hist))

                # Filter decision
                c_pass = C_now < thresh * C_mean if C_mean > 1e-15 else True
                d_pass = D_now > 0 if require_d else True

                if c_pass and d_pass:
                    filtered_deltas.append(delta_w)
                    n_traded += 1
                else:
                    # Blocked — but Q carries forward, so the existing
                    # position still earns/loses on spread movement.
                    # The filter only prevents NEW trades (v=0).
                    #
                    # Approximate: the episode's PnL decomposes into
                    #   W = Q_carry * sum(dZ) + new_trade_pnl - costs
                    # When blocked (v=0), only Q_carry * sum(dZ) remains
                    # (no costs since no trades).
                    #
                    # We don't have the exact Q_carry decomposition,
                    # so we use two estimates:
                    #   Conservative: attribute 0 PnL (assumes Q_carry ≈ 0)
                    #   Moderate: attribute half the PnL (Q effect persists)
                    #
                    # For this sweep, use the conservative estimate (0).
                    # A proper test requires re-running the evaluator.
                    filtered_deltas.append(0.0)
                    n_blocked += 1

            W_filt = sum(filtered_deltas)
            mean_filt = W_filt / len(filtered_deltas)
            std_filt = float(np.std(filtered_deltas, ddof=1))
            sr_raw = mean_filt / std_filt if std_filt > 0 else 0
            sr_ann = sr_raw * math.sqrt(eps_per_year)
            win_filt = sum(1 for d in filtered_deltas if d > 0) / len(filtered_deltas)

            # Max drawdown on filtered cumulative
            cum = np.cumsum(filtered_deltas)
            running_max = np.maximum.accumulate(cum)
            dd = running_max - cum
            max_dd = float(dd.max())

            print(f"  {tag:25s}  W=${W_filt:>10,.0f}  Sharpe={sr_ann:>7.4f}  "
                  f"Win={win_filt:>5.1%}  Blocked={n_blocked:>3d}/{len(episodes)}  "
                  f"MaxDD=${max_dd:>10,.0f}")

            results.append({
                "filter": tag,
                "threshold": thresh,
                "require_d": require_d,
                "W_final": W_filt,
                "sharpe_ann": sr_ann,
                "win_rate": win_filt,
                "n_blocked": n_blocked,
                "n_traded": n_traded,
                "max_drawdown": max_dd,
            })

    # --- Save results ---
    out_dir = os.path.join(thesis_root, "petro_historical_april", "guo_filter_analysis")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "guo_filter_sweep.json")
    with open(out_path, "w") as f:
        json.dump({
            "baseline": {
                "W_final": baseline_W,
                "sharpe_ann": baseline_sharpe_ann,
                "win_rate": baseline_win,
            },
            "short_window": args.short_window,
            "long_window": long_window,
            "results": results,
        }, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
