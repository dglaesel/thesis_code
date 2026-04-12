#!/usr/bin/env python3
"""Frozen-beta spread analysis for walk-forward evaluation design.

For each asset pair, loads calibrations.json (with alpha_kalman + hedge_ratio
from 2D Kalman), computes frozen-beta spreads at various episode lengths K,
and measures:
  - Beta/alpha drift within frozen episodes
  - AR(1) rho of the frozen spread (stationarity proxy)
  - Variogram-based Hurst estimation
  - ADF reject rate across episodes
  - Spread standard deviation and terminal drift

Outputs:
  - frozen_beta_analysis.json  (per-K statistics)
  - frozen_beta_spreads.png    (sample frozen episodes overlaid)
  - frozen_beta_drift.png      (beta drift vs K with 10% threshold)
  - frozen_beta_stationarity.png (ADF reject % vs K)

Usage:
    python scripts/analyze_frozen_beta.py \
        --asset-class petroleum \
        --data-dir data/historical_adjusted \
        --results-dir results/historical_adjusted \
        --output-dir results/historical_adjusted/petroleum/frozen_beta

    python scripts/analyze_frozen_beta.py \
        --asset-class equities --pair-name V_MA --freq 15min \
        --data-dir data/equities/processed \
        --results-dir results/equities \
        --output-dir results/equities/V_MA/15min/frozen_beta

    python scripts/analyze_frozen_beta.py \
        --asset-class crypto --pair-name BTC_ETH \
        --data-dir data/crypto/processed \
        --results-dir results/crypto \
        --output-dir results/crypto/BTC_ETH/frozen_beta
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)


# ---------------------------------------------------------------------------
# Asset-specific data loading
# ---------------------------------------------------------------------------

def _load_petroleum(data_dir: str, results_dir: str, freq: str):
    """Load petroleum bar data + calibrations."""
    import pandas as pd

    pair_name = "petroleum"
    bar_file = os.path.join(data_dir, pair_name, f"{freq}.csv" if freq != "hourly" else "hourly.csv")
    cal_file = os.path.join(results_dir, pair_name, "calibrations.json")

    df = pd.read_csv(bar_file)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["date"] = df["hour_bin"].dt.tz_convert("America/Chicago").dt.date.astype(str)

    # Day session only
    if "is_day_session_HO" in df.columns:
        df = df[df["is_day_session_HO"] == True].copy().reset_index(drop=True)
    elif "is_day_session" in df.columns:
        df = df[df["is_day_session"] == True].copy().reset_index(drop=True)

    lp_a = np.log(df["close_HO"].values.astype(np.float64))
    lp_b = np.log(df["close_RB"].values.astype(np.float64))
    dates = df["date"].values

    with open(cal_file) as f:
        cals = json.load(f)
    if isinstance(cals, dict):
        cals = cals.get("calibrations", cals)

    return lp_a, lp_b, dates, cals, "2021-01-01"


def _load_equities(data_dir: str, results_dir: str, pair_name: str, freq: str):
    """Load equities bar data + calibrations."""
    import pandas as pd

    bar_file = os.path.join(data_dir, pair_name, freq, "aligned.csv")
    cal_file = os.path.join(results_dir, pair_name, freq, "calibrations.json")

    df = pd.read_csv(bar_file)
    time_col = "timestamp" if "timestamp" in df.columns else "date"
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df["date"] = df[time_col].dt.tz_convert("America/New_York").dt.date.astype(str)

    lp_a = np.log(df["close_a"].values.astype(np.float64))
    lp_b = np.log(df["close_b"].values.astype(np.float64))
    dates = df["date"].values

    with open(cal_file) as f:
        cals = json.load(f)
    if isinstance(cals, dict):
        cals = cals.get("calibrations", cals)

    return lp_a, lp_b, dates, cals, "2022-01-01"


def _load_crypto(data_dir: str, results_dir: str, pair_name: str):
    """Load crypto bar data + calibrations."""
    import pandas as pd

    bar_file = os.path.join(data_dir, pair_name, "bars_5m.csv")
    cal_file = os.path.join(results_dir, pair_name, "calibrations.json")

    df = pd.read_csv(bar_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = df["timestamp"].dt.date.astype(str)

    lp_a = np.log(df["close_a"].values.astype(np.float64))
    lp_b = np.log(df["close_b"].values.astype(np.float64))
    dates = df["date"].values

    with open(cal_file) as f:
        cals = json.load(f)
    if isinstance(cals, dict):
        cals = cals.get("calibrations", cals)

    return lp_a, lp_b, dates, cals, "2023-01-01"


# ---------------------------------------------------------------------------
# 2D Kalman computation (if calibrations lack alpha_kalman)
# ---------------------------------------------------------------------------

def _run_2d_kalman(lp_a: np.ndarray, lp_b: np.ndarray,
                   delta_alpha: float = 1e-5, delta_beta: float = 1e-4,
                   Ve: float = 1e-3):
    """Run 2D Kalman filter on log-price levels. Returns (alphas, betas)."""
    from scripts.historical_bias_corrections import KalmanCointegrationFilter

    n = len(lp_a)
    kf = KalmanCointegrationFilter(delta_alpha=delta_alpha, delta_beta=delta_beta, Ve=Ve)
    init_n = min(20, n)
    kf.fit_batch(lp_a[:init_n], lp_b[:init_n])

    alphas = np.zeros(n)
    betas = np.zeros(n)
    for i in range(init_n):
        alphas[i] = kf._alpha
        betas[i] = kf._beta
    for i in range(init_n, n):
        kf.update(lp_a[i], lp_b[i])
        alphas[i] = kf._alpha
        betas[i] = kf._beta

    return alphas, betas


def _get_alpha_beta_per_bar(lp_a, lp_b, dates, cals, oos_start):
    """Get per-bar alpha and beta arrays. If calibrations have alpha_kalman,
    interpolate from daily calibrations to bars. Otherwise, run 2D Kalman locally."""
    has_alpha = any(c.get("alpha_kalman") is not None for c in cals)

    if has_alpha:
        # Interpolate from daily calibrations to bar-level
        date_key = "date" if "date" in cals[0] else "timestamp"
        cal_dates = [str(c[date_key])[:10] for c in cals]
        cal_alphas = [c.get("alpha_kalman", 0.0) for c in cals]
        cal_betas = [c["hedge_ratio"] for c in cals]

        # Forward-fill: for each bar, use most recent calibration
        alphas = np.zeros(len(lp_a))
        betas = np.ones(len(lp_a))
        cal_idx = 0
        for i in range(len(lp_a)):
            d = dates[i][:10]
            while cal_idx < len(cal_dates) - 1 and cal_dates[cal_idx + 1] <= d:
                cal_idx += 1
            if cal_dates[cal_idx] <= d:
                alphas[i] = cal_alphas[cal_idx]
                betas[i] = cal_betas[cal_idx]
            else:
                alphas[i] = cal_alphas[0]
                betas[i] = cal_betas[0]
        print(f"  Using alpha_kalman from calibrations ({len(cals)} daily records)")
    else:
        print(f"  No alpha_kalman in calibrations — running 2D Kalman locally...")
        alphas, betas = _run_2d_kalman(lp_a, lp_b)
        print(f"  Done ({len(lp_a)} bars)")

    return alphas, betas


# ---------------------------------------------------------------------------
# Frozen-beta analysis
# ---------------------------------------------------------------------------

def _variogram_H(z: np.ndarray, lags=(1, 2, 4, 8, 16, 32, 64, 128)) -> float:
    """Quick variogram-based Hurst estimator."""
    ll, lv = [], []
    for lag in lags:
        if lag < len(z) - 1:
            inc = z[lag:] - z[:-lag]
            var = np.mean(inc ** 2)
            if var > 1e-30:
                ll.append(np.log(lag))
                lv.append(np.log(var))
    if len(ll) < 3:
        return 0.5
    xl = np.array(ll)
    yl = np.array(lv)
    xlm = xl - xl.mean()
    d = float(xlm @ xlm)
    if d < 1e-30:
        return 0.5
    slope = float(xlm @ (yl - yl.mean()) / d)
    return float(np.clip(slope / 2, 0.01, 0.99))


def analyze_frozen_beta(
    lp_a: np.ndarray,
    lp_b: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    dates: np.ndarray,
    oos_start: str,
    K_values: list[int],
    bars_per_day: float,
) -> dict:
    """Run frozen-beta analysis at multiple episode lengths K."""
    oos_mask = dates >= oos_start
    n_oos = oos_mask.sum()
    oos_start_idx = int(np.argmax(oos_mask))

    lp_a_oos = lp_a[oos_start_idx:]
    lp_b_oos = lp_b[oos_start_idx:]
    alphas_oos = alphas[oos_start_idx:]
    betas_oos = betas[oos_start_idx:]

    print(f"  OOS bars: {n_oos}, start={oos_start}")
    print(f"  Beta OOS: mean={betas_oos.mean():.4f}, std={betas_oos.std():.4f}, "
          f"range=[{betas_oos.min():.4f}, {betas_oos.max():.4f}]")
    print(f"  Alpha OOS: mean={alphas_oos.mean():.4f}, std={alphas_oos.std():.4f}")

    results_per_K = []

    for K in K_values:
        if K >= n_oos:
            continue

        beta_drifts = []
        alpha_drifts = []
        spread_stds = []
        spread_terminal_drifts = []
        rhos = []
        H_vals = []
        n_ep = 0

        # Collect sample episodes for plotting (first 10)
        sample_episodes = []

        for start in range(0, n_oos - K, K):
            end = start + K

            # Freeze at episode start
            a_f = alphas_oos[start]
            b_f = betas_oos[start]

            # Frozen spread
            z_frozen = lp_a_oos[start:end + 1] - a_f - b_f * lp_b_oos[start:end + 1]
            z_frozen = z_frozen - z_frozen[0]  # center at 0

            beta_drifts.append(betas_oos[min(end, len(betas_oos) - 1)] - betas_oos[start])
            alpha_drifts.append(alphas_oos[min(end, len(alphas_oos) - 1)] - alphas_oos[start])
            spread_stds.append(float(np.std(z_frozen)))
            spread_terminal_drifts.append(float(abs(z_frozen[-1])))

            # AR(1) rho
            if len(z_frozen) > 10:
                x = z_frozen[:-1]
                y = z_frozen[1:]
                xm = x - x.mean()
                d = float(xm @ xm)
                if d > 1e-30:
                    rho = float(xm @ (y - y.mean()) / d)
                    rhos.append(rho)

            # Hurst
            H_vals.append(_variogram_H(z_frozen))

            if n_ep < 10:
                sample_episodes.append(z_frozen.tolist())

            n_ep += 1

        if n_ep == 0:
            continue

        beta_drift_std = float(np.std(beta_drifts))
        alpha_drift_std = float(np.std(alpha_drifts))
        pct_beta = beta_drift_std / max(abs(betas_oos.mean()), 0.01) * 100
        rho_med = float(np.median(rhos)) if rhos else 1.0
        H_med = float(np.median(H_vals)) if H_vals else 0.5
        adf_reject_pct = float(sum(1 for r in rhos if r < 0.95) / max(len(rhos), 1) * 100)
        days = K / bars_per_day

        result = {
            "K": K,
            "calendar_days": round(days, 1),
            "n_episodes": n_ep,
            "beta_drift_std": round(beta_drift_std, 6),
            "beta_drift_pct": round(pct_beta, 1),
            "alpha_drift_std": round(alpha_drift_std, 6),
            "spread_std_median": round(float(np.median(spread_stds)), 6),
            "spread_terminal_drift_median": round(float(np.median(spread_terminal_drifts)), 6),
            "ar1_rho_median": round(rho_med, 4),
            "H_variogram_median": round(H_med, 3),
            "adf_reject_pct": round(adf_reject_pct, 1),
            "sample_episodes": sample_episodes[:5],  # keep only 5 for JSON size
        }
        results_per_K.append(result)

        print(f"  K={K:>5} ({days:>5.0f}d): beta_drift={pct_beta:>5.1f}%, "
              f"rho={rho_med:.4f}, H={H_med:.3f}, ADF_reject={adf_reject_pct:.0f}%, "
              f"n_ep={n_ep}")

    summary = {
        "oos_start": oos_start,
        "n_oos_bars": int(n_oos),
        "beta_oos_mean": round(float(betas_oos.mean()), 6),
        "beta_oos_std": round(float(betas_oos.std()), 6),
        "alpha_oos_mean": round(float(alphas_oos.mean()), 6),
        "alpha_oos_std": round(float(alphas_oos.std()), 6),
        "bars_per_day": bars_per_day,
        "results_per_K": results_per_K,
    }
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_frozen_spreads(results: dict, output_dir: str):
    """Plot sample frozen-beta episodes for the first 3 K values."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, min(3, len(results["results_per_K"])),
                             figsize=(15, 4), squeeze=False)
    for idx, r in enumerate(results["results_per_K"][:3]):
        ax = axes[0, idx]
        for ep in r.get("sample_episodes", []):
            ax.plot(ep, alpha=0.4, linewidth=0.5)
        ax.set_title(f"K={r['K']} ({r['calendar_days']:.0f}d)\n"
                     f"drift={r['beta_drift_pct']:.1f}%, "
                     f"rho={r['ar1_rho_median']:.3f}")
        ax.set_xlabel("Bar")
        ax.set_ylabel("Frozen spread (centered)")
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--")

    plt.tight_layout()
    path = os.path.join(output_dir, "frozen_beta_spreads.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _plot_drift_vs_K(results: dict, output_dir: str):
    """Plot beta drift % vs K with 10% threshold."""
    if not HAS_MPL:
        return

    rk = results["results_per_K"]
    Ks = [r["K"] for r in rk]
    drifts = [r["beta_drift_pct"] for r in rk]
    days = [r["calendar_days"] for r in rk]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(days, drifts, "o-", linewidth=2, markersize=6)
    ax.axhline(10, color="r", linewidth=1, linestyle="--", label="10% threshold")
    ax.set_xlabel("Episode length (trading days)")
    ax.set_ylabel("Beta drift std (% of mean beta)")
    ax.set_title("Frozen-beta drift vs episode length")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate K values
    for d, dr, K in zip(days, drifts, Ks):
        ax.annotate(f"K={K}", (d, dr), textcoords="offset points",
                    xytext=(5, 5), fontsize=7)

    plt.tight_layout()
    path = os.path.join(output_dir, "frozen_beta_drift.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _plot_stationarity_vs_K(results: dict, output_dir: str):
    """Plot ADF reject % and AR(1) rho vs K."""
    if not HAS_MPL:
        return

    rk = results["results_per_K"]
    days = [r["calendar_days"] for r in rk]
    adf = [r["adf_reject_pct"] for r in rk]
    rhos = [r["ar1_rho_median"] for r in rk]
    Hs = [r["H_variogram_median"] for r in rk]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))

    ax1.plot(days, adf, "o-", linewidth=2, markersize=6)
    ax1.set_xlabel("Episode length (days)")
    ax1.set_ylabel("ADF reject % (rho < 0.95)")
    ax1.set_title("Stationarity vs episode length")
    ax1.axhline(50, color="r", linewidth=1, linestyle="--", alpha=0.5)
    ax1.grid(True, alpha=0.3)

    ax2.plot(days, rhos, "o-", linewidth=2, markersize=6, color="C1")
    ax2.set_xlabel("Episode length (days)")
    ax2.set_ylabel("Median AR(1) rho")
    ax2.set_title("Persistence vs episode length")
    ax2.grid(True, alpha=0.3)

    ax3.plot(days, Hs, "o-", linewidth=2, markersize=6, color="C2")
    ax3.set_xlabel("Episode length (days)")
    ax3.set_ylabel("Median H (variogram)")
    ax3.set_title("Hurst parameter vs episode length")
    ax3.axhline(0.5, color="r", linewidth=1, linestyle="--", alpha=0.5, label="H=0.5")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "frozen_beta_stationarity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Frozen-beta spread analysis")
    parser.add_argument("--asset-class", default="petroleum",
                        choices=["petroleum", "equities", "crypto"])
    parser.add_argument("--pair-name", default=None)
    parser.add_argument("--freq", default="hourly",
                        help="Bar frequency (hourly, 15min, 30min, 5min)")
    parser.add_argument("--data-dir", default="data/historical_adjusted")
    parser.add_argument("--results-dir", default="results/historical_adjusted")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--oos-start", default=None)
    parser.add_argument("--K-values", default=None,
                        help="Comma-separated K values to test (default: auto)")
    args = parser.parse_args()

    # Load data
    if args.asset_class == "petroleum":
        lp_a, lp_b, dates, cals, oos_default = _load_petroleum(
            args.data_dir, args.results_dir, args.freq)
        bars_per_day = 7.0 if args.freq == "hourly" else 28.0 if args.freq == "15min" else 14.0
    elif args.asset_class == "equities":
        pair = args.pair_name or "V_MA"
        freq = args.freq or "15min"
        lp_a, lp_b, dates, cals, oos_default = _load_equities(
            args.data_dir, args.results_dir, pair, freq)
        bars_per_day = {"5min": 78, "15min": 26, "30min": 13, "hourly": 6.5}.get(freq, 26)
    elif args.asset_class == "crypto":
        pair = args.pair_name or "BTC_ETH"
        lp_a, lp_b, dates, cals, oos_default = _load_crypto(
            args.data_dir, args.results_dir, pair)
        bars_per_day = 288.0  # 5-min bars, 24/7
    else:
        raise ValueError(f"Unknown asset class: {args.asset_class}")

    oos_start = args.oos_start or oos_default

    print(f"Asset: {args.asset_class}, bars: {len(lp_a)}, bars/day: {bars_per_day}")

    # Get alpha/beta per bar
    alphas, betas = _get_alpha_beta_per_bar(lp_a, lp_b, dates, cals, oos_start)

    # K values to test
    if args.K_values:
        K_values = sorted(int(k) for k in args.K_values.split(","))
    else:
        # Auto: test from 1 day to 10 weeks
        K_values = sorted(set(
            int(bars_per_day * d) for d in [1, 2, 3, 5, 7, 10, 14, 19, 25, 36, 50, 71]
            if int(bars_per_day * d) > 0
        ))

    # Run analysis
    print(f"\nFrozen-beta analysis for K in {K_values}:")
    results = analyze_frozen_beta(
        lp_a, lp_b, alphas, betas, dates, oos_start, K_values, bars_per_day,
    )

    # Save
    output_dir = args.output_dir or os.path.join(
        args.results_dir,
        args.pair_name or args.asset_class,
        "frozen_beta",
    )
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, "frozen_beta_analysis.json")
    # Strip sample episodes from JSON (too large)
    results_clean = dict(results)
    for r in results_clean["results_per_K"]:
        r.pop("sample_episodes", None)
    with open(json_path, "w") as f:
        json.dump(results_clean, f, indent=2)
    print(f"\nSaved {json_path}")

    # Plots
    _plot_frozen_spreads(results, output_dir)
    _plot_drift_vs_K(results, output_dir)
    _plot_stationarity_vs_K(results, output_dir)

    # Print recommendation
    print(f"\n{'='*60}")
    print("RECOMMENDATION")
    print(f"{'='*60}")
    for r in results["results_per_K"]:
        if r["beta_drift_pct"] <= 10.0:
            print(f"  Best K with <10% beta drift: K={r['K']} "
                  f"({r['calendar_days']:.0f} days, "
                  f"drift={r['beta_drift_pct']:.1f}%, "
                  f"rho={r['ar1_rho_median']:.3f}, "
                  f"n_episodes={r['n_episodes']})")
    # Find largest K under 10%
    valid = [r for r in results["results_per_K"] if r["beta_drift_pct"] <= 10.0]
    if valid:
        best = max(valid, key=lambda r: r["K"])
        print(f"\n  -> Recommended: K={best['K']} ({best['calendar_days']:.0f} days)")
        print(f"     Beta drift: {best['beta_drift_pct']:.1f}%")
        print(f"     AR(1) rho: {best['ar1_rho_median']:.3f}")
        print(f"     H (variogram): {best['H_variogram_median']:.3f}")
        print(f"     Episodes OOS: {best['n_episodes']}")
    else:
        print("  WARNING: No K satisfies <10% beta drift threshold!")
        print("  Consider using 2D Kalman filter or shorter freeze window.")


if __name__ == "__main__":
    main()
