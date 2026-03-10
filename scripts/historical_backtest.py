#!/usr/bin/env python3
"""
Model validation backtest for the historical calibration pipeline (Step 2b).

For selected evaluation dates, simulates the calibrated model forward 5 trading
days (1 week, matching the walk-forward eval windows) and compares against the
actual observed spread.  Produces coverage, RMSE, variance-ratio, and
terminal-percentile diagnostics.

All simulation is numpy-only (no torch) — keeps the pipeline light.

Usage:
  python scripts/historical_backtest.py \
      --data-dir data/historical --results-dir results/historical \
      --n-eval 200 --n-paths 1000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
NYMEX_DAY_HOURS = list(range(8, 15))
FORWARD_DAYS = 5  # 1 trading week (matches walk-forward eval windows)


# ---------------------------------------------------------------------------
# fBm simulation (numpy-only Cholesky)
# ---------------------------------------------------------------------------
def _fbm_covariance_np(H: float, times: np.ndarray) -> np.ndarray:
    """R_H(s, t) = 0.5 * (|s|^{2H} + |t|^{2H} - |t-s|^{2H})."""
    t = times[:, None]
    s = times[None, :]
    two_H = 2.0 * H
    return 0.5 * (np.abs(t) ** two_H + np.abs(s) ** two_H - np.abs(t - s) ** two_H)


def simulate_fbm_cholesky_np(
    H: float, T: float, K: int, M: int, rng: np.random.Generator,
) -> np.ndarray:
    """Simulate M fBm paths via Cholesky.  Returns (M, K+1) with B^H_0 = 0."""
    times = np.linspace(0, T, K + 1)[1:]  # t_1 … t_K
    cov = _fbm_covariance_np(H, times)
    cov += np.eye(K) * 1e-10
    L = np.linalg.cholesky(cov)

    Z = rng.standard_normal((M, K))
    B_H = np.zeros((M, K + 1))
    B_H[:, 1:] = Z @ L.T
    return B_H


# ---------------------------------------------------------------------------
# CIR exact simulation (numpy-only, non-central chi-squared)
# ---------------------------------------------------------------------------
def simulate_cir_exact_np(
    M: int,
    K: int,
    T: float,
    alpha: float,
    theta: float,
    xi: float,
    V0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact CIR via non-central chi-squared.  Returns (M, K+1)."""
    dt = T / K
    V = np.zeros((M, K + 1))
    V[:, 0] = V0

    exp_adt = math.exp(-alpha * dt)
    if xi > 0:
        c_bar = xi * xi * (1.0 - exp_adt) / (4.0 * alpha)
        d_free = 4.0 * alpha * theta / (xi * xi)
    else:
        c_bar = 0.0
        d_free = 0.0

    for k in range(K):
        v_k = V[:, k]
        if xi > 0:
            lam = np.maximum(v_k * exp_adt / c_bar, 0.0)
            V[:, k + 1] = c_bar * rng.noncentral_chisquare(d_free, lam)
        else:
            V[:, k + 1] = theta + (v_k - theta) * exp_adt

    return V


# ---------------------------------------------------------------------------
# Spread Euler scheme (numpy-only)
# ---------------------------------------------------------------------------
def simulate_spread_euler_np(
    B_H: np.ndarray,
    V: np.ndarray,
    Z0: float,
    mu: float,
    kappa0: float,
    delta_kappa: float,
    gamma: float,
    T: float,
    K: int,
) -> np.ndarray:
    """Euler on dZ = -kappa(Z)*(Z - mu)*dt + sqrt(V)*dB^H.  Returns (M, K+1)."""
    dt = T / K
    dB = B_H[:, 1:] - B_H[:, :-1]  # (M, K)
    M = B_H.shape[0]
    Z = np.zeros((M, K + 1))
    Z[:, 0] = Z0

    for k in range(K):
        z_k = Z[:, k]
        dev = z_k - mu
        kap = kappa0 + delta_kappa * (1.0 - np.exp(-gamma * dev ** 2))
        drift = -kap * dev * dt
        sqrt_v = np.sqrt(np.maximum(V[:, k], 0.0))
        Z[:, k + 1] = z_k + drift + sqrt_v * dB[:, k]

    return Z


# ---------------------------------------------------------------------------
# Backtest metrics
# ---------------------------------------------------------------------------
def compute_backtest_metrics(
    Z_sim: np.ndarray, Z_actual: np.ndarray,
) -> dict:
    """Compare simulated paths (M, K+1) against actual spread (K+1,).

    Returns dict with coverage_90, rmse, variance_ratio, terminal_percentile,
    terminal_sim_median, terminal_sim_iqr.
    """
    M, Kp1 = Z_sim.shape
    K = Kp1 - 1

    # Coverage: fraction of days actual lies within [5%, 95%] band
    q05 = np.percentile(Z_sim, 5, axis=0)   # (K+1,)
    q95 = np.percentile(Z_sim, 95, axis=0)  # (K+1,)
    within = (Z_actual >= q05) & (Z_actual <= q95)
    coverage_90 = float(within.mean())

    # RMSE: mean simulated path vs actual
    sim_mean = Z_sim.mean(axis=0)  # (K+1,)
    rmse = float(np.sqrt(np.mean((sim_mean - Z_actual) ** 2)))

    # Variance ratio: var(actual returns) / mean var(simulated returns)
    actual_returns = np.diff(Z_actual)
    sim_returns = np.diff(Z_sim, axis=1)  # (M, K)
    var_actual = float(np.var(actual_returns))
    var_sim_per_path = np.var(sim_returns, axis=1)  # (M,)
    mean_var_sim = float(var_sim_per_path.mean())
    variance_ratio = var_actual / mean_var_sim if mean_var_sim > 0 else np.nan

    # Terminal percentile: rank of actual Z_T in simulated Z_T distribution
    Z_T_sim = Z_sim[:, -1]
    terminal_percentile = float(np.mean(Z_T_sim <= Z_actual[-1]))

    # Terminal simulation stats
    terminal_sim_median = float(np.median(Z_T_sim))
    terminal_sim_iqr = float(np.percentile(Z_T_sim, 75) - np.percentile(Z_T_sim, 25))

    return {
        "coverage_90": round(coverage_90, 4),
        "rmse": round(rmse, 6),
        "variance_ratio": round(variance_ratio, 4),
        "terminal_percentile": round(terminal_percentile, 4),
        "terminal_sim_median": round(terminal_sim_median, 6),
        "terminal_sim_iqr": round(terminal_sim_iqr, 6),
    }


# ---------------------------------------------------------------------------
# Date selection
# ---------------------------------------------------------------------------
def select_eval_dates(
    cal_dates: list,
    all_dates: list,
    n_eval: int = 200,
    forward_days: int = FORWARD_DAYS,
) -> list:
    """Select ~n_eval evenly-spaced dates from eligible calibration dates.

    A date is eligible if at least forward_days trading days remain after it
    in all_dates.
    """
    # Eligible: must have forward_days of subsequent data
    last_eligible_idx = len(all_dates) - forward_days - 1
    if last_eligible_idx < 0:
        return []
    last_eligible = all_dates[last_eligible_idx]
    eligible = [d for d in cal_dates if d <= last_eligible]
    if not eligible:
        return []

    if len(eligible) <= n_eval:
        return eligible

    step = len(eligible) / n_eval
    selected = []
    for i in range(n_eval):
        idx = int(i * step)
        selected.append(eligible[idx])
    return selected


# ---------------------------------------------------------------------------
# Main backtest
# ---------------------------------------------------------------------------
def run_backtest(
    data_dir: str,
    results_dir: str,
    pair_name: str = "petroleum",
    n_eval: int = 200,
    n_paths: int = 1000,
    forward_days: int = FORWARD_DAYS,
    substeps: int = 1,
    base_seed: int = 42,
):
    """Run forward-simulation backtest on calibrated parameters."""
    import pandas as pd

    name_map = {"petroleum": ("HO", "RB")}
    name_a, name_b = name_map[pair_name]

    # Load calibrations
    cal_path = os.path.join(results_dir, pair_name, "calibrations.json")
    with open(cal_path) as f:
        cal_data = json.load(f)
    calibrations = cal_data["calibrations"]
    cal_by_date = {c["date"]: c for c in calibrations}
    cal_dates = sorted(cal_by_date.keys())
    print(f"  Loaded {len(calibrations)} calibration records")

    # Load hourly data
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["is_day"] = df["hour_ct"].dt.hour.isin(NYMEX_DAY_HOURS)

    # Only dates with day-session bars (excludes weekends with overnight-only bars)
    day_df = df.loc[df["is_day"]]
    all_dates = sorted(day_df["date"].unique())
    all_dates_str = [str(d) for d in all_dates]
    date_to_idx = {d: i for i, d in enumerate(all_dates_str)}

    # Only consider calibration dates that appear in the day-session data
    day_date_set = set(all_dates_str)
    cal_dates_valid = [d for d in cal_dates if d in day_date_set]

    # Select evaluation dates
    eval_dates = select_eval_dates(cal_dates_valid, all_dates_str, n_eval, forward_days)
    print(f"  Selected {len(eval_dates)} evaluation dates")
    if not eval_dates:
        print("  WARNING: No eligible evaluation dates found")
        return {"summary": {}, "windows": []}

    # Annualised T for forward_days trading days
    T = forward_days / 252.0
    K_sim = forward_days * substeps  # internal simulation grid

    windows = []
    for wi, eval_date in enumerate(eval_dates):
        cal = cal_by_date[eval_date]
        # Extract parameters
        H = cal.get("H_log_qv") or cal.get("H_whittle")
        if H is None or not np.isfinite(H):
            print(f"    {eval_date}: skip (no valid H)")
            continue
        H = float(np.clip(H, 0.05, 0.95))

        kappa0 = cal["kappa0"]
        delta_kappa = cal["delta_kappa"]
        gamma = cal["gamma"]
        mu = cal["mu"]
        alpha_cir = cal["alpha_cir"]
        theta_cir = cal["theta_cir"]
        xi_cir = cal["xi_cir"]
        hedge_ratio = cal["hedge_ratio"]

        # V0 from calibration
        V0 = cal.get("V0_cir")
        if V0 is None or V0 <= 0:
            V0 = theta_cir  # fallback

        # Enforce Feller on xi_cir
        feller_prod = 2.0 * alpha_cir * theta_cir * 0.95
        if feller_prod > 0:
            xi_cir_safe = min(xi_cir, math.sqrt(feller_prod))
        else:
            xi_cir_safe = xi_cir
        xi_cir_safe = max(xi_cir_safe, 0.01)

        # Get actual forward spread (daily closing, forward_days from eval_date)
        eval_date_idx = date_to_idx[eval_date]
        fwd_dates = all_dates[eval_date_idx : eval_date_idx + forward_days + 1]
        fwd_mask = df["date"].isin(fwd_dates) & df["is_day"]
        fwd_close = df.loc[fwd_mask].groupby("date").last()

        if len(fwd_close) < forward_days + 1:
            print(f"    {eval_date}: skip (only {len(fwd_close)} forward days)")
            continue

        p1_fwd = fwd_close[f"close_{name_a}"].values[: forward_days + 1]
        p2_fwd = fwd_close[f"close_{name_b}"].values[: forward_days + 1]
        Z_actual = np.log(p1_fwd) - hedge_ratio * np.log(p2_fwd)

        Z0 = Z_actual[0]

        # Simulate at fine resolution, downsample to daily
        rng = np.random.default_rng(base_seed + wi)
        B_H = simulate_fbm_cholesky_np(H, T, K_sim, n_paths, rng)
        V = simulate_cir_exact_np(n_paths, K_sim, T, alpha_cir, theta_cir,
                                  xi_cir_safe, V0, rng)
        Z_sim_fine = simulate_spread_euler_np(B_H, V, Z0, mu, kappa0,
                                              delta_kappa, gamma, T, K_sim)

        # Downsample to daily (every substeps-th point)
        daily_idx = np.arange(0, K_sim + 1, substeps)  # [0, sub, 2*sub, ..., K_sim]
        Z_sim = Z_sim_fine[:, daily_idx]  # (M, forward_days+1)

        # Skip if simulation blew up
        if not np.all(np.isfinite(Z_sim)):
            n_bad = np.sum(~np.isfinite(Z_sim))
            print(f"    {eval_date}: skip (non-finite values in {n_bad} cells)")
            continue

        # Metrics
        metrics = compute_backtest_metrics(Z_sim, Z_actual)
        window_record = {
            "eval_date": eval_date,
            "H": round(H, 4),
            "kappa0": round(kappa0, 4),
            "delta_kappa": round(delta_kappa, 4),
            "alpha_cir": round(alpha_cir, 4),
            "theta_cir": round(theta_cir, 6),
            "xi_cir": round(xi_cir, 4),
            "V0": round(V0, 6),
            "mu": round(mu, 6),
            "hedge_ratio": round(hedge_ratio, 6),
            "Z0": round(Z0, 6),
            "Z_actual_T": round(float(Z_actual[-1]), 6),
            **metrics,
        }
        windows.append(window_record)
        print(f"    {eval_date}: cov={metrics['coverage_90']:.2f}  "
              f"rmse={metrics['rmse']:.4f}  "
              f"var_ratio={metrics['variance_ratio']:.2f}  "
              f"term_pctl={metrics['terminal_percentile']:.2f}")

    # Summary (raw + trimmed excluding blow-ups with RMSE > 1.0)
    if windows:
        clean = [w for w in windows if w["rmse"] < 1.0]
        n_blowup = len(windows) - len(clean)
        summary = {
            "n_eval_windows": len(windows),
            "n_blowup": n_blowup,
            "mean_coverage": round(np.mean([w["coverage_90"] for w in windows]), 4),
            "mean_rmse": round(np.mean([w["rmse"] for w in windows]), 6),
            "mean_variance_ratio": round(np.mean([w["variance_ratio"] for w in windows]), 4),
            "mean_terminal_percentile": round(np.mean([w["terminal_percentile"] for w in windows]), 4),
        }
        if clean:
            summary["trimmed_n"] = len(clean)
            summary["trimmed_coverage"] = round(np.mean([w["coverage_90"] for w in clean]), 4)
            summary["trimmed_rmse"] = round(np.mean([w["rmse"] for w in clean]), 6)
            summary["trimmed_variance_ratio_mean"] = round(np.mean([w["variance_ratio"] for w in clean]), 4)
            summary["trimmed_variance_ratio_median"] = round(float(np.median([w["variance_ratio"] for w in clean])), 4)
            summary["trimmed_terminal_percentile"] = round(np.mean([w["terminal_percentile"] for w in clean]), 4)
    else:
        summary = {"n_eval_windows": 0}

    result = {"summary": summary, "windows": windows}

    # Save
    out_path = os.path.join(results_dir, pair_name, "backtest.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Saved {out_path}")
    if windows:
        print(f"  Raw ({len(windows)}): coverage={summary['mean_coverage']:.2f}  "
              f"rmse={summary['mean_rmse']:.4f}  "
              f"var_ratio={summary['mean_variance_ratio']:.2f}  "
              f"term_pctl={summary['mean_terminal_percentile']:.2f}")
        if summary.get("trimmed_n"):
            print(f"  Trimmed ({summary['trimmed_n']}, excl {summary['n_blowup']} blow-ups): "
                  f"coverage={summary['trimmed_coverage']:.2f}  "
                  f"rmse={summary['trimmed_rmse']:.4f}  "
                  f"var_ratio_med={summary['trimmed_variance_ratio_median']:.2f}  "
                  f"term_pctl={summary['trimmed_terminal_percentile']:.2f}")

    return result


# ---------------------------------------------------------------------------
# Additional constants for equity / crypto asset classes
# ---------------------------------------------------------------------------
ET = "America/New_York"
NYSE_DAY_HOURS = list(range(10, 16))  # 10:00-15:59 ET in hour bins


# ---------------------------------------------------------------------------
# 3/2 vol simulation (reciprocal CIR)
# ---------------------------------------------------------------------------
def simulate_32_exact_np(
    M: int, K: int, T: float,
    alpha_32: float, beta_32: float, xi_32: float, V0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """3/2 vol via reciprocal CIR. Y=1/V is CIR, V=1/Y. Returns (M, K+1)."""
    dt = T / K
    alpha_Y = alpha_32
    theta_Y = (beta_32 + xi_32 ** 2) / alpha_32
    xi_Y = xi_32

    Y = np.zeros((M, K + 1))
    Y[:, 0] = 1.0 / max(V0, 1e-12)

    exp_adt = math.exp(-alpha_Y * dt)
    if xi_Y > 0:
        c_bar = xi_Y ** 2 * (1 - exp_adt) / (4 * alpha_Y)
        d_free = 4 * alpha_Y * theta_Y / (xi_Y ** 2)
    else:
        c_bar = 0.0
        d_free = 0.0

    for k in range(K):
        y_k = Y[:, k]
        if xi_Y > 0:
            lam = np.maximum(y_k * exp_adt / c_bar, 1e-12)
            Y[:, k + 1] = c_bar * rng.noncentral_chisquare(d_free, lam)
        else:
            Y[:, k + 1] = theta_Y + (y_k - theta_Y) * exp_adt

    Y = np.maximum(Y, 1e-12)
    V = 1.0 / Y
    return V


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Model validation backtest (historical pipeline Step 2b)"
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--results-dir", default="results/historical")
    parser.add_argument("--n-eval", type=int, default=200)
    parser.add_argument("--n-paths", type=int, default=1000)
    parser.add_argument("--forward-days", type=int, default=FORWARD_DAYS)
    parser.add_argument("--substeps", type=int, default=10,
                        help="Euler sub-steps per trading day")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("Model Validation Backtest")
    print("=" * 60)
    t0 = time.perf_counter()

    run_backtest(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        pair_name="petroleum",
        n_eval=args.n_eval,
        n_paths=args.n_paths,
        forward_days=args.forward_days,
        substeps=args.substeps,
        base_seed=args.seed,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n  Backtest completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
