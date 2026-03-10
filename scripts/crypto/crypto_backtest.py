"""Forward-simulation backtest for crypto pair calibrations.

Mirrors historical_backtest.py: forward-simulate from calibrated params,
compare simulated spread distribution to actual realized spread.

Usage:
    python scripts/crypto/crypto_backtest.py --config config/crypto.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def simulate_fbm_cholesky_np(
    H: float, T: float, K: int, M: int, rng: np.random.Generator,
) -> np.ndarray:
    """fBm via Cholesky decomposition. Returns (M, K+1) with B^H_0 = 0."""
    dt = T / K
    times = np.arange(1, K + 1) * dt
    n = len(times)

    # Covariance matrix R(s,t) = 0.5*(|s|^{2H} + |t|^{2H} - |t-s|^{2H})
    cov = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s, t = times[i], times[j]
            cov[i, j] = 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))

    # Add small regularization
    cov += np.eye(n) * 1e-10
    L = np.linalg.cholesky(cov)

    Z = rng.standard_normal((M, n))
    B = Z @ L.T

    result = np.zeros((M, K + 1))
    result[:, 1:] = B
    return result


def simulate_32_exact_np(
    M: int, K: int, T: float,
    alpha_32: float, beta_32: float, xi_32: float, V0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact 3/2 vol via reciprocal CIR. Returns (M, K+1)."""
    dt = T / K
    # Reciprocal Y = 1/V is CIR with alpha_Y=alpha_32, theta_Y=(beta+xi^2)/alpha, xi_Y=xi
    alpha_Y = alpha_32
    theta_Y = (beta_32 + xi_32 ** 2) / alpha_32
    xi_Y = xi_32

    Y = np.zeros((M, K + 1))
    Y[:, 0] = 1.0 / V0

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
            lam = y_k * exp_adt / c_bar
            Y[:, k + 1] = c_bar * rng.noncentral_chisquare(d_free, np.maximum(lam, 1e-12))
        else:
            Y[:, k + 1] = theta_Y + (y_k - theta_Y) * exp_adt

    Y = np.maximum(Y, 1e-12)
    V = 1.0 / Y
    return V


def simulate_forward_32_np(
    cal_record: dict,
    Z0: float,
    forward_bars: int,
    n_paths: int,
    seed: int,
    T_forward: float | None = None,
) -> np.ndarray:
    """Forward-simulate spread from a single calibration record. Returns (n_paths, forward_bars+1)."""
    rng = np.random.default_rng(seed)

    H = cal_record.get("H", 0.5)
    kappa0 = cal_record.get("kappa0", 5.0) or 5.0
    mu = cal_record.get("mu", 0.0)
    alpha_32 = cal_record.get("alpha_32", 1.0) or 1.0
    beta_32 = cal_record.get("beta_32", 10.0) or 10.0
    xi_32 = cal_record.get("xi_32", 0.10) or 0.10
    # Use V0_current (direct 72-bar RV) rather than V0_32 (CIR-mapped, often inflated)
    # Fix: annualize V0_current to match CIR parameter scale (calibrated on annualized daily RV).
    # V0_current = sum of squared 5-min returns over 72 bars (6h window).
    # Annualization: bars_per_year / V0_window = 105120 / 72 = 1460.
    V0_raw = cal_record.get("V0_current", cal_record.get("V0_32", 0.01)) or 0.01
    V0_ANNUALIZATION = 105120.0 / 72.0  # 1460
    V0_32 = V0_raw * V0_ANNUALIZATION

    if T_forward is None:
        # Default: forward_bars * 5min in years
        T_forward = forward_bars / 105120.0

    K = forward_bars

    # Simulate fBm
    B_H = simulate_fbm_cholesky_np(H, T_forward, K, n_paths, rng)
    dB = np.diff(B_H, axis=1)
    dt = T_forward / K

    # Simulate 3/2 vol
    V = simulate_32_exact_np(n_paths, K, T_forward, alpha_32, beta_32, xi_32, V0_32, rng)

    # Euler spread
    Z = np.zeros((n_paths, K + 1))
    Z[:, 0] = Z0

    for k in range(K):
        z_k = Z[:, k]
        v_k = V[:, k]
        drift = -kappa0 * (z_k - mu) * dt
        sqrt_v = np.sqrt(np.maximum(v_k, 0.0))
        diff = sqrt_v * dB[:, k]
        Z[:, k + 1] = z_k + drift + diff

    return Z


def compute_backtest_metrics(Z_sim: np.ndarray, Z_actual: np.ndarray) -> dict:
    """Compare simulated paths vs actual realized spread.

    Z_sim: (M, K+1) simulated, Z_actual: (K+1,) actual.
    """
    M, K1 = Z_sim.shape
    K = K1 - 1

    # Coverage: fraction of time steps where actual is within 90% band
    lo = np.percentile(Z_sim, 5, axis=0)
    hi = np.percentile(Z_sim, 95, axis=0)
    inside = (Z_actual >= lo) & (Z_actual <= hi)
    coverage_90 = float(np.mean(inside))

    # RMSE of median path vs actual
    median_path = np.median(Z_sim, axis=0)
    rmse = float(np.sqrt(np.mean((median_path - Z_actual) ** 2)))

    # Variance ratio: var(actual returns) / mean var(simulated returns)
    # Matches petroleum convention: >1 means model under-disperses
    actual_returns = np.diff(Z_actual)
    sim_returns = np.diff(Z_sim, axis=1)  # (M, K)
    var_actual = float(np.var(actual_returns))
    var_sim_per_path = np.var(sim_returns, axis=1)  # (M,)
    mean_var_sim = float(var_sim_per_path.mean())
    variance_ratio = var_actual / mean_var_sim if mean_var_sim > 0 else float("nan")

    # Terminal percentile
    terminal_vals = Z_sim[:, -1]
    terminal_actual = Z_actual[-1]
    terminal_percentile = float(np.mean(terminal_vals <= terminal_actual))

    return {
        "coverage_90": round(coverage_90, 4),
        "rmse": round(rmse, 6),
        "variance_ratio": round(variance_ratio, 4),
        "terminal_percentile": round(terminal_percentile, 4),
        "terminal_sim_median": round(float(np.median(terminal_vals)), 6),
        "terminal_sim_iqr": round(float(np.percentile(terminal_vals, 75) - np.percentile(terminal_vals, 25)), 6),
    }


def run_crypto_backtest(
    data_dir: str,
    config: dict,
    n_eval: int = 200,
    n_paths: int = 1000,
    forward_bars: int = 576,
    seed: int = 42,
) -> dict:
    """Run forward-simulation backtest over selected calibration dates."""
    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]

    bars = pd.read_csv(os.path.join(proc_dir, config["data"]["bars_file"]))
    spread = bars["spread"].values
    n_bars = len(spread)

    cal_path = os.path.join(results_dir, config["results"]["calibrations"])
    with open(cal_path) as f:
        calibrations = json.load(f)

    if not calibrations:
        return {"error": "no calibrations"}

    # Select eval dates: evenly spaced, with forward_bars of subsequent data
    eligible = [
        c for c in calibrations
        if c["bar_index"] + forward_bars < n_bars
    ]
    if len(eligible) > n_eval:
        step = len(eligible) // n_eval
        eligible = eligible[::step][:n_eval]

    print(f"  Evaluating {len(eligible)} windows, {n_paths} paths each, {forward_bars} bars forward")

    windows = []
    for i, cal in enumerate(eligible):
        bar_idx = cal["bar_index"]
        Z0 = spread[bar_idx]
        Z_actual = spread[bar_idx:bar_idx + forward_bars + 1]

        if len(Z_actual) < forward_bars + 1:
            continue

        Z_sim = simulate_forward_32_np(cal, Z0, forward_bars, n_paths, seed=seed + i)
        metrics = compute_backtest_metrics(Z_sim, Z_actual)
        metrics["bar_index"] = bar_idx
        metrics["timestamp"] = cal["timestamp"]
        windows.append(metrics)

        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(eligible)} done")

    if not windows:
        return {"error": "no valid windows"}

    # Aggregate
    coverages = [w["coverage_90"] for w in windows]
    rmses = [w["rmse"] for w in windows]
    var_ratios = [w["variance_ratio"] for w in windows if not math.isnan(w["variance_ratio"])]

    summary = {
        "n_eval_windows": len(windows),
        "mean_coverage_90": round(float(np.mean(coverages)), 4),
        "std_coverage_90": round(float(np.std(coverages)), 4),
        "mean_rmse": round(float(np.mean(rmses)), 6),
        "mean_variance_ratio": round(float(np.mean(var_ratios)), 4) if var_ratios else None,
        "median_terminal_percentile": round(float(np.median([w["terminal_percentile"] for w in windows])), 4),
    }

    return {"summary": summary, "windows": windows}


def main():
    parser = argparse.ArgumentParser(description="Crypto forward-simulation backtest")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument("--n-eval", type=int, default=200)
    parser.add_argument("--n-paths", type=int, default=1000)
    parser.add_argument("--forward-bars", type=int, default=576)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    print("Running crypto backtest...")
    result = run_crypto_backtest(
        ".", config,
        n_eval=args.n_eval,
        n_paths=args.n_paths,
        forward_bars=args.forward_bars,
        seed=args.seed,
    )

    if "summary" in result:
        print(f"\n=== Backtest Summary ===")
        for k, v in result["summary"].items():
            print(f"  {k}: {v}")

    out_path = os.path.join(results_dir, config["results"]["backtest"])
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
