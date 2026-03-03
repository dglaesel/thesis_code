#!/usr/bin/env python3
"""
CIR α estimation experiment — standalone comparison of methods.

Tests multiple approaches to estimating CIR mean-reversion speed α
on the petroleum spread data. Compares:

  A. Leg-A RV (current approach, no H correction)
  B. Spread RV (computed from hourly spread returns)
  C. Spread RV with H-correction (RV_corrected = RV * n^{2H-1})

For each RV source, estimates α via:
  1. Raw moments (current code, 5-day smoothed AR(1))
  2. MLE with upper bound 100  (current code)
  3. MLE with upper bound 2000 (relaxed)
  4. Log-OU + Andrews correction (proposed fix)
  5. Multi-horizon AR on raw RV
  6. Multi-horizon AR on log(RV)
  7. Bayesian MAP with Gamma prior

Outputs: results/historical/cir_experiment.json

Usage:
  python scripts/historical_cir_experiment.py \
      --data-dir data/historical --out-dir results/historical
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from historical_data import estimate_hurst_whittle
from historical_bias_corrections import (
    andrews_median_unbiased_rho,
    calibrate_cir_mle_multistart,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
NYMEX_DAY_HOURS = list(range(8, 15))
BARS_PER_DAY = 7  # NYMEX day session
LOG_QV_COEFFS = np.array([0.000231, 0.001720, -0.078662, 0.233155])


def estimate_H_log_qv(spread: np.ndarray) -> float:
    qv = np.sum(np.diff(spread) ** 2)
    if qv <= 0:
        return np.nan
    return float(np.clip(np.polyval(LOG_QV_COEFFS, np.log(qv)), 0.05, 0.95))


# ---------------------------------------------------------------------------
# Method implementations
# ---------------------------------------------------------------------------

def method_moments(V: np.ndarray, dt: float = 1 / 252) -> dict:
    """Current code: 5-day smoothed AR(1) moments."""
    V = np.maximum(V, 1e-10)
    theta = float(V.mean())
    if len(V) < 12:
        return {"alpha": 3.0, "theta": theta, "xi": 0.3, "method": "moments_fallback"}
    V_smooth = np.convolve(V, np.ones(5) / 5, mode="valid")
    V_lag, V_lead = V_smooth[:-1], V_smooth[1:]
    X = np.column_stack([np.ones(len(V_lag)), V_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, V_lead, rcond=None)
    rho = float(np.clip(coefs[1], 0.01, 0.999))
    alpha = float(np.clip(-math.log(rho) / dt, 0.5, 100.0))
    V_var = float(V.var())
    xi = math.sqrt(max(2 * alpha * V_var / max(theta, 1e-10), 1e-6))
    xi_max = math.sqrt(2 * alpha * theta * 0.95)
    xi = max(min(xi, xi_max), 0.01)
    return {"alpha": round(alpha, 4), "theta": round(theta, 6),
            "xi": round(xi, 4), "method": "moments"}


def method_mle(V: np.ndarray, alpha_ub: float = 100.0) -> dict:
    """CIR MLE (ncx2 transition density)."""
    result = calibrate_cir_mle_multistart(V, n_starts=10)
    # Re-run with custom upper bound if needed
    if alpha_ub != 100.0:
        from scipy.stats import ncx2 as ncx2_dist
        from scipy.optimize import minimize
        V_ = np.maximum(V, 1e-10)
        n = len(V_) - 1
        dt = 1 / 252
        V_mean = float(V_.mean())

        def neg_ll(params):
            a, t, x = params
            if a <= 0 or t <= 0 or x <= 0:
                return 1e10
            ea = math.exp(-a * dt)
            c = x * x * (1 - ea) / (4 * a)
            if c <= 1e-30:
                return 1e10
            df = 4 * a * t / (x * x)
            V_prev, V_next = V_[:-1], V_[1:]
            nc = V_prev * ea / c
            xv = V_next / c
            bad = (nc < 0) | (xv <= 0)
            if bad.any():
                return 1e10
            lps = ncx2_dist.logpdf(xv, df, nc)
            if not np.all(np.isfinite(lps)):
                return 1e10
            fm = 2 * a * t - x * x
            penalty = 100 * fm ** 2 if fm < 0 else 0
            return -(lps.sum() - n * np.log(c)) + penalty

        best_val, best_p = 1e20, None
        for a0 in [1, 5, 20, 100, 500]:
            for x0 in [0.1, 0.5, 2.0]:
                try:
                    res = minimize(neg_ll, [a0, V_mean, x0], method="L-BFGS-B",
                                   bounds=[(0.01, alpha_ub), (1e-6, 10), (0.01, 20)],
                                   options={"maxiter": 2000, "ftol": 1e-10})
                    if res.fun < best_val:
                        best_val, best_p = res.fun, res.x
                except Exception:
                    pass
        if best_p is not None:
            a, t, x = best_p
            feller = 2 * a * t > x * x
            if not feller:
                x = math.sqrt(2 * a * t * 0.95)
                x = max(x, 0.01)
            return {"alpha": round(float(a), 4), "theta": round(float(t), 6),
                    "xi": round(float(x), 4), "loglik": round(float(-best_val), 2),
                    "method": f"mle_ub{int(alpha_ub)}"}
    return {"alpha": result["alpha_cir"], "theta": result["theta"],
            "xi": result["xi"], "loglik": result.get("loglik"),
            "method": f"mle_ub{int(alpha_ub)}"}


def method_log_ou_andrews(V: np.ndarray, dt: float = 1 / 252,
                           n_sim: int = 30000) -> dict:
    """Log-OU + Andrews correction: AR(1) on log(RV), Andrews bias fix."""
    V = np.maximum(V, 1e-10)
    logV = np.log(V)
    n = len(logV)
    if n < 10:
        return {"alpha": 3.0, "theta": float(V.mean()), "xi": 0.3,
                "method": "log_ou_fallback"}

    mu_log = float(logV.mean())
    logV_dm = logV - mu_log
    rho_ols = float(np.sum(logV_dm[:-1] * logV_dm[1:]) / np.sum(logV_dm[:-1] ** 2))
    rho_ols = float(np.clip(rho_ols, -0.999, 0.999))

    rho_corrected = andrews_median_unbiased_rho(rho_ols, n, n_sim=n_sim, seed=42)
    rho_corrected = float(np.clip(rho_corrected, 0.001, 0.9999))

    alpha = -math.log(rho_corrected) / dt
    alpha = float(np.clip(alpha, 0.1, 50.0))

    # Residual variance → xi
    resid = logV_dm[1:] - rho_corrected * logV_dm[:-1]
    sigma_log = float(np.std(resid, ddof=1))
    # For OU on log(V): Var(resid) = xi_log^2 * (1-rho^2)/(2*alpha) ... but simpler:
    # sigma_log^2 = xi_log^2 * dt (approx for small dt)
    xi_log = sigma_log / math.sqrt(dt) if dt > 0 else 0.3

    # Convert log-OU params to CIR-equivalent
    sigma_log_stat = float(np.std(logV, ddof=1))
    theta_cir = math.exp(mu_log + 0.5 * sigma_log_stat ** 2)
    # xi_cir approximation: xi_cir ≈ xi_log * theta_cir (delta method)
    xi_cir = xi_log * math.sqrt(theta_cir)

    # Enforce Feller
    xi_max = math.sqrt(2 * alpha * theta_cir * 0.95)
    xi_cir = max(min(xi_cir, xi_max), 0.01)

    return {
        "alpha": round(alpha, 4),
        "theta": round(theta_cir, 6),
        "xi": round(xi_cir, 4),
        "rho_ols": round(rho_ols, 6),
        "rho_corrected": round(rho_corrected, 6),
        "mu_log": round(mu_log, 4),
        "xi_log": round(xi_log, 4),
        "method": "log_ou_andrews",
    }


def method_multi_horizon(V: np.ndarray, dt: float = 1 / 252,
                          use_log: bool = False) -> dict:
    """Multi-horizon AR(h) on RV or log(RV)."""
    V = np.maximum(V, 1e-10)
    series = np.log(V) if use_log else V
    results = {}
    alphas = []
    for h in [1, 5, 10, 20, 40, 60]:
        if h >= len(series) // 2:
            continue
        rho_h = float(np.corrcoef(series[:-h], series[h:])[0, 1])
        if 0.001 < rho_h < 0.999:
            a_h = -math.log(rho_h) / (h * dt)
            results[f"h{h}"] = {"rho": round(rho_h, 6), "alpha": round(a_h, 4)}
            alphas.append(a_h)
    median_alpha = float(np.median(alphas)) if alphas else float("nan")
    theta = float(V.mean())
    label = "multi_horizon_log" if use_log else "multi_horizon_raw"
    return {"alpha": round(median_alpha, 4), "theta": round(theta, 6),
            "horizons": results, "method": label}


def method_bayesian_map(V: np.ndarray, dt: float = 1 / 252,
                         prior_shape: float = 2.0,
                         prior_rate: float = 0.5) -> dict:
    """Log-OU AR(1) + Gamma prior on alpha (MAP estimate)."""
    V = np.maximum(V, 1e-10)
    logV = np.log(V)
    n = len(logV)
    if n < 10:
        return {"alpha": prior_shape / prior_rate, "theta": float(V.mean()),
                "xi": 0.3, "method": "bayesian_fallback"}

    mu_log = float(logV.mean())
    logV_dm = logV - mu_log

    from scipy.optimize import minimize_scalar

    def neg_posterior(alpha):
        if alpha <= 0:
            return 1e10
        rho = math.exp(-alpha * dt)
        resid = logV_dm[1:] - rho * logV_dm[:-1]
        sigma2 = float(np.mean(resid ** 2))
        if sigma2 <= 0:
            return 1e10
        ll = -0.5 * n * math.log(sigma2) - 0.5 * np.sum(resid ** 2) / sigma2
        # Gamma log-prior: (shape-1)*log(alpha) - rate*alpha
        log_prior = (prior_shape - 1) * math.log(alpha) - prior_rate * alpha
        return -(ll + log_prior)

    res = minimize_scalar(neg_posterior, bounds=(0.1, 50.0), method="bounded")
    alpha = float(res.x)

    rho = math.exp(-alpha * dt)
    resid = logV_dm[1:] - rho * logV_dm[:-1]
    xi_log = float(np.std(resid, ddof=1)) / math.sqrt(dt)

    sigma_log_stat = float(np.std(logV, ddof=1))
    theta_cir = math.exp(mu_log + 0.5 * sigma_log_stat ** 2)
    xi_cir = xi_log * math.sqrt(theta_cir)
    xi_max = math.sqrt(2 * alpha * theta_cir * 0.95)
    xi_cir = max(min(xi_cir, xi_max), 0.01)

    return {
        "alpha": round(alpha, 4), "theta": round(theta_cir, 6),
        "xi": round(xi_cir, 4), "xi_log": round(xi_log, 4),
        "prior": f"Gamma({prior_shape},{prior_rate})",
        "method": "bayesian_map",
    }


# ---------------------------------------------------------------------------
# Spread RV computation
# ---------------------------------------------------------------------------

def compute_spread_rv(df: pd.DataFrame, beta: float,
                      name_a: str = "HO", name_b: str = "RB") -> pd.DataFrame:
    """Compute daily realized variance of the spread from hourly bars.

    Spread = log(P_A) - beta * log(P_B).
    RV_day = sum of squared hourly spread returns.
    """
    work = df.copy()
    work["spread"] = np.log(work[f"close_{name_a}"]) - beta * np.log(work[f"close_{name_b}"])
    work["spread_ret"] = work.groupby("date")["spread"].diff()
    work = work.dropna(subset=["spread_ret"])

    rv = work.groupby("date").agg(
        rv=("spread_ret", lambda x: float((x ** 2).sum())),
        n_bars=("spread_ret", "count"),
    ).reset_index()

    rv.loc[rv["n_bars"] < 3, "rv"] = np.nan
    return rv


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(data_dir: str, out_dir: str, pair_name: str = "petroleum"):
    name_a, name_b = "HO", "RB"

    # Load data
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    rv_path = os.path.join(data_dir, pair_name, "daily_rv.csv")
    print(f"Loading {hourly_path}")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["is_day"] = df["hour_ct"].dt.hour.isin(NYMEX_DAY_HOURS)
    df = df[df["is_day"]].copy()

    rv_df = pd.read_csv(rv_path, parse_dates=["trading_date"])
    rv_col = f"rv_{name_a}"

    print(f"  Hourly bars: {len(df)}")
    print(f"  Trading days (RV): {len(rv_df)}")

    # --- Hedge ratio (full-sample OLS for this experiment) ---
    from statsmodels.tsa.stattools import coint
    lp1 = np.log(df.groupby("date")[f"close_{name_a}"].last().values)
    lp2 = np.log(df.groupby("date")[f"close_{name_b}"].last().values)
    min_len = min(len(lp1), len(lp2))
    lp1, lp2 = lp1[:min_len], lp2[:min_len]
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
    beta = float(OLS(lp1, add_constant(lp2)).fit().params[1])
    print(f"  Hedge ratio (full sample OLS): {beta:.4f}")

    # --- Compute spread RV ---
    print("Computing spread RV from hourly bars...")
    spread_rv_df = compute_spread_rv(df, beta, name_a, name_b)
    print(f"  Spread RV days: {spread_rv_df['rv'].notna().sum()}")

    # --- Estimate H on full IS spread (for H-correction) ---
    is_dates = sorted(d for d in df["date"].unique() if str(d) < "2018-01-01")
    is_mask = df["date"].isin(is_dates[-252:])
    spread_is = np.log(df.loc[is_mask, f"close_{name_a}"].values) - \
                beta * np.log(df.loc[is_mask, f"close_{name_b}"].values)
    H_is = estimate_H_log_qv(spread_is)
    H_whittle = estimate_hurst_whittle(spread_is)
    print(f"  H_log_qv (IS, last 252d): {H_is:.4f}")
    print(f"  H_whittle (IS, last 252d): {H_whittle:.4f}")

    # --- Build RV sources ---
    # Source A: Leg-A daily RV (current approach)
    rv_legA = rv_df.dropna(subset=[rv_col])[rv_col].values * 252.0

    # Source B: Spread daily RV (annualised)
    spread_rv_vals = spread_rv_df.dropna(subset=["rv"])["rv"].values * 252.0

    # Source C: Spread RV with H-correction
    # RV_corrected = RV * n_bars^{2H-1} to remove H-dependent scaling
    n_bars_median = float(spread_rv_df["n_bars"].median())
    h_correction_factor = n_bars_median ** (2 * H_is - 1)
    spread_rv_H_corrected = spread_rv_vals * h_correction_factor

    sources = {
        "A_legA_rv": rv_legA,
        "B_spread_rv": spread_rv_vals,
        "C_spread_rv_H_corrected": spread_rv_H_corrected,
    }

    print(f"\n{'='*70}")
    print(f"RV source summary:")
    for name, V in sources.items():
        print(f"  {name}: n={len(V)}, mean={V.mean():.4f}, "
              f"std={V.std():.4f}, median={np.median(V):.4f}")
    if h_correction_factor != 1.0:
        print(f"  H-correction: H={H_is:.4f}, n_bars={n_bars_median:.0f}, "
              f"factor={h_correction_factor:.4f}")
    print(f"{'='*70}\n")

    # --- Run all methods on each source ---
    # Use rolling 252-day windows (quarterly steps) to get distributions
    window = 252
    step = 63
    results = {}

    for src_name, V_full in sources.items():
        print(f"\n--- Source: {src_name} (n={len(V_full)}) ---")
        src_results = {"full_sample": {}, "rolling": []}

        # Full-sample estimates
        print("  Full sample:")
        for method_name, method_fn in [
            ("moments", lambda V: method_moments(V)),
            ("mle_ub100", lambda V: method_mle(V, alpha_ub=100)),
            ("mle_ub2000", lambda V: method_mle(V, alpha_ub=2000)),
            ("log_ou_andrews", lambda V: method_log_ou_andrews(V)),
            ("multi_horizon_raw", lambda V: method_multi_horizon(V, use_log=False)),
            ("multi_horizon_log", lambda V: method_multi_horizon(V, use_log=True)),
            ("bayesian_map", lambda V: method_bayesian_map(V)),
        ]:
            t0 = time.perf_counter()
            try:
                est = method_fn(V_full)
            except Exception as e:
                est = {"alpha": float("nan"), "error": str(e), "method": method_name}
            elapsed = time.perf_counter() - t0
            est["elapsed_s"] = round(elapsed, 3)
            src_results["full_sample"][method_name] = est
            print(f"    {method_name:25s}: alpha={est.get('alpha', 'N/A'):>8} "
                  f"({elapsed:.2f}s)")

        # Rolling windows (only log_ou_andrews + multi_horizon_log + bayesian)
        print(f"  Rolling {window}d windows (step={step}):")
        rolling_results = []
        for start in range(0, len(V_full) - window, step):
            V_win = V_full[start:start + window]
            win_est = {"start_idx": start, "end_idx": start + window}
            for method_name, method_fn in [
                ("log_ou_andrews", lambda V: method_log_ou_andrews(V, n_sim=10000)),
                ("multi_horizon_log", lambda V: method_multi_horizon(V, use_log=True)),
                ("bayesian_map", lambda V: method_bayesian_map(V)),
                ("moments", lambda V: method_moments(V)),
            ]:
                try:
                    est = method_fn(V_win)
                    win_est[method_name] = est.get("alpha", float("nan"))
                except Exception:
                    win_est[method_name] = float("nan")
            rolling_results.append(win_est)

        src_results["rolling"] = rolling_results

        # Rolling summary
        for method_name in ["log_ou_andrews", "multi_horizon_log", "bayesian_map", "moments"]:
            vals = [r[method_name] for r in rolling_results
                    if np.isfinite(r.get(method_name, float("nan")))]
            if vals:
                arr = np.array(vals)
                print(f"    {method_name:25s}: median={np.median(arr):.2f}, "
                      f"mean={np.mean(arr):.2f}, "
                      f"[p5={np.percentile(arr,5):.2f}, p95={np.percentile(arr,95):.2f}]")

        results[src_name] = src_results

    # --- H-correlation analysis ---
    print(f"\n{'='*70}")
    print("H-correlation analysis (rolling windows)")
    print(f"{'='*70}")

    # Compute rolling H alongside rolling alpha
    all_dates = sorted(df["date"].unique())
    h_alpha_pairs = []
    for start in range(0, len(spread_rv_vals) - window, step):
        V_win = spread_rv_vals[start:start + window]
        # Get corresponding dates for H estimation
        date_start = min(start, len(all_dates) - window - 1)
        win_dates = all_dates[date_start:date_start + window]
        win_mask = df["date"].isin(win_dates)
        spread_win = np.log(df.loc[win_mask, f"close_{name_a}"].values) - \
                     beta * np.log(df.loc[win_mask, f"close_{name_b}"].values)
        H_win = estimate_H_log_qv(spread_win)
        if not np.isfinite(H_win):
            continue

        # Alpha from log-OU
        logV = np.log(np.maximum(V_win, 1e-10))
        if len(logV) < 20:
            continue
        mu_ = logV.mean()
        dm = logV - mu_
        rho_ = float(np.clip(np.sum(dm[:-1] * dm[1:]) / np.sum(dm[:-1] ** 2), 0.001, 0.999))
        alpha_ = -math.log(rho_) / (1 / 252)

        h_alpha_pairs.append({"H": H_win, "alpha_logOU": alpha_, "rho_ols": rho_})

    if h_alpha_pairs:
        H_arr = np.array([p["H"] for p in h_alpha_pairs])
        a_arr = np.array([p["alpha_logOU"] for p in h_alpha_pairs])
        corr = np.corrcoef(H_arr, a_arr)[0, 1]
        print(f"  corr(H, alpha_logOU) on spread RV: {corr:.4f}")
        print(f"  n_windows: {len(h_alpha_pairs)}")

        # Same for H-corrected
        h_alpha_corr = []
        for start in range(0, len(spread_rv_H_corrected) - window, step):
            V_win = spread_rv_H_corrected[start:start + window]
            date_start = min(start, len(all_dates) - window - 1)
            win_dates = all_dates[date_start:date_start + window]
            win_mask = df["date"].isin(win_dates)
            spread_win = np.log(df.loc[win_mask, f"close_{name_a}"].values) - \
                         beta * np.log(df.loc[win_mask, f"close_{name_b}"].values)
            H_win = estimate_H_log_qv(spread_win)
            if not np.isfinite(H_win):
                continue
            logV = np.log(np.maximum(V_win, 1e-10))
            if len(logV) < 20:
                continue
            mu_ = logV.mean()
            dm = logV - mu_
            rho_ = float(np.clip(np.sum(dm[:-1] * dm[1:]) / np.sum(dm[:-1] ** 2), 0.001, 0.999))
            alpha_ = -math.log(rho_) / (1 / 252)
            h_alpha_corr.append({"H": H_win, "alpha_logOU": alpha_})

        if h_alpha_corr:
            H2 = np.array([p["H"] for p in h_alpha_corr])
            a2 = np.array([p["alpha_logOU"] for p in h_alpha_corr])
            corr2 = np.corrcoef(H2, a2)[0, 1]
            print(f"  corr(H, alpha_logOU) on H-corrected spread RV: {corr2:.4f}")

    # --- Save results ---
    output = {
        "pair_name": pair_name,
        "hedge_ratio": round(beta, 6),
        "H_is_log_qv": round(H_is, 4),
        "H_is_whittle": round(H_whittle, 4) if np.isfinite(H_whittle) else None,
        "h_correction_factor": round(h_correction_factor, 6),
        "n_bars_median": int(n_bars_median),
        "rv_sources": {
            name: {"n": len(V), "mean": round(float(V.mean()), 6),
                   "std": round(float(V.std()), 6)}
            for name, V in sources.items()
        },
        "results": {},
    }

    # Clean NaN for JSON
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return obj.item()
        return obj

    output["results"] = clean(results)

    pair_out = os.path.join(out_dir, pair_name)
    os.makedirs(pair_out, exist_ok=True)
    out_path = os.path.join(pair_out, "cir_experiment.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="CIR alpha estimation experiment")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--out-dir", default="results/historical")
    args = parser.parse_args()

    t0 = time.perf_counter()
    run_experiment(args.data_dir, args.out_dir)
    elapsed = time.perf_counter() - t0
    print(f"\nTotal elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
