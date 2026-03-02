#!/usr/bin/env python3
"""
Rolling calibration pipeline for the historical study.

For each calibration day, estimates parameters on a 60-day lookback window:
  - Hurst H: Whittle MLE + signature log_qv cross-check
  - CIR: MLE with variable-Δt on daily RV series
  - ESTAR: concentrated NLLS on day-session hourly spread
  - Hedge ratio: Engle-Granger OLS on 252-day lookback (monthly)

Runs on IS (2015-2017) + OOS (2018-2025) periods.

Usage:
  python scripts/historical_calibrate.py \
      --data-dir data/historical --out-dir results/historical
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from historical_data import (
    estimate_hurst_whittle,
    calibrate_cir_mle,
    calibrate_estar,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
CBOT_DAY_HOURS = list(range(9, 13))
NYMEX_DAY_HOURS = list(range(8, 15))

# log_qv polynomial coefficients (Tier 2, from h_estimator aggregate)
# np.polyval format: [c3, c2, c1, c0]
LOG_QV_COEFFS = np.array([0.000231, 0.001720, -0.078662, 0.233155])


# ---------------------------------------------------------------------------
# Variable-Δt CIR MLE (extends the fixed-dt version in historical_data.py)
# ---------------------------------------------------------------------------
def calibrate_cir_variable_dt(
    rv_values: np.ndarray,
    dt_values: np.ndarray,
) -> dict:
    """CIR MLE with variable time steps between observations.

    Parameters
    ----------
    rv_values : array of daily realized variances (no NaN)
    dt_values : array of elapsed trading days between consecutive observations
                (length = len(rv_values) - 1)

    Returns dict with alpha_cir, theta, xi, V0.
    """
    from scipy.optimize import minimize
    from scipy.stats import ncx2

    V = np.maximum(rv_values, 1e-10)
    n = len(V) - 1
    if n < 5:
        return {"alpha_cir": 3.0, "theta": float(V.mean()),
                "xi": 0.3, "V0": float(V[0])}

    def neg_loglik(params):
        alpha, theta, xi = params
        if alpha <= 0 or theta <= 0 or xi <= 0:
            return 1e10
        if 2 * alpha * theta < xi * xi:
            return 1e10

        ll = 0.0
        for i in range(n):
            dt = dt_values[i]
            exp_adt = math.exp(-alpha * dt)
            c = xi * xi * (1 - exp_adt) / (4 * alpha)
            if c <= 0:
                return 1e10
            df = 4 * alpha * theta / (xi * xi)
            nc = V[i] * exp_adt / c
            if nc < 0:
                return 1e10
            x = V[i + 1] / c
            if x <= 0:
                return 1e10
            lp = ncx2.logpdf(x, df, nc)
            if not np.isfinite(lp):
                return 1e10
            ll += lp - np.log(c)

        return -ll

    V_mean = V.mean()
    V_var = V.var()
    alpha0 = 3.0
    theta0 = V_mean
    xi0 = max(0.1, np.sqrt(2 * alpha0 * max(V_var, 1e-10) / max(V_mean, 1e-10)))

    result = minimize(
        neg_loglik, [alpha0, theta0, xi0],
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )

    alpha, theta, xi = result.x
    return {
        "alpha_cir": float(max(alpha, 0.1)),
        "theta": float(max(theta, 1e-6)),
        "xi": float(max(xi, 0.01)),
        "V0": float(V[0]),
    }


# ---------------------------------------------------------------------------
# H estimation via log_qv
# ---------------------------------------------------------------------------
def estimate_H_log_qv(spread: np.ndarray) -> float:
    """H from quadratic variation via cubic polynomial."""
    qv = np.sum(np.diff(spread) ** 2)
    if qv <= 0:
        return np.nan
    return float(np.clip(np.polyval(LOG_QV_COEFFS, np.log(qv)), 0.05, 0.95))


# ---------------------------------------------------------------------------
# Hedge ratio (Engle-Granger OLS)
# ---------------------------------------------------------------------------
def estimate_hedge_ratio(p1: np.ndarray, p2: np.ndarray):
    """OLS hedge ratio on log prices + cointegration test.

    Regresses log(P1) on log(P2). Returns (beta, coint_pvalue).
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
    from statsmodels.tsa.stattools import coint

    lp1 = np.log(p1)
    lp2 = np.log(p2)

    X = add_constant(lp2)
    model = OLS(lp1, X).fit()
    beta = float(model.params[1])

    _, pval, _ = coint(lp1, lp2)
    return beta, float(pval)


# ---------------------------------------------------------------------------
# Main calibration loop
# ---------------------------------------------------------------------------
def calibrate_pair(
    data_dir: str,
    pair_name: str,
    exchange: str,
    lookback_calib: int = 60,
    lookback_hedge: int = 252,
    hedge_update_freq: int = 21,  # ~monthly
):
    """Run rolling calibration for one pair."""
    name_map = {
        "petroleum": ("HO", "RB"),
    }
    name_a, name_b = name_map[pair_name]

    # Load hourly data
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date

    # Day-session filter
    hours = CBOT_DAY_HOURS if exchange == "CBOT" else NYMEX_DAY_HOURS
    df["is_day"] = df["hour_ct"].dt.hour.isin(hours)

    # Load daily RV
    rv_path = os.path.join(data_dir, pair_name, "daily_rv.csv")
    rv_df = pd.read_csv(rv_path, parse_dates=["trading_date"])
    # Use leg A's RV for CIR (primary leg of the spread)
    rv_col = f"rv_{name_a}"

    # Get unique trading dates from hourly data
    all_dates = sorted(df["date"].unique())
    print(f"  Total trading dates: {len(all_dates)}")
    print(f"  Date range: {all_dates[0]} to {all_dates[-1]}")

    # Current hedge ratio state
    current_beta = None
    last_hedge_update = -999  # force update on first iteration

    calibrations = []
    t_total = time.perf_counter()

    for day_idx in range(lookback_calib, len(all_dates)):
        cal_date = all_dates[day_idx]
        window_dates = all_dates[day_idx - lookback_calib : day_idx]

        # --- Hedge ratio (monthly update) ---
        if day_idx - last_hedge_update >= hedge_update_freq:
            hedge_start = max(0, day_idx - lookback_hedge)
            hedge_dates = all_dates[hedge_start : day_idx]
            hedge_mask = df["date"].isin(hedge_dates) & df["is_day"]
            p1_h = df.loc[hedge_mask, f"close_{name_a}"].values
            p2_h = df.loc[hedge_mask, f"close_{name_b}"].values
            if len(p1_h) > 50:
                current_beta, coint_p = estimate_hedge_ratio(p1_h, p2_h)
                last_hedge_update = day_idx
            else:
                coint_p = 1.0

        if current_beta is None:
            continue

        # --- Extract day-session log-spread for calibration window ---
        win_mask = df["date"].isin(window_dates) & df["is_day"]
        p1 = df.loc[win_mask, f"close_{name_a}"].values
        p2 = df.loc[win_mask, f"close_{name_b}"].values
        spread = np.log(p1) - current_beta * np.log(p2)

        if len(spread) < 50:
            continue

        # --- Hurst estimation ---
        H_whittle = estimate_hurst_whittle(spread)
        H_log_qv = estimate_H_log_qv(spread)

        # --- ESTAR calibration ---
        try:
            kappa0, delta_kappa, gamma, mu = calibrate_estar(spread, dt=1.0)
        except Exception:
            kappa0, delta_kappa, gamma, mu = 5.0, 0.0, 50.0, float(spread.mean())

        # --- CIR calibration (variable-Δt on daily RV) ---
        rv_dates_mask = (
            (rv_df["trading_date"].dt.date >= window_dates[0])
            & (rv_df["trading_date"].dt.date < cal_date)
        )
        rv_window = rv_df.loc[rv_dates_mask].dropna(subset=[rv_col]).copy()

        if len(rv_window) >= 10:
            rv_vals = rv_window[rv_col].values
            # Variable Δt: actual elapsed trading days
            rv_dates_sorted = rv_window["trading_date"].values
            dt_days = np.diff(rv_dates_sorted).astype("timedelta64[D]").astype(float)
            dt_trading = dt_days / 1.0  # already in days, use as-is for CIR
            cir = calibrate_cir_variable_dt(rv_vals, dt_trading)
        else:
            cir = {"alpha_cir": 3.0, "theta": 0.04, "xi": 0.30, "V0": 0.04}

        calibrations.append({
            "date": str(cal_date),
            "day_idx": day_idx,
            "n_bars": len(spread),
            "hedge_ratio": round(current_beta, 6),
            "coint_pvalue": round(coint_p, 6),
            "H_whittle": round(H_whittle, 4) if np.isfinite(H_whittle) else None,
            "H_log_qv": round(H_log_qv, 4) if np.isfinite(H_log_qv) else None,
            "kappa0": round(kappa0, 4),
            "delta_kappa": round(delta_kappa, 4),
            "gamma": round(gamma, 4),
            "mu": round(mu, 6),
            "alpha_cir": round(cir["alpha_cir"], 4),
            "theta_cir": round(cir["theta"], 6),
            "xi_cir": round(cir["xi"], 4),
            "V0_cir": round(cir["V0"], 8),
        })

    elapsed = time.perf_counter() - t_total
    print(f"  Calibrated {len(calibrations)} days in {elapsed:.1f}s "
          f"({elapsed/max(len(calibrations),1)*1000:.1f} ms/day)")

    return calibrations


def main():
    parser = argparse.ArgumentParser(
        description="Rolling calibration for historical study"
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--out-dir", default="results/historical")
    args = parser.parse_args()

    pairs = [
        ("petroleum", "NYMEX"),
    ]

    for pair_name, exchange in pairs:
        print(f"\n{'='*60}")
        print(f"Calibrating: {pair_name} ({exchange})")
        print(f"{'='*60}")

        pair_data_dir = os.path.join(args.data_dir, pair_name)
        if not os.path.exists(os.path.join(pair_data_dir, "hourly.csv")):
            print(f"  SKIP: {pair_data_dir}/hourly.csv not found")
            continue

        calibrations = calibrate_pair(args.data_dir, pair_name, exchange)

        # Save
        pair_out = os.path.join(args.out_dir, pair_name)
        os.makedirs(pair_out, exist_ok=True)
        out_path = os.path.join(pair_out, "calibrations.json")

        output = {
            "pair_name": pair_name,
            "exchange": exchange,
            "lookback_days": 60,
            "hedge_lookback_days": 252,
            "n_calibrations": len(calibrations),
            "calibrations": calibrations,
        }
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"  Saved {out_path}")

        # Summary stats
        if calibrations:
            df = pd.DataFrame(calibrations)
            print(f"\n  Parameter summary (all {len(df)} days):")
            for col in ["H_whittle", "H_log_qv", "kappa0", "delta_kappa",
                         "alpha_cir", "theta_cir", "xi_cir"]:
                vals = df[col].dropna()
                if len(vals) > 0:
                    print(f"    {col:15s}: mean={vals.mean():.4f}  "
                          f"std={vals.std():.4f}  "
                          f"[{vals.quantile(0.05):.4f}, {vals.quantile(0.95):.4f}]")

            # IS/OOS split
            is_mask = df["date"] < "2018-01-01"
            oos_mask = df["date"] >= "2018-01-01"
            print(f"    IS days: {is_mask.sum()}, OOS days: {oos_mask.sum()}")


if __name__ == "__main__":
    main()
