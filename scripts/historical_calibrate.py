#!/usr/bin/env python3
"""
Rolling calibration pipeline for the historical study.

For each calibration day, estimates parameters on a 60-day lookback window:
  - Hurst H: Whittle MLE + log_qv cross-check
  - Mean-reversion κ₀: AR(1) on daily closing spread (exact discrete OU)
  - CIR: method-of-moments on annualised daily RV (5-day smoothed AR(1) for α)
  - Hedge ratio: Engle-Granger OLS on 252-day lookback (monthly update)

All output parameters are in **annualised** units.
ESTAR decomposition (δκ, γ) is not identified from 60-day windows; fixed at defaults.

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
from historical_data import estimate_hurst_whittle

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
CBOT_DAY_HOURS = list(range(9, 13))
NYMEX_DAY_HOURS = list(range(8, 15))
# Hourly bars per day for each exchange (day-session only)
BARS_PER_DAY = {"CBOT": len(CBOT_DAY_HOURS), "NYMEX": len(NYMEX_DAY_HOURS)}

# log_qv polynomial coefficients (Tier 2, from h_estimator aggregate)
# np.polyval format: [c3, c2, c1, c0]
LOG_QV_COEFFS = np.array([0.000231, 0.001720, -0.078662, 0.233155])


# ---------------------------------------------------------------------------
# Variable-Δt CIR MLE (extends the fixed-dt version in historical_data.py)
# ---------------------------------------------------------------------------
def calibrate_cir_moments(
    rv_annual: np.ndarray,
) -> dict:
    """Estimate CIR parameters via method-of-moments on annualised daily RV.

    Uses 5-day smoothed RV for the AR(1) alpha estimate: daily RV is too noisy
    for direct AR(1), but a 5-day rolling average captures the multi-day
    persistence of stochastic volatility (cf. HAR-RV model).

    For CIR:  dV = alpha*(theta - V)dt + xi*sqrt(V)dW
    Moments:
      theta = E[V]
      alpha from AR(1) on 5-day smoothed V (dt = 5/252 per step)
      xi from Var[V] = xi^2 * theta / (2*alpha)

    Returns dict with alpha_cir, theta, xi, V0 (all annualised).
    """
    V = np.maximum(rv_annual, 1e-10)
    n = len(V)
    if n < 10:
        return {"alpha_cir": 3.0, "theta": float(V.mean()),
                "xi": 0.3, "V0": float(V[0])}

    theta = float(V.mean())

    # 5-day rolling (overlapping) average for alpha estimation.
    # Overlapping windows give more data points for a stable AR(1).
    # The step-size between consecutive smoothed values is 1 day.
    smooth_window = 5
    if n >= smooth_window + 2:
        V_smooth = np.convolve(V, np.ones(smooth_window) / smooth_window,
                               mode="valid")
        V_lag = V_smooth[:-1]
        V_lead = V_smooth[1:]
        X = np.column_stack([np.ones(len(V_lag)), V_lag])
        coefs, _, _, _ = np.linalg.lstsq(X, V_lead, rcond=None)
        rho = float(np.clip(coefs[1], 0.01, 0.999))
        # dt between consecutive smoothed values = 1 day
        dt_step = 1.0 / 252.0
        alpha = -math.log(rho) / dt_step
    else:
        alpha = 3.0  # fallback

    # Clamp alpha to [0.5, 30] annualised (half-life between 8 days and 1.4 years)
    alpha = float(np.clip(alpha, 0.5, 30.0))

    # xi from variance: Var[V] = xi^2 * theta / (2*alpha)
    V_var = float(V.var())
    if theta > 0 and alpha > 0:
        xi_sq = 2 * alpha * V_var / theta
        xi = math.sqrt(max(xi_sq, 1e-6))
    else:
        xi = 0.3

    # Enforce Feller: 2*alpha*theta > xi^2  →  xi < sqrt(2*alpha*theta)
    xi_max = math.sqrt(2 * alpha * theta * 0.95)
    xi = min(xi, xi_max)
    xi = max(xi, 0.01)

    return {
        "alpha_cir": round(alpha, 4),
        "theta": round(theta, 6),
        "xi": round(xi, 4),
        "V0": round(float(V[0]), 6),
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
# Exact discrete OU MLE for kappa and mu (robust, works with ~60 observations)
# ---------------------------------------------------------------------------
def estimate_ou_discrete(z_daily: np.ndarray, dt: float = 1.0 / 252):
    """Estimate OU parameters from exact discrete-time AR(1) regression.

    z_{t+1} = mu*(1-rho) + rho*z_t + eps,  rho = exp(-kappa*dt)

    Returns (kappa, mu, sigma_resid).
    """
    z_lag = z_daily[:-1]
    z_lead = z_daily[1:]
    # OLS: z_lead = c + rho * z_lag
    X = np.column_stack([np.ones(len(z_lag)), z_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
    c_hat, rho_hat = coefs

    # Clip rho to (0, 1) for mean-reverting process
    rho_hat = float(np.clip(rho_hat, 1e-6, 1.0 - 1e-6))
    kappa = -math.log(rho_hat) / dt
    mu = c_hat / (1 - rho_hat) if abs(1 - rho_hat) > 1e-10 else float(z_daily.mean())
    sigma_resid = float(np.std(z_lead - c_hat - rho_hat * z_lag))
    return kappa, mu, sigma_resid


def calibrate_estar_discrete(
    z_daily: np.ndarray,
    dt: float = 1.0 / 252,
    kappa_eff: float | None = None,
    mu: float | None = None,
):
    """Calibrate ESTAR via exact discrete formulation.

    Uses the model:
      z_{t+1} = mu + (z_t - mu) * exp(-kappa(z_t) * dt) + noise
    where kappa(z) = kappa0 + dk * (1 - exp(-gamma*(z-mu)^2)).

    Falls back to constant kappa if ESTAR fit doesn't improve over OU.

    Returns (kappa0, delta_kappa, gamma, mu).
    """
    from scipy.optimize import minimize

    if mu is None:
        mu = float(z_daily.mean())
    if kappa_eff is None:
        kappa_eff, mu, _ = estimate_ou_discrete(z_daily, dt)

    z_lag = z_daily[:-1]
    z_lead = z_daily[1:]
    dev = z_lag - mu

    # Baseline: constant kappa (OU) residual variance
    rho_ou = np.exp(-kappa_eff * dt)
    resid_ou = z_lead - mu - rho_ou * dev
    rss_ou = float(np.sum(resid_ou ** 2))

    def estar_rss(params):
        k0, dk, gamma = params
        if k0 <= 0 or dk < 0 or gamma <= 0:
            return 1e10
        kap = k0 + dk * (1 - np.exp(-gamma * dev ** 2))
        rho_arr = np.exp(-kap * dt)
        predicted = mu + rho_arr * dev
        resid = z_lead - predicted
        return float(np.sum(resid ** 2))

    # Multi-start around OU estimate
    best_rss = rss_ou
    best_params = [kappa_eff, 0.0, 50.0]

    for k0_frac in [0.3, 0.5, 0.7, 1.0]:
        for dk0 in [0.0, kappa_eff * 0.5, kappa_eff]:
            for g0 in [10.0, 50.0, 200.0]:
                k0_init = kappa_eff * k0_frac
                try:
                    result = minimize(
                        estar_rss, [k0_init, dk0, g0],
                        method="Nelder-Mead",
                        options={"maxiter": 5000},
                    )
                    if result.fun < best_rss * 0.98:  # require 2% improvement over OU
                        best_rss = result.fun
                        best_params = result.x.tolist()
                except Exception:
                    continue

    k0, dk, gamma = best_params
    return (
        float(max(k0, 0.1)),
        float(max(dk, 0.0)),
        float(max(gamma, 0.1)),
        mu,
    )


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
    """Run rolling calibration for one pair.

    All output parameters are in **annualised** units:
      - kappa0, delta_kappa: annual mean-reversion rates
      - alpha_cir, theta_cir, xi_cir: annual CIR parameters
      - H: dimensionless Hurst exponent
    """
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
    n_bars_per_day = BARS_PER_DAY[exchange]
    # dt between consecutive hourly bars in annualised units
    dt_hourly = 1.0 / (252 * n_bars_per_day)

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
        spread_hourly = np.log(p1) - current_beta * np.log(p2)

        if len(spread_hourly) < 50:
            continue

        # --- Daily closing spread (last bar each day) for ESTAR ---
        win_df = df.loc[win_mask].copy()
        daily_close = win_df.groupby("date").last()
        p1_daily = daily_close[f"close_{name_a}"].values
        p2_daily = daily_close[f"close_{name_b}"].values
        spread_daily = np.log(p1_daily) - current_beta * np.log(p2_daily)

        # --- Hurst estimation (on hourly spread — more data) ---
        H_whittle = estimate_hurst_whittle(spread_hourly)
        H_log_qv = estimate_H_log_qv(spread_hourly)

        # --- Mean-reversion estimation (exact discrete OU on daily closes) ---
        dt_daily = 1.0 / 252
        try:
            kappa_eff, mu_ou, _ = estimate_ou_discrete(spread_daily, dt=dt_daily)
        except Exception:
            kappa_eff, mu_ou = 5.0, float(spread_daily.mean())
        # ESTAR decomposition needs far more data than 60 daily obs;
        # set kappa0 = kappa_eff, delta_kappa = 0 per window.
        # Full-IS ESTAR can be estimated separately for walk-forward.
        kappa0 = kappa_eff
        delta_kappa = 0.0
        gamma = 50.0  # thesis default
        mu = mu_ou

        # --- CIR calibration (variable-Δt on daily RV) ---
        rv_dates_mask = (
            (rv_df["trading_date"].dt.date >= window_dates[0])
            & (rv_df["trading_date"].dt.date < cal_date)
        )
        rv_window = rv_df.loc[rv_dates_mask].dropna(subset=[rv_col]).copy()

        if len(rv_window) >= 10:
            rv_vals = rv_window[rv_col].values
            # Annualise daily RV: V_annual = V_daily * 252
            rv_annual = rv_vals * 252.0
            cir = calibrate_cir_moments(rv_annual)
        else:
            cir = {"alpha_cir": 3.0, "theta": 0.04, "xi": 0.30, "V0": 0.04}

        calibrations.append({
            "date": str(cal_date),
            "day_idx": day_idx,
            "n_bars": len(spread_hourly),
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
