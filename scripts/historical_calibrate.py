#!/usr/bin/env python3
"""
Rolling calibration pipeline for the historical study.

For each calibration day, estimates parameters on a 60-day lookback window:
  - Hurst H: median of 4 classical estimators (DFA, R/S, variogram, GPH)
  - Mean-reversion κ₀: AR(1) on daily closing spread (exact discrete OU)
  - CIR: method-of-moments on annualised daily RV (5-day smoothed AR(1) for α)
  - Hedge ratio: Engle-Granger OLS on 252-day lookback (monthly update)

All output parameters are in **annualised** units.
ESTAR decomposition (δκ, γ) is not identified from 60-day windows; fixed at defaults.

Runs on IS (2015-2017) + OOS (2018-2025) periods.

H estimator history: this script previously also computed `H_whittle`
(degenerate at 0.99 — local Whittle MLE has near-unit-root bias on the
β-hedged HO/RB log-spread), `H_log_qv` (cubic polynomial mapping calibrated
on synthetic fBM paths), and `H_seg_sig_w100` (segmented level-2 log-
signature). All three were dropped on 2026-04-12 in favor of the four
classical estimators only. The grid construction and lookup both use the
median of {H_dfa, H_rs, H_variogram, H_gph}, so this script's H output
must populate those four fields.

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
from historical_bias_corrections import (
    # Exact MLE estimators (added 2026-04-12, replace MoM/log-OU/Andrews chain)
    calibrate_cir_mle_exact,
    calibrate_ou_mle_exact,
    # Kendall correction kept for short-window diagnostics in the per-day record
    kendall_bias_corrected_rho,
    # Kalman hedge ratio (unchanged)
    kalman_hedge_ratio,
    kalman_update_incremental,
    KalmanCointegrationFilter,
    # ESTAR diagnostic (unchanged)
    determine_nonlinearity,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
CBOT_DAY_HOURS = list(range(9, 13))
NYMEX_DAY_HOURS = list(range(8, 15))
# Hourly bars per day for each exchange (day-session only)
BARS_PER_DAY = {"CBOT": len(CBOT_DAY_HOURS), "NYMEX": len(NYMEX_DAY_HOURS)}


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
# Classical H estimators (pure numpy, from h_estimator_worker.py).
# These four are the canonical Hurst exponent estimators used by both the
# grid construction (historical_grid.py) and the OOS lookup (grid_matching.py).
# All take INCREMENTS (np.diff(spread)) as input — except h_variogram which
# takes levels.
# ---------------------------------------------------------------------------
def h_dfa(x, scales=None):
    """Detrended Fluctuation Analysis on increments -> H."""
    N = len(x)
    y = np.cumsum(x - np.mean(x))
    if scales is None:
        scales = np.unique(np.logspace(
            np.log10(10), np.log10(N // 4), num=20, dtype=int))
        scales = scales[scales >= 4]
    if len(scales) < 3:
        return np.nan
    fluct = np.zeros(len(scales))
    for i, n in enumerate(scales):
        n_seg = N // n
        if n_seg < 1:
            fluct[i] = np.nan
            continue
        rms = []
        for seg in range(n_seg):
            chunk = y[seg * n:(seg + 1) * n]
            t_local = np.arange(n, dtype=np.float64)
            coeffs = np.polyfit(t_local, chunk, 1)
            trend = np.polyval(coeffs, t_local)
            rms.append(np.sqrt(np.mean((chunk - trend)**2)))
        fluct[i] = np.mean(rms)
    valid = ~np.isnan(fluct) & (fluct > 0)
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(scales[valid].astype(float)),
                          np.log(fluct[valid]), 1)
    return float(np.clip(slope, 0.01, 0.99))


def h_rs(x, scales=None):
    """Rescaled Range (R/S) on increments -> H."""
    N = len(x)
    if scales is None:
        scales = np.unique(np.logspace(
            np.log10(10), np.log10(N // 2), num=20, dtype=int))
        scales = scales[scales >= 4]
    if len(scales) < 3:
        return np.nan
    rs_vals = np.zeros(len(scales))
    for i, n in enumerate(scales):
        n_seg = N // n
        if n_seg < 1:
            rs_vals[i] = np.nan
            continue
        rs_list = []
        for seg in range(n_seg):
            chunk = x[seg * n:(seg + 1) * n]
            m = np.mean(chunk)
            Y = np.cumsum(chunk - m)
            R = np.max(Y) - np.min(Y)
            S = np.std(chunk, ddof=1)
            if S > 1e-15:
                rs_list.append(R / S)
        rs_vals[i] = np.mean(rs_list) if rs_list else np.nan
    valid = ~np.isnan(rs_vals) & (rs_vals > 0)
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(scales[valid].astype(float)),
                          np.log(rs_vals[valid]), 1)
    return float(np.clip(slope, 0.01, 0.99))


def h_variogram(x, max_lag=None):
    """Variogram on spread levels -> H.  E[|X_{t+lag}-X_t|^2] ~ lag^{2H}."""
    N = len(x)
    if max_lag is None:
        max_lag = min(N // 4, 100)
    lags = np.unique(np.logspace(0, np.log10(max_lag), num=20, dtype=int))
    lags = lags[lags >= 1]
    vario = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        diffs = x[lag:] - x[:-lag]
        vario[i] = np.mean(diffs**2)
    valid = vario > 0
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(lags[valid].astype(float)),
                          np.log(vario[valid]), 1)
    return float(np.clip(slope / 2.0, 0.01, 0.99))


def h_gph(x, bandwidth=None):
    """Geweke-Porter-Hudak log-periodogram on increments -> H = d + 0.5."""
    N = len(x)
    if bandwidth is None:
        bandwidth = int(N**0.5)
    freqs = 2 * np.pi * np.arange(1, bandwidth + 1) / N
    fft_vals = np.fft.rfft(x - np.mean(x))
    periodogram = (np.abs(fft_vals)**2 / N)[1:bandwidth + 1]
    valid = periodogram > 0
    if valid.sum() < 3:
        return np.nan
    log_I = np.log(periodogram[valid])
    log_freq = np.log(2 * np.sin(freqs[valid] / 2))
    A = np.column_stack([np.ones(valid.sum()), -2 * log_freq])
    beta, _, _, _ = np.linalg.lstsq(A, log_I, rcond=None)
    return float(np.clip(beta[1] + 0.5, 0.01, 0.99))


# ---------------------------------------------------------------------------
# Exact discrete OU MLE for kappa and mu (robust, works with ~60 observations)
# ---------------------------------------------------------------------------
def estimate_ou_discrete(z_daily: np.ndarray, dt: float = 1.0 / 252):
    """Estimate OU parameters from exact discrete-time AR(1) regression.

    z_{t+1} = mu*(1-rho) + rho*z_t + eps,  rho = exp(-kappa*dt)

    Returns (kappa, mu, sigma_resid, rho_hat).
    """
    z_lag = z_daily[:-1]
    z_lead = z_daily[1:]
    # OLS: z_lead = c + rho * z_lag
    X = np.column_stack([np.ones(len(z_lag)), z_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
    c_hat, rho_hat = coefs

    # Clip rho to (0, 1) for mean-reverting process
    rho_raw = float(rho_hat)
    rho_hat = float(np.clip(rho_hat, 1e-6, 1.0 - 1e-6))
    kappa = -math.log(rho_hat) / dt
    mu = c_hat / (1 - rho_hat) if abs(1 - rho_hat) > 1e-10 else float(z_daily.mean())
    sigma_resid = float(np.std(z_lead - c_hat - rho_hat * z_lag))
    return kappa, mu, sigma_resid, rho_raw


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
        kappa_eff, mu, _, _ = estimate_ou_discrete(z_daily, dt)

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
    lookback_kappa: int = 252,
    lookback_cir: int = 252,
    structural_update_freq: int = 63,  # ~quarterly
    use_kalman_hedge: bool = True,
    kalman_delta: float = 1e-4,
    kalman_Ve: float = 1e-3,
    run_estar_tests: bool = True,
):
    """Run rolling calibration for one pair.

    Two-tier architecture:
      - Tier 1 (structural, quarterly, 252-day window): kappa0, CIR alpha
      - Tier 2 (state variables, daily, 60-day window): mu, V0, H, hedge ratio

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
    # Drive CIR from realised variance of the SPREAD when available —
    # this matches the model (CIR drives variance of Z, not of the
    # individual legs). Selection priority:
    #   1. rv_spread_5d (5-day non-overlapping blocks; dt=5/252) —
    #      preferred when daily rv_spread is microstructure-noise
    #      contaminated (rho_1 < 0.85). 5-day aggregation integrates
    #      through intra-week noise.
    #   2. rv_spread (daily; dt=1/252) — correct in spec but noisy on
    #      petroleum 5-min data.
    #   3. rv_{name_a} (legacy single-leg) — model mismatch; only as
    #      fallback for legacy daily_rv.csv files. This is the source of
    #      the alpha_cir = 200 issue diagnosed in
    #      notes/tsrv_failure_analysis.md.
    n_block = int(rv_df["rv_spread_5d"].notna().sum()) if "rv_spread_5d" in rv_df.columns else 0
    if n_block >= 30:
        rv_col = "rv_spread_5d"
        cir_dt = 5.0 / 252.0
        cir_annualization = 252.0 / 5.0  # = 50.4
        print(f"  RV column for CIR: rv_spread_5d (5-day blocks, n_blocks={n_block}, "
              f"dt=5/252, annualisation={cir_annualization:.2f})")
    elif "rv_spread" in rv_df.columns:
        rv_col = "rv_spread"
        cir_dt = 1.0 / 252.0
        cir_annualization = 252.0
        print(f"  RV column for CIR: rv_spread (daily; correct — drives spread variance)")
    else:
        rv_col = f"rv_{name_a}"
        cir_dt = 1.0 / 252.0
        cir_annualization = 252.0
        print(f"  RV column for CIR: {rv_col} (LEGACY single-leg fallback — "
              f"rebuild daily_rv.csv via recompute_daily_rv_spread.py to fix alpha_cir)")

    # Get unique trading dates from hourly data
    all_dates = sorted(df["date"].unique())
    print(f"  Total trading dates: {len(all_dates)}")
    print(f"  Date range: {all_dates[0]} to {all_dates[-1]}")

    # -----------------------------------------------------------------------
    # Pre-loop initialisation
    # -----------------------------------------------------------------------

    # Hedge ratio state (Engle-Granger for validation, Kalman for spread)
    current_beta = None
    last_hedge_update = -999  # force update on first iteration

    # Kalman filter state (2D: [alpha, beta])
    kalman_filter: KalmanCointegrationFilter | None = None
    kalman_beta = None
    kalman_P = None
    kalman_initialised = False

    # Structural state (Tier 1: kappa0, CIR alpha — updated quarterly)
    current_kappa0_structural = None
    current_rho_corrected = None
    current_cir_structural = None
    last_structural_update = -999

    # ESTAR diagnostics (run once on full IS daily spread)
    estar_diagnostics = None
    if run_estar_tests:
        # Build full IS daily spread for ESTAR diagnostics
        # Use first 252 days as a reasonable initial window
        is_end = min(lookback_kappa + 252 * 3, len(all_dates))
        is_dates = all_dates[lookback_calib:is_end]
        if len(is_dates) > 100:
            is_mask = df["date"].isin(is_dates) & df["is_day"]
            is_close = df.loc[is_mask].groupby("date").last()
            if len(is_close) > 50:
                p1_is = is_close[f"close_{name_a}"].values
                p2_is = is_close[f"close_{name_b}"].values
                # Use a rough hedge ratio for diagnostics
                from statsmodels.regression.linear_model import OLS as _OLS
                from statsmodels.tools import add_constant as _add_c
                _X = _add_c(np.log(p2_is))
                _model = _OLS(np.log(p1_is), _X).fit()
                _beta_is = float(_model.params[1])
                spread_is_daily = np.log(p1_is) - _beta_is * np.log(p2_is)
                try:
                    estar_diagnostics = determine_nonlinearity(spread_is_daily)
                    print(f"  ESTAR diagnostics: {estar_diagnostics['recommendation']}")
                except Exception as e:
                    print(f"  ESTAR diagnostics failed: {e}")

    calibrations = []
    t_total = time.perf_counter()

    for day_idx in range(lookback_calib, len(all_dates)):
        cal_date = all_dates[day_idx]
        window_dates = all_dates[day_idx - lookback_calib : day_idx]

        # --- Hedge ratio: Engle-Granger (monthly, for validation) ---
        if day_idx - last_hedge_update >= hedge_update_freq:
            hedge_start = max(0, day_idx - lookback_hedge)
            hedge_dates = all_dates[hedge_start : day_idx]
            hedge_mask = df["date"].isin(hedge_dates) & df["is_day"]
            p1_h = df.loc[hedge_mask, f"close_{name_a}"].values
            p2_h = df.loc[hedge_mask, f"close_{name_b}"].values
            if len(p1_h) > 50:
                eg_beta, coint_p = estimate_hedge_ratio(p1_h, p2_h)
                last_hedge_update = day_idx

                # Initialise 2D Kalman if needed
                if use_kalman_hedge and not kalman_initialised:
                    lp1_init = np.log(p1_h)
                    lp2_init = np.log(p2_h)
                    kalman_filter = KalmanCointegrationFilter(
                        delta_alpha=kalman_delta * 0.1,  # alpha tracks 10x slower
                        delta_beta=kalman_delta,
                        Ve=kalman_Ve,
                    )
                    kalman_filter.fit_batch(lp1_init, lp2_init)
                    kalman_beta = kalman_filter.beta
                    kalman_P = float(kalman_filter._P[1, 1])  # beta variance
                    kalman_initialised = True

                if not use_kalman_hedge:
                    current_beta = eg_beta
                else:
                    current_beta = kalman_beta if kalman_initialised else eg_beta
            else:
                coint_p = 1.0

        if current_beta is None:
            continue

        # --- Kalman hedge ratio: incremental update (Area 3b — 2D) ---
        if use_kalman_hedge and kalman_initialised:
            # Update 2D Kalman with today's day-session bars
            today_mask = (df["date"] == cal_date) & df["is_day"]
            today_bars = df.loc[today_mask]
            for _, bar in today_bars.iterrows():
                lp1_bar = math.log(bar[f"close_{name_a}"])
                lp2_bar = math.log(bar[f"close_{name_b}"])
                kalman_filter.update(lp1_bar, lp2_bar)
            kalman_beta = kalman_filter.beta
            kalman_P = float(kalman_filter._P[1, 1])
            current_beta = kalman_beta

        # Safety-net economic bounds on hedge ratio (wide — should never bind
        # with 2D Kalman since alpha absorbs level shifts and stabilises beta)
        beta_unclamped = current_beta
        current_beta = float(np.clip(current_beta, 0.1, 3.0))

        # Extract Kalman alpha (intercept); 0 if using 1D Kalman or EG
        kalman_alpha = kalman_filter.alpha if kalman_filter is not None else 0.0

        # --- Structural updates: kappa0 + CIR (quarterly, 252-day) ---
        if day_idx - last_structural_update >= structural_update_freq:
            struct_start = max(0, day_idx - lookback_kappa)
            struct_dates = all_dates[struct_start : day_idx]

            if len(struct_dates) >= 60:
                # Extract daily spread for structural kappa0
                struct_mask = df["date"].isin(struct_dates) & df["is_day"]
                struct_close = df.loc[struct_mask].groupby("date").last()
                p1_s = struct_close[f"close_{name_a}"].values
                p2_s = struct_close[f"close_{name_b}"].values
                spread_struct = np.log(p1_s) - kalman_alpha - current_beta * np.log(p2_s)

                # ----- Spread mean-reversion via exact OU MLE -----
                # Replaces the previous AR(1) OLS + Andrews median-unbiased
                # chain with the closed-form Gaussian transition density MLE
                # in historical_bias_corrections.calibrate_ou_mle_exact.
                # NOTE: Andrews bias correction is no longer applied (the
                # user explicitly chose to replace it 2026-04-12). If the
                # OU MLE turns out to be biased high in practice, the option
                # is to wrap a_hat with andrews_median_unbiased_rho before
                # the kappa map.
                if len(spread_struct) >= 30:
                    try:
                        ou_mle = calibrate_ou_mle_exact(spread_struct, dt=1.0 / 252)
                        current_kappa0_structural = min(ou_mle["kappa"], 87.3)
                        # cap: half-life >= 2 trading days
                        current_rho_corrected = ou_mle["a_hat"]
                    except Exception:
                        pass

                # ----- CIR variance process via exact MLE -----
                # Replaces calibrate_cir_log_ou (multi-horizon AR on log RV)
                # with the closed-form noncentral chi-squared transition
                # density MLE in historical_bias_corrections.calibrate_cir_mle_exact.
                cir_start = max(0, day_idx - lookback_cir)
                cir_dates = all_dates[cir_start : day_idx]
                rv_dates_mask_s = (
                    (rv_df["trading_date"].dt.date >= cir_dates[0])
                    & (rv_df["trading_date"].dt.date < cal_date)
                )
                rv_struct = rv_df.loc[rv_dates_mask_s].dropna(subset=[rv_col])

                # Block RV columns are sparse (1 obs every block_size days),
                # so the structural-window threshold is relaxed accordingly.
                min_rv_struct = 20 if rv_col.startswith("rv_spread_") else 30
                if len(rv_struct) >= min_rv_struct:
                    rv_annual_s = rv_struct[rv_col].values * cir_annualization
                    try:
                        cir_mle = calibrate_cir_mle_exact(rv_annual_s, dt=cir_dt)
                        current_cir_structural = {
                            **cir_mle,
                            "alpha_cir_uncorrected": cir_mle["alpha_cir"],
                        }
                    except Exception:
                        pass

                last_structural_update = day_idx

        # --- Extract day-session log-spread for calibration window ---
        win_mask = df["date"].isin(window_dates) & df["is_day"]
        p1 = df.loc[win_mask, f"close_{name_a}"].values
        p2 = df.loc[win_mask, f"close_{name_b}"].values
        spread_hourly = np.log(p1) - kalman_alpha - current_beta * np.log(p2)

        # --- Daily closing spread (last bar each day) for state variables ---
        win_df = df.loc[win_mask].copy()
        daily_close = win_df.groupby("date").last()
        p1_daily = daily_close[f"close_{name_a}"].values
        p2_daily = daily_close[f"close_{name_b}"].values
        spread_daily = np.log(p1_daily) - kalman_alpha - current_beta * np.log(p2_daily)

        if len(spread_daily) < 10:
            continue

        # --- Hurst estimation: 4 classical estimators (DFA, R/S, variogram, GPH) ---
        # On hourly spread when available (more data points), else daily fallback.
        # Increments (dZ) for DFA, R/S, GPH; levels (spread) for variogram.
        if len(spread_hourly) >= 50:
            dZ = np.diff(spread_hourly)
            H_dfa_val = h_dfa(dZ)
            H_rs_val = h_rs(dZ)
            H_vario_val = h_variogram(spread_hourly)
            H_gph_val = h_gph(dZ)
        else:
            dZ = np.diff(spread_daily)
            H_dfa_val = h_dfa(dZ)
            H_rs_val = h_rs(dZ)
            H_vario_val = h_variogram(spread_daily)
            H_gph_val = h_gph(dZ)

        # --- Mean-reversion (Tier 2: short-window for mu, state) ---
        dt_daily = 1.0 / 252
        try:
            kappa_eff, mu_ou, _, rho_ols = estimate_ou_discrete(
                spread_daily, dt=dt_daily
            )
        except Exception:
            kappa_eff, mu_ou, rho_ols = 5.0, float(spread_daily.mean()), 0.98

        # Use structural kappa0 if available, else fall back to short-window.
        # Structural kappa0 now comes from exact OU MLE (replaces Andrews chain).
        kappa0 = current_kappa0_structural if current_kappa0_structural is not None else kappa_eff
        kappa0_uncorrected = kappa_eff
        kappa0_method = "ou_mle_exact" if current_kappa0_structural is not None else "short_window"

        delta_kappa = 0.0
        gamma = 50.0  # thesis default
        mu = mu_ou

        # --- CIR calibration (Tier 2: short-window moments for theta, V0) ---
        rv_dates_mask = (
            (rv_df["trading_date"].dt.date >= window_dates[0])
            & (rv_df["trading_date"].dt.date < cal_date)
        )
        rv_window = rv_df.loc[rv_dates_mask].dropna(subset=[rv_col]).copy()

        min_rv_window = 6 if rv_col.startswith("rv_spread_") else 10
        if len(rv_window) >= min_rv_window:
            rv_vals = rv_window[rv_col].values
            rv_annual = rv_vals * cir_annualization
            cir = calibrate_cir_moments(rv_annual)
        else:
            cir = {"alpha_cir": 3.0, "theta": 0.04, "xi": 0.30, "V0": 0.04}

        # Use structural CIR alpha if available
        alpha_cir_out = cir["alpha_cir"]
        alpha_cir_uncorrected = cir["alpha_cir"]
        alpha_cir_method = "short_window_moments"
        cir_loglik = None
        feller_satisfied = True

        if current_cir_structural is not None:
            alpha_cir_out = current_cir_structural["alpha_cir"]
            alpha_cir_uncorrected = current_cir_structural.get(
                "alpha_cir_uncorrected", alpha_cir_out
            )
            alpha_cir_method = "cir_mle_exact"
            cir_loglik = current_cir_structural.get("log_likelihood")
            feller_satisfied = current_cir_structural.get("feller_satisfied", True)

        # Kendall correction on the short-window rho (for diagnostics)
        rho_kendall = kendall_bias_corrected_rho(rho_ols, len(spread_daily))

        # --- Build output record ---
        record = {
            "date": str(cal_date),
            "day_idx": day_idx,
            "n_bars": len(spread_hourly),
            # Hedge ratio
            "hedge_ratio": round(current_beta, 6),
            "hedge_ratio_unclamped": round(beta_unclamped, 6),
            "coint_pvalue": round(coint_p, 6),
            "hedge_ratio_method": "kalman_2d" if use_kalman_hedge and kalman_initialised else "engle_granger",
            "hedge_ratio_uncertainty": round(kalman_P, 8) if kalman_P is not None else None,
            "alpha_kalman": round(kalman_alpha, 6),
            "alpha_uncertainty": round(float(kalman_filter._P[0, 0]), 8) if kalman_filter is not None else None,
            # Hurst (4 classical estimators only — Whittle/log_qv/seg_sig dropped 2026-04-12)
            "H_dfa":       round(H_dfa_val, 4) if np.isfinite(H_dfa_val) else None,
            "H_rs":        round(H_rs_val, 4) if np.isfinite(H_rs_val) else None,
            "H_variogram": round(H_vario_val, 4) if np.isfinite(H_vario_val) else None,
            "H_gph":       round(H_gph_val, 4) if np.isfinite(H_gph_val) else None,
            # Kappa (backward compatible + new structural fields)
            "kappa0": round(kappa0, 4),
            "kappa0_structural": round(kappa0, 4) if kappa0_method == "ou_mle_exact" else None,
            "kappa0_uncorrected": round(kappa0_uncorrected, 4),
            "kappa0_method": kappa0_method,
            "rho_ols": round(rho_ols, 6),
            "rho_corrected": round(current_rho_corrected, 6) if current_rho_corrected is not None else None,
            "delta_kappa": round(delta_kappa, 4),
            "gamma": round(gamma, 4),
            "mu": round(mu, 6),
            # CIR — structural exact MLE values when available, else short-window MoM.
            # The exact CIR MLE produces (alpha, theta, xi) jointly, so all three
            # come from the same fit (unlike the legacy log_ou_h20 scheme which
            # mixed structural alpha with short-window theta/xi).
            "alpha_cir": round(alpha_cir_out, 4),
            "alpha_cir_structural": round(alpha_cir_out, 4) if alpha_cir_method == "cir_mle_exact" else None,
            "alpha_cir_uncorrected": round(alpha_cir_uncorrected, 4),
            "alpha_cir_method": alpha_cir_method,
            "cir_loglik": round(cir_loglik, 2) if cir_loglik is not None else None,
            "feller_satisfied": bool(feller_satisfied),
            "theta_cir": round(
                current_cir_structural["theta"] if current_cir_structural is not None else cir["theta"],
                6,
            ),
            "xi_cir": round(
                current_cir_structural["xi"] if current_cir_structural is not None else cir["xi"],
                4,
            ),
            "V0_cir": round(
                current_cir_structural.get("V0", cir["V0"]) if current_cir_structural is not None else cir["V0"],
                8,
            ),
        }

        calibrations.append(record)

    elapsed = time.perf_counter() - t_total
    print(f"  Calibrated {len(calibrations)} days in {elapsed:.1f}s "
          f"({elapsed/max(len(calibrations),1)*1000:.1f} ms/day)")

    return calibrations, estar_diagnostics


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

        calibrations, estar_diagnostics = calibrate_pair(
            args.data_dir, pair_name, exchange
        )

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
            "calibration_metadata": {
                "tier1_lookback_kappa": 252,
                "tier1_lookback_cir": 252,
                "tier1_update_freq": 63,
                "tier2_lookback": 60,
                "kappa0_method": "ou_mle_exact",
                "alpha_cir_method": "cir_mle_exact",
                "hedge_method": "kalman",
                "h_estimators": ["H_dfa", "H_rs", "H_variogram", "H_gph"],
                "estar_diagnostics": estar_diagnostics,
            },
            "calibrations": calibrations,
        }
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"  Saved {out_path}")

        # Summary stats
        if calibrations:
            cal_df = pd.DataFrame(calibrations)
            print(f"\n  Parameter summary (all {len(cal_df)} days):")
            for col in ["H_dfa", "H_rs", "H_variogram", "H_gph",
                         "kappa0", "kappa0_uncorrected",
                         "alpha_cir", "alpha_cir_uncorrected",
                         "theta_cir", "xi_cir"]:
                vals = cal_df[col].dropna()
                if len(vals) > 0:
                    print(f"    {col:25s}: mean={vals.mean():.4f}  "
                          f"std={vals.std():.4f}  "
                          f"[{vals.quantile(0.05):.4f}, {vals.quantile(0.95):.4f}]")

            # IS/OOS split
            is_mask = cal_df["date"] < "2018-01-01"
            oos_mask = cal_df["date"] >= "2018-01-01"
            print(f"    IS days: {is_mask.sum()}, OOS days: {oos_mask.sum()}")


if __name__ == "__main__":
    main()
