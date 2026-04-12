#!/usr/bin/env python3
"""
Rolling calibration pipeline for equity pairs.

Adapted from the petroleum historical_calibrate.py, using the same two-tier
architecture but parameterised for equities:

  Tier 1 (structural, quarterly = every 63 trading days, 252-day lookback):
    - kappa0: exact Ornstein-Uhlenbeck MLE on daily spread (with Andrews
              median-unbiased bias correction on the persistence coefficient)
    - CIR (alpha, theta, xi): exact maximum-likelihood via the noncentral
              chi-squared transition density (Pearson & Sun 1994)

  Tier 2 (state variables, daily update, 60-day lookback):
    - mu: OU mean from short-window AR(1) on daily spread
    - H: median of 4 classical estimators on the intraday spread
         (DFA, R/S, variogram, GPH)
    - V0, theta_cir, xi_cir, alpha_cir: structural CIR MLE values when
         available, else short-window method-of-moments fallback
    - Hedge ratio: Kalman filter (updated incrementally with each daily close)

Key differences from petroleum (historical_calibrate.py):
  1. No hardcoded pair names — pair is a CLI argument (e.g. V_MA)
  2. No exchange-specific day-session filtering — all bars from aligned.csv
     are already RTH (regular trading hours)
  3. No ESTAR diagnostics (skip for equities)
  4. Kalman hedge ratio uses daily closes for init + incremental updates
  5. Intraday H uses aligned.csv at the specified frequency
  6. Cointegration p-value via statsmodels coint on daily log prices

H-estimator history: this script previously also computed H_whittle,
H_log_qv (cubic polynomial mapping calibrated on synthetic fBM), and
H_seg_sig_w100 (segmented level-2 log-signature). All three were dropped
on 2026-04-12 in favour of the four classical estimators only — same
cleanup we applied to historical_calibrate.py. The grid construction
and lookup both use the median of {H_dfa, H_rs, H_variogram, H_gph}.

CIR-estimator history: this script previously used calibrate_cir_log_ou
(multi-horizon AR on log-RV with Kendall bias correction) for the
structural CIR parameters. The empirical equities calibration diagnostic
on 2026-04-12 found xi_cir swings of 7.76× across consecutive structural
updates (0 jumps > 5× would be acceptable; we observed 9). The exact
noncentral-χ² MLE in calibrate_cir_mle_exact replaces it.

Input data (from equities_prepare_data.py / equities_download_yahoo.py):
  {data_dir}/{pair}/daily.csv          — columns: date, close_a, close_b
  {data_dir}/{pair}/daily_rv.csv       — columns: date, rv_a, rv_b, ...
  {data_dir}/{pair}/{freq}/aligned.csv — columns: timestamp, ..., close_a, ..., close_b, ...

Output:
  {out_dir}/{pair}/calibrations.json — same structure as petroleum's

Usage:
  python scripts/equities_calibrate.py --pair V_MA --freq 15min \
      --data-dir data/equities/processed --out-dir results/equities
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
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# (LOG_QV_COEFFS and SEG_SIG_W100_COEFFS dropped 2026-04-12 along with the
# H_log_qv and H_seg_sig estimators they parameterised.)


# ---------------------------------------------------------------------------
# Classical H estimators (pure numpy, from h_estimator_worker.py).
# These four are the canonical Hurst exponent estimators used by both the
# grid construction and the OOS lookup. All take INCREMENTS (np.diff(spread))
# as input — except h_variogram which takes levels.
# ---------------------------------------------------------------------------
def h_dfa(x, scales=None):
    """Detrended Fluctuation Analysis on increments → H."""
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
    """Rescaled Range (R/S) on increments → H."""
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
    """Variogram on spread levels → H.  E[|X_{t+lag}-X_t|^2] ~ lag^{2H}."""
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
    """Geweke-Porter-Hudak log-periodogram on increments → H = d + 0.5."""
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


# ---------------------------------------------------------------------------
# CIR method-of-moments (short-window, for theta and V0)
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

    # Clamp alpha to [0.5, 30] annualised
    alpha = float(np.clip(alpha, 0.5, 30.0))

    # xi from variance: Var[V] = xi^2 * theta / (2*alpha)
    V_var = float(V.var())
    if theta > 0 and alpha > 0:
        xi_sq = 2 * alpha * V_var / theta
        xi = math.sqrt(max(xi_sq, 1e-6))
    else:
        xi = 0.3

    # Enforce Feller: 2*alpha*theta > xi^2  ->  xi < sqrt(2*alpha*theta)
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
# Cointegration test (Engle-Granger)
# ---------------------------------------------------------------------------
def coint_pvalue(lp1: np.ndarray, lp2: np.ndarray) -> float:
    """Cointegration p-value on daily log prices via statsmodels coint."""
    from statsmodels.tsa.stattools import coint
    _, pval, _ = coint(lp1, lp2)
    return float(pval)


# ---------------------------------------------------------------------------
# Main calibration loop
# ---------------------------------------------------------------------------
def calibrate_pair(
    pair_name: str,
    freq: str,
    data_dir: str,
    is_cutoff: str = "2021-01-01",
    lookback_calib: int = 60,
    lookback_hedge: int = 252,
    hedge_update_freq: int = 21,   # ~monthly
    lookback_kappa: int = 252,
    lookback_cir: int = 252,
    structural_update_freq: int = 63,  # ~quarterly
    kalman_delta: float = 1e-4,
    kalman_Ve: float = 1e-3,
):
    """Run rolling calibration for one equity pair.

    Two-tier architecture:
      - Tier 1 (structural, quarterly, 252-day window): kappa0, CIR alpha
      - Tier 2 (state variables, daily, 60-day window): mu, V0, H, hedge ratio

    All output parameters are in **annualised** units:
      - kappa0, delta_kappa: annual mean-reversion rates
      - alpha_cir, theta_cir, xi_cir: annual CIR parameters
      - H: dimensionless Hurst exponent
    """

    # --- Load daily data ---
    daily_path = os.path.join(data_dir, pair_name, "daily.csv")
    daily_df = pd.read_csv(daily_path, parse_dates=["date"])
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"  Loaded daily.csv: {len(daily_df)} rows")

    # --- Load daily RV ---
    rv_path = os.path.join(data_dir, pair_name, "daily_rv.csv")
    has_rv = os.path.exists(rv_path)
    if has_rv:
        rv_df = pd.read_csv(rv_path, parse_dates=["date"])
        rv_df = rv_df.sort_values("date").reset_index(drop=True)
        print(f"  Loaded daily_rv.csv: {len(rv_df)} rows")
    else:
        rv_df = None
        print("  WARNING: daily_rv.csv not found — CIR will use fallback values")

    # --- Load intraday data ---
    intraday_path = os.path.join(data_dir, pair_name, freq, "aligned.csv")
    has_intraday = os.path.exists(intraday_path)
    if has_intraday:
        intraday_df = pd.read_csv(intraday_path)
        intraday_df["timestamp"] = pd.to_datetime(intraday_df["timestamp"], utc=True)
        intraday_df["date"] = intraday_df["timestamp"].dt.date
        print(f"  Loaded {freq}/aligned.csv: {len(intraday_df)} rows")
    else:
        intraday_df = None
        print(f"  WARNING: {freq}/aligned.csv not found — H estimation "
              "will use daily data only")

    # --- Extract trading dates from daily data ---
    all_dates = daily_df["date"].dt.date.values
    unique_dates = sorted(set(all_dates))
    # Build date -> index mapping
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}

    print(f"  Total trading dates: {len(unique_dates)}")
    print(f"  Date range: {unique_dates[0]} to {unique_dates[-1]}")

    # --- Pre-extract daily arrays ---
    daily_close_a = daily_df["close_a"].values
    daily_close_b = daily_df["close_b"].values
    daily_dates = [d.date() if hasattr(d, 'date') else d
                   for d in daily_df["date"].values]
    # Convert numpy datetime64 to python date if needed
    if hasattr(daily_dates[0], 'item'):
        daily_dates = [pd.Timestamp(d).date() for d in daily_df["date"].values]

    # Map daily rows to unique_dates indices for fast slicing
    daily_date_array = np.array([date_to_idx[d] for d in daily_dates])

    # --- Pre-extract RV arrays ---
    if has_rv:
        rv_dates_raw = rv_df["date"].values
        rv_dates = [pd.Timestamp(d).date() for d in rv_dates_raw]
        rv_date_array = np.array([date_to_idx.get(d, -1) for d in rv_dates])
        # Drive CIR from realised variance of the SPREAD when available —
        # see historical_calibrate.py for the rationale. Selection priority:
        #   1. rv_spread_5d (5-day non-overlapping blocks; dt=5/252)
        #   2. rv_spread (daily; dt=1/252)
        #   3. rv_a (legacy single-leg; alpha_cir = 200 source)
        n_block = int(rv_df["rv_spread_5d"].notna().sum()) if "rv_spread_5d" in rv_df.columns else 0
        if n_block >= 30:
            rv_a = rv_df["rv_spread_5d"].values
            cir_dt = 5.0 / 252.0
            cir_annualization = 252.0 / 5.0
            print(f"  RV column for CIR: rv_spread_5d (5-day blocks, n_blocks={n_block}, "
                  f"dt=5/252, annualisation={cir_annualization:.2f})")
        elif "rv_spread" in rv_df.columns:
            rv_a = rv_df["rv_spread"].values
            cir_dt = 1.0 / 252.0
            cir_annualization = 252.0
            print(f"  RV column for CIR: rv_spread (daily; correct — drives spread variance)")
        else:
            rv_a = rv_df["rv_a"].values
            cir_dt = 1.0 / 252.0
            cir_annualization = 252.0
            print(f"  RV column for CIR: rv_a (LEGACY single-leg fallback — "
                  f"rebuild daily_rv.csv via recompute_daily_rv_spread.py to fix alpha_cir)")
        # Name of the column actually selected — used downstream to relax
        # the minimum-observation thresholds when the column is sparse
        # (block-aggregated).
        rv_col_name = (
            "rv_spread_5d" if (n_block >= 30) else
            ("rv_spread" if "rv_spread" in rv_df.columns else "rv_a")
        )
        rv_b = rv_df["rv_b"].values

    # --- Pre-group intraday by date ---
    if has_intraday:
        intraday_dates = intraday_df["date"].values
        intraday_close_a = intraday_df["close_a"].values
        intraday_close_b = intraday_df["close_b"].values
        # Group bar indices by date
        intraday_by_date = {}
        for i, d in enumerate(intraday_dates):
            if d not in intraday_by_date:
                intraday_by_date[d] = []
            intraday_by_date[d].append(i)

    # -----------------------------------------------------------------------
    # Pre-loop initialisation
    # -----------------------------------------------------------------------

    # Hedge ratio state (Kalman)
    current_beta = None
    coint_p = 1.0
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

    calibrations = []
    t_total = time.perf_counter()

    for day_idx in range(lookback_calib, len(unique_dates)):
        cal_date = unique_dates[day_idx]
        window_dates = unique_dates[day_idx - lookback_calib : day_idx]

        # --- Hedge ratio: Kalman (monthly init then incremental daily) ---
        if day_idx - last_hedge_update >= hedge_update_freq:
            hedge_start = max(0, day_idx - lookback_hedge)
            hedge_date_set = set(unique_dates[hedge_start : day_idx])

            # Extract daily closes for hedge window
            hedge_mask = np.array([d in hedge_date_set for d in daily_dates])
            p1_h = daily_close_a[hedge_mask]
            p2_h = daily_close_b[hedge_mask]

            if len(p1_h) > 50:
                lp1_h = np.log(p1_h)
                lp2_h = np.log(p2_h)

                # Cointegration test
                try:
                    coint_p = coint_pvalue(lp1_h, lp2_h)
                except Exception:
                    coint_p = 1.0

                # Initialise 2D Kalman if needed
                if not kalman_initialised:
                    kalman_filter = KalmanCointegrationFilter(
                        delta_alpha=kalman_delta * 0.1,  # alpha tracks 10x slower
                        delta_beta=kalman_delta,
                        Ve=kalman_Ve,
                    )
                    kalman_filter.fit_batch(lp1_h, lp2_h)
                    kalman_beta = kalman_filter.beta
                    kalman_P = float(kalman_filter._P[1, 1])
                    kalman_initialised = True

                current_beta = kalman_beta if kalman_initialised else 1.0
                last_hedge_update = day_idx

        if current_beta is None:
            continue

        # --- Kalman hedge ratio: incremental update with today's daily close (2D) ---
        if kalman_initialised:
            # Find today's daily close
            today_mask = np.array([d == cal_date for d in daily_dates])
            today_indices = np.where(today_mask)[0]
            if len(today_indices) > 0:
                idx_today = today_indices[-1]  # last entry for this date
                lp1_bar = math.log(daily_close_a[idx_today])
                lp2_bar = math.log(daily_close_b[idx_today])
                kalman_filter.update(lp1_bar, lp2_bar)
                kalman_beta = kalman_filter.beta
                kalman_P = float(kalman_filter._P[1, 1])
                current_beta = kalman_beta

        # Extract Kalman alpha (intercept); 0 if using 1D Kalman or not initialised
        kalman_alpha = kalman_filter.alpha if kalman_filter is not None else 0.0

        # --- Structural updates: kappa0 + CIR (quarterly, 252-day) ---
        if day_idx - last_structural_update >= structural_update_freq:
            struct_start = max(0, day_idx - lookback_kappa)
            struct_date_set = set(unique_dates[struct_start : day_idx])

            struct_mask = np.array([d in struct_date_set for d in daily_dates])
            p1_s = daily_close_a[struct_mask]
            p2_s = daily_close_b[struct_mask]

            if len(p1_s) >= 30:
                spread_struct = np.log(p1_s) - kalman_alpha - current_beta * np.log(p2_s)

                # ----- Spread mean-reversion via exact OU MLE -----
                # Replaces the previous AR(1) OLS + Andrews median-unbiased
                # chain. Note: the new MLE has bias_correct=True by default,
                # so the Andrews correction is still applied INTERNALLY to
                # the persistence coefficient before mapping to kappa.
                try:
                    ou_mle = calibrate_ou_mle_exact(spread_struct, dt=1.0 / 252)
                    current_kappa0_structural = min(ou_mle["kappa"], 87.3)
                    # cap: half-life >= 2 trading days
                    current_rho_corrected = ou_mle["a_hat"]
                except Exception:
                    pass

            # ----- CIR variance process via exact MLE -----
            # Replaces calibrate_cir_log_ou (multi-horizon AR on log-RV)
            # with the closed-form noncentral chi-squared transition density
            # MLE in historical_bias_corrections.calibrate_cir_mle_exact.
            if has_rv:
                cir_start = max(0, day_idx - lookback_cir)
                cir_date_set = set(unique_dates[cir_start : day_idx])

                rv_mask = np.array([d in cir_date_set
                                    for d in rv_dates])
                rv_struct = rv_a[rv_mask]
                rv_struct = rv_struct[~np.isnan(rv_struct)]

                # Block RV columns are sparse (1 obs every block_size days),
                # so the structural-window threshold is relaxed accordingly.
                min_rv_struct = 20 if rv_col_name.startswith("rv_spread_") else 30
                if len(rv_struct) >= min_rv_struct:
                    rv_annual_s = rv_struct * cir_annualization
                    try:
                        cir_mle = calibrate_cir_mle_exact(rv_annual_s, dt=cir_dt)
                        current_cir_structural = {
                            **cir_mle,
                            "alpha_cir_uncorrected": cir_mle["alpha_cir"],
                        }
                    except Exception:
                        pass

            last_structural_update = day_idx

        # --- Extract intraday spread for H estimation (60-day window) ---
        # Hurst now uses only the 4 classical estimators (DFA, R/S, variogram,
        # GPH). Whittle, log_qv and seg_sig dropped 2026-04-12.
        H_dfa_val = np.nan
        H_rs_val = np.nan
        H_vario_val = np.nan
        H_gph_val = np.nan
        n_bars = 0

        if has_intraday:
            window_date_set = set(window_dates)
            intraday_indices = []
            for wd in window_dates:
                if wd in intraday_by_date:
                    intraday_indices.extend(intraday_by_date[wd])

            if len(intraday_indices) >= 50:
                intraday_indices = sorted(intraday_indices)
                idx_arr = np.array(intraday_indices)
                p1_intra = intraday_close_a[idx_arr]
                p2_intra = intraday_close_b[idx_arr]
                spread_intraday = np.log(p1_intra) - kalman_alpha - current_beta * np.log(p2_intra)
                n_bars = len(spread_intraday)

                # Classical estimators only (DFA/RS/GPH on increments, variogram on levels)
                dZ = np.diff(spread_intraday)
                H_dfa_val = h_dfa(dZ)
                H_rs_val = h_rs(dZ)
                H_vario_val = h_variogram(spread_intraday)
                H_gph_val = h_gph(dZ)

        # --- Daily closing spread (60-day window) for state variables ---
        window_date_set = set(window_dates)
        daily_win_mask = np.array([d in window_date_set for d in daily_dates])
        p1_daily = daily_close_a[daily_win_mask]
        p2_daily = daily_close_b[daily_win_mask]

        if len(p1_daily) < 10:
            continue

        spread_daily = np.log(p1_daily) - kalman_alpha - current_beta * np.log(p2_daily)

        # If no intraday data, estimate H from daily spread (4 classical only)
        if not has_intraday or n_bars < 50:
            dZ = np.diff(spread_daily)
            H_dfa_val = h_dfa(dZ)
            H_rs_val = h_rs(dZ)
            H_vario_val = h_variogram(spread_daily)
            H_gph_val = h_gph(dZ)
            n_bars = len(spread_daily)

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
        cir = {"alpha_cir": 3.0, "theta": 0.04, "xi": 0.30, "V0": 0.04}

        if has_rv:
            rv_win_mask = np.array([d in window_date_set for d in rv_dates])
            rv_window_vals = rv_a[rv_win_mask]
            rv_window_vals = rv_window_vals[~np.isnan(rv_window_vals)]

            min_rv_window = 6 if rv_col_name.startswith("rv_spread_") else 10
            if len(rv_window_vals) >= min_rv_window:
                rv_annual = rv_window_vals * cir_annualization
                cir = calibrate_cir_moments(rv_annual)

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
            "n_bars": n_bars,
            # Hedge ratio
            "hedge_ratio": round(current_beta, 6),
            "coint_pvalue": round(coint_p, 6),
            "hedge_ratio_method": "kalman_2d" if kalman_initialised else "none",
            "hedge_ratio_uncertainty": round(kalman_P, 8) if kalman_P is not None else None,
            "alpha_kalman": round(kalman_alpha, 6),
            "alpha_uncertainty": round(float(kalman_filter._P[0, 0]), 8) if kalman_filter is not None else None,
            # Hurst (4 classical estimators only — Whittle/log_qv/seg_sig dropped 2026-04-12)
            "H_dfa":       round(H_dfa_val, 4) if np.isfinite(H_dfa_val) else None,
            "H_rs":        round(H_rs_val, 4) if np.isfinite(H_rs_val) else None,
            "H_variogram": round(H_vario_val, 4) if np.isfinite(H_vario_val) else None,
            "H_gph":       round(H_gph_val, 4) if np.isfinite(H_gph_val) else None,
            # Kappa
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

    return calibrations


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Rolling calibration for equity pairs"
    )
    parser.add_argument("--pair", required=True,
                        help="Pair name, e.g. V_MA (must match directory name)")
    parser.add_argument("--freq", default="15min",
                        help="Intraday frequency for H estimation (default: 15min)")
    parser.add_argument("--data-dir", default="data/equities/processed",
                        help="Root directory for processed pair data")
    parser.add_argument("--out-dir", default="results/equities",
                        help="Root directory for calibration output")
    parser.add_argument("--is-cutoff", default="2021-01-01",
                        help="IS/OOS split date (default: 2021-01-01)")
    args = parser.parse_args()

    pair_name = args.pair

    print(f"\n{'='*60}")
    print(f"Calibrating: {pair_name} (freq={args.freq})")
    print(f"{'='*60}")

    # Check required data files
    daily_path = os.path.join(args.data_dir, pair_name, "daily.csv")
    if not os.path.exists(daily_path):
        print(f"  ERROR: {daily_path} not found")
        sys.exit(1)

    calibrations = calibrate_pair(
        pair_name=pair_name,
        freq=args.freq,
        data_dir=args.data_dir,
        is_cutoff=args.is_cutoff,
    )

    # Save — include freq in path so multiple calibrations can coexist
    pair_out = os.path.join(args.out_dir, pair_name, args.freq)
    os.makedirs(pair_out, exist_ok=True)
    out_path = os.path.join(pair_out, "calibrations.json")

    output = {
        "pair_name": pair_name,
        "freq": args.freq,
        "is_cutoff": args.is_cutoff,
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
                     "theta_cir", "xi_cir", "hedge_ratio"]:
            vals = cal_df[col].dropna()
            if len(vals) > 0:
                print(f"    {col:25s}: mean={vals.mean():.4f}  "
                      f"std={vals.std():.4f}  "
                      f"[{vals.quantile(0.05):.4f}, {vals.quantile(0.95):.4f}]")

        # IS/OOS split
        is_mask = cal_df["date"] < args.is_cutoff
        oos_mask = cal_df["date"] >= args.is_cutoff
        print(f"    IS days: {is_mask.sum()}, OOS days: {oos_mask.sum()}")


if __name__ == "__main__":
    main()
