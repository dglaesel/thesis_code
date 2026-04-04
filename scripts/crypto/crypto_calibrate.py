"""Two-tier rolling calibration for crypto perpetual futures (e.g. BTC/ETH).

Uses the SAME calibration methods as the petroleum reference implementation:
  - estimate_ou_discrete() for OU parameter estimation
  - estimate_H_log_qv() for Hurst estimation (calibrated polynomial on log-QV)
  - andrews_median_unbiased_rho() for kappa0 bias correction
  - calibrate_cir_log_ou() for CIR vol parameters (mapped to 3/2 model)
  - KalmanCointegrationFilter (2D) for time-varying alpha + beta hedge ratio

Architecture mirrors historical_calibrate.py:
  - Tier 1 (structural, weekly, 90-day lookback): kappa0 via Andrews median-unbiased;
    3/2 vol params from daily RV via log-OU + Kendall
  - Tier 2 (state, every 6h = 72 bars, 30-day lookback): mu, V0,
    H (7 estimators: Whittle, log-QV, seg-sig, DFA, R/S, variogram, GPH),
    2D Kalman hedge ratio (alpha_kalman + beta on log-price levels)

Usage:
    python scripts/crypto/crypto_calibrate.py --config config/crypto.yaml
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

from scripts.historical_bias_corrections import (
    KalmanCointegrationFilter,
    andrews_median_unbiased_rho,
    calibrate_cir_log_ou,
    kendall_bias_corrected_rho,
)
from scripts.historical_calibrate import (
    estimate_H_log_qv,
    estimate_ou_discrete,
)
from scripts.historical_data import estimate_hurst_whittle
from src.three_halves_vol import calibrate_32_moments, calibrate_32_qmle


def estimate_H_variogram(
    spread_bars: np.ndarray,
    lags: tuple[int, ...] | list[int] = (1, 3, 12, 36, 72, 144),
) -> float:
    """Variogram-based Hurst estimator for 5-min bars (backup).

    Fits log E[|z(t+tau) - z(t)|^2] ~ 2H * log(tau) + const.
    """
    z = np.asarray(spread_bars, dtype=np.float64)
    n = len(z)
    log_lags, log_vars = [], []

    for tau in lags:
        if tau >= n - 1:
            continue
        increments = z[tau:] - z[:-tau]
        var = np.mean(increments ** 2)
        if var > 1e-30:
            log_lags.append(np.log(tau))
            log_vars.append(np.log(var))

    if len(log_lags) < 2:
        return 0.5

    x = np.array(log_lags)
    y = np.array(log_vars)
    x_dm = x - x.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-30:
        return 0.5
    slope = float(x_dm @ (y - y.mean()) / denom)
    return float(np.clip(slope / 2.0, 0.01, 0.99))


# ---------------------------------------------------------------------------
# Segmented level-2 log-signature polynomial coefficients (W=100 segments)
# np.polyval format: [c3, c2, c1, c0]
# ---------------------------------------------------------------------------
SEG_SIG_W100_COEFFS = np.array([0.002104, 0.030056, -0.031219, -0.224082])


# ---------------------------------------------------------------------------
# H estimation via segmented level-2 log-signature (W=100 segments)
# ---------------------------------------------------------------------------
def estimate_H_seg_sig_w100(spread: np.ndarray) -> float:
    """H from segmented level-2 log-signature with W=100 segments.

    Divides the path (t, spread) into W=100 equal segments, computes the
    level-2 log-signature (Levy area) per segment, sums |Levy areas|,
    then applies a cubic polynomial to log(sum) to estimate H.
    """
    try:
        import iisignature
    except ImportError:
        return np.nan

    n = len(spread)
    W = 100
    ws = n // W  # samples per segment
    if ws < 2:
        return np.nan

    t = np.linspace(0, 1, n)
    path = np.column_stack([t, spread])
    s_prep = iisignature.prepare(2, 2)  # dim=2, level=2

    acc = 0.0
    for w_idx in range(W):
        i0 = w_idx * ws
        i1 = min(i0 + ws, n - 1) + 1
        ls = iisignature.logsig(path[i0:i1], s_prep)
        acc += abs(ls[2])  # |Levy area|

    if acc <= 0:
        return np.nan
    return float(np.clip(np.polyval(SEG_SIG_W100_COEFFS, np.log(acc)), 0.05, 0.95))


# ---------------------------------------------------------------------------
# Classical H estimators (pure numpy, from h_estimator_worker.py)
# All take INCREMENTS (np.diff(spread)) as input.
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


def h_variogram_incr(x, max_lag=None):
    """Variogram on increments -> H."""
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


def cir_to_32_params(cir_result: dict, alpha_ceil: float = 30.0) -> dict:
    """Map CIR calibration result to 3/2 model parameters.

    CIR: dV = alpha*(theta - V)dt + xi*sqrt(V)dW
    3/2:  dV = V*(alpha_32 - beta_32*V)dt + xi_32*V^{3/2}dW

    Via reciprocal Y=1/V, the 3/2 model maps to a CIR for Y.
    We use CIR params as a proxy: alpha_32 ~ alpha_cir, theta_equiv ~ theta_cir.
    """
    alpha_cir = min(cir_result.get("alpha_cir", 3.0), alpha_ceil)
    theta_cir = cir_result.get("theta", 0.04)
    xi_cir = cir_result.get("xi", 0.30)
    V0 = cir_result.get("V0", theta_cir)

    # Map: alpha_32 = alpha_cir, beta_32 = alpha_cir/theta_cir, xi_32 = xi_cir/sqrt(theta_cir)
    alpha_32 = alpha_cir
    beta_32 = alpha_cir / theta_cir if theta_cir > 1e-12 else 10.0
    xi_32 = xi_cir / math.sqrt(theta_cir) if theta_cir > 1e-12 else 0.30

    # Fix: Feller post-mapping check.  Require 2*alpha_32*beta_32 > xi_32^2
    # to ensure the reciprocal CIR (Y=1/V) stays strictly positive.
    # If violated, reduce xi_32 to the Feller boundary (with 5% safety margin).
    feller_lhs = 2.0 * alpha_32 * beta_32
    feller_violated = feller_lhs <= xi_32 ** 2
    if feller_violated:
        xi_32 = math.sqrt(0.95 * feller_lhs)  # 5% safety margin below boundary

    return {
        "alpha_32": round(float(alpha_32), 4),
        "beta_32": round(float(beta_32), 4),
        "xi_32": round(float(xi_32), 4),
        "V0_32": round(float(V0), 8),
        "theta_equiv": round(float(theta_cir), 8),
        "method": cir_result.get("method", "cir_log_ou"),
        "feller_satisfied": not feller_violated,
    }


def calibrate_crypto_pair(
    data_dir: str,
    config: dict,
) -> list[dict]:
    """Main calibration loop: iterate 6h windows, produce calibration records.

    Two-tier architecture:
      Tier 1 (structural): weekly cadence, 90-day lookback on daily-aggregated spread
      Tier 2 (state): every 72 bars (6h), 30-day lookback on 5-min bars
    """
    proc_dir = config["data"]["processed_dir"]
    bars_path = os.path.join(proc_dir, config["data"]["bars_file"])
    daily_rv_path = os.path.join(proc_dir, config["data"]["daily_rv_file"])

    bars = pd.read_csv(bars_path)
    daily_rv = pd.read_csv(daily_rv_path)
    daily_rv["date"] = pd.to_datetime(daily_rv["date"]).dt.date

    timestamps = bars["timestamp"].values
    n_bars = len(bars)

    cal_cfg = config["calibration"]
    bars_per_day = config["bars_per_day"]
    dt_bar = config["dt_annual"]
    dt_daily = 1.0 / 365.25
    state_freq = cal_cfg["state_freq_bars"]
    state_lookback_bars = cal_cfg["state_lookback_days"] * bars_per_day
    structural_lookback_days = cal_cfg["structural_lookback_days"]
    structural_freq_bars = cal_cfg["structural_freq_days"] * bars_per_day
    variogram_lags = cal_cfg["variogram_lags"]
    kappa0_floor = cal_cfg["kappa0_floor"]
    kappa0_ceil = cal_cfg.get("kappa0_ceil", 100.0)

    hedge_cfg = config["hedge"]
    kalman_delta = hedge_cfg["kalman_delta"]
    kalman_Ve = hedge_cfg["kalman_Ve"]

    vol_cfg = config["vol_32"]
    qmle_horizon = vol_cfg["qmle_horizon"]
    alpha_ceil = vol_cfg.get("alpha_ceil", 30.0)

    # Initialize 2D Kalman on log-price levels (alpha + beta state)
    lp_a = np.log(bars["close_a"].values.astype(np.float64))
    lp_b = np.log(bars["close_b"].values.astype(np.float64))

    kalman_filter = KalmanCointegrationFilter(
        delta_alpha=kalman_delta * 0.1,  # alpha tracks 10x slower (same as petroleum)
        delta_beta=kalman_delta,
        Ve=kalman_Ve,
    )
    # Batch initialise on first min(2880, n_bars) observations
    init_n = min(hedge_cfg.get("init_window", 2880), n_bars)
    alpha_init, beta_init, _ = kalman_filter.fit_batch(lp_a[:init_n], lp_b[:init_n])
    kalman_alpha = kalman_filter._alpha
    beta_kalman = kalman_filter._beta

    # Run Kalman forward on remaining warm-up bars
    for i in range(init_n, min(state_lookback_bars, n_bars)):
        kalman_filter.update(lp_a[i], lp_b[i])
    kalman_alpha = kalman_filter._alpha
    beta_kalman = kalman_filter._beta

    # Recompute spread using 2D Kalman: Z = log(P1) - alpha - beta*log(P2)
    # We build the full spread array incrementally (alpha/beta evolve via Kalman)
    # For the warm-up portion, use the final warm-up alpha/beta for simplicity
    spread = lp_a - kalman_alpha - beta_kalman * lp_b  # initial approximation
    # (The per-bar spread is refined as Kalman updates below)

    # Tier 1 structural state
    structural_kappa0 = None
    structural_vol_params = None
    last_structural_bar = -structural_freq_bars  # force first update

    calibrations = []
    import time as _time
    _loop_t0 = _time.time()
    _total_iters = (n_bars - state_lookback_bars) // state_freq
    last_kalman_bar = min(state_lookback_bars, n_bars) - 1

    for _iter_i, bar_idx in enumerate(range(state_lookback_bars, n_bars, state_freq)):
        if _iter_i % 200 == 0:
            elapsed = _time.time() - _loop_t0
            print(f"  [{_iter_i}/{_total_iters}] bar={bar_idx}, elapsed={elapsed:.0f}s", flush=True)
        ts = str(timestamps[bar_idx])

        # Update 2D Kalman hedge ratio on log-price levels (only new bars)
        kalman_start = max(last_kalman_bar + 1, bar_idx - state_freq)
        for i in range(kalman_start, bar_idx):
            if i < n_bars:
                kalman_filter.update(lp_a[i], lp_b[i])
        kalman_alpha = kalman_filter._alpha
        beta_kalman = kalman_filter._beta
        last_kalman_bar = bar_idx - 1

        # Recompute spread at current bar using current Kalman state
        spread[bar_idx] = lp_a[bar_idx] - kalman_alpha - beta_kalman * lp_b[bar_idx]

        # --- Tier 1: Structural update (weekly) ---
        if bar_idx - last_structural_bar >= structural_freq_bars:
            start_bar = max(0, bar_idx - structural_lookback_days * bars_per_day)
            lookback_spread = spread[start_bar:bar_idx]

            # Aggregate to daily for kappa0 estimation (same as petroleum)
            daily_n = len(lookback_spread) // bars_per_day
            if daily_n >= 60:
                # Andrews needs >= 60 daily obs to be stable
                daily_spread = np.array([
                    lookback_spread[(i + 1) * bars_per_day - 1]
                    for i in range(daily_n)
                ])
                kappa_raw, mu_raw, sigma_resid_raw, rho_raw = estimate_ou_discrete(
                    daily_spread, dt=dt_daily,
                )
                try:
                    rho_corr = andrews_median_unbiased_rho(rho_raw, len(daily_spread))
                except Exception:
                    rho_corr = kendall_bias_corrected_rho(rho_raw, len(daily_spread))
                rho_corr = float(np.clip(rho_corr, 1e-6, 1.0 - 1e-6))
                structural_kappa0 = -math.log(rho_corr) / dt_daily
                structural_kappa0 = float(np.clip(structural_kappa0, kappa0_floor, kappa0_ceil))
            elif daily_n >= 20:
                # Fallback: Kendall bias correction only (no Andrews bisection)
                daily_spread = np.array([
                    lookback_spread[(i + 1) * bars_per_day - 1]
                    for i in range(daily_n)
                ])
                _, _, _, rho_raw = estimate_ou_discrete(daily_spread, dt=dt_daily)
                rho_corr = kendall_bias_corrected_rho(rho_raw, len(daily_spread))
                rho_corr = float(np.clip(rho_corr, 1e-6, 1.0 - 1e-6))
                structural_kappa0 = -math.log(rho_corr) / dt_daily
                structural_kappa0 = float(np.clip(structural_kappa0, kappa0_floor, kappa0_ceil))
            else:
                if structural_kappa0 is None:
                    structural_kappa0 = 10.0

            # 3/2 vol from daily RV via calibrate_cir_log_ou (same as petroleum)
            bar_ts = pd.Timestamp(timestamps[bar_idx])
            bar_date = bar_ts.date() if hasattr(bar_ts, "date") else None

            if bar_date is not None and len(daily_rv) > 0:
                mask = daily_rv["date"] <= bar_date
                rv_lookback = daily_rv.loc[mask].tail(structural_lookback_days)
                if len(rv_lookback) >= 30:
                    # Annualize daily RV: RV_daily is sum of squared 5-min returns per day
                    # For CIR calibration, we need annualized variance
                    rv_annual = rv_lookback["rv"].values * 365.25
                    cir_result = calibrate_cir_log_ou(
                        rv_annual, dt=dt_daily, horizon=qmle_horizon,
                    )
                    structural_vol_params = cir_to_32_params(cir_result, alpha_ceil=alpha_ceil)
                else:
                    if structural_vol_params is None:
                        structural_vol_params = {
                            "alpha_32": 1.0, "beta_32": 10.0, "xi_32": 0.10,
                            "V0_32": 0.01, "method": "default",
                        }

            last_structural_bar = bar_idx

        # --- Tier 2: State update (every 6h) ---
        start_state = max(0, bar_idx - state_lookback_bars)
        state_spread = spread[start_state:bar_idx]

        # OU on daily-aggregated state spread for mu
        state_daily_n = len(state_spread) // bars_per_day
        if state_daily_n >= 10:
            state_daily = np.array([
                state_spread[(i + 1) * bars_per_day - 1]
                for i in range(state_daily_n)
            ])
            _, mu, sigma_resid, rho_ols = estimate_ou_discrete(state_daily, dt=dt_daily)
        else:
            mu = float(np.mean(state_spread))
            sigma_resid = float(np.std(np.diff(state_spread))) if len(state_spread) > 1 else 0.0
            rho_ols = 0.99

        # Fix: clamp mu to ±3*sigma of current spread value.
        # When rho_ols → 1, mu = c/(1-rho) can explode to nonsensical values.
        z_now = float(spread[bar_idx])
        spread_std = float(np.std(state_spread)) if len(state_spread) > 1 else 1.0
        mu = float(np.clip(mu, z_now - 3.0 * spread_std, z_now + 3.0 * spread_std))

        # Hurst estimation: 7 estimators
        H_whittle = estimate_hurst_whittle(state_spread)
        H_log_qv = estimate_H_log_qv(state_spread)
        H_seg_sig = estimate_H_seg_sig_w100(state_spread)
        H_variogram = estimate_H_variogram(state_spread, lags=variogram_lags)

        # Classical estimators (on increments)
        dZ = np.diff(state_spread)
        H_dfa_val = h_dfa(dZ)
        H_rs_val = h_rs(dZ)
        H_gph_val = h_gph(dZ)

        # Fix: Primary H = median of {DFA, R/S, Variogram, GPH}.
        # Excludes LogQV and SegSig — their polynomial coefficients were calibrated
        # for petroleum spread scales and produce H~0.05 garbage on crypto.
        H_candidates = [v for v in [H_dfa_val, H_rs_val, H_variogram, H_gph_val]
                        if np.isfinite(v)]
        if len(H_candidates) >= 2:
            H = float(np.median(H_candidates))
        elif H_candidates:
            H = H_candidates[0]
        else:
            H = 0.5  # fallback: Markovian

        # Current V0 from recent RV (last 72 bars = 6h)
        recent = spread[max(0, bar_idx - 72):bar_idx]
        if len(recent) > 1:
            rets = np.diff(recent)
            V0_current = float(np.sum(rets ** 2))
        else:
            V0_current = 0.01

        # Funding rate
        if "net_funding" in bars.columns:
            fr = float(bars["net_funding"].iloc[bar_idx])
        else:
            fr = 0.0

        record = {
            "timestamp": ts,
            "bar_index": int(bar_idx),
            # Tier 2 state: Hurst (7 estimators)
            "H": round(H, 4),
            "H_whittle": round(H_whittle, 4) if np.isfinite(H_whittle) else None,
            "H_log_qv": round(H_log_qv, 4) if not np.isnan(H_log_qv) else None,
            "H_seg_sig": round(H_seg_sig, 4) if np.isfinite(H_seg_sig) else None,
            "H_dfa": round(H_dfa_val, 4) if np.isfinite(H_dfa_val) else None,
            "H_rs": round(H_rs_val, 4) if np.isfinite(H_rs_val) else None,
            "H_variogram": round(H_variogram, 4),
            "H_gph": round(H_gph_val, 4) if np.isfinite(H_gph_val) else None,
            # Tier 2 state: OU
            "mu": round(mu, 6),
            "rho_ols": round(rho_ols, 6),
            "sigma_resid": round(sigma_resid, 8),
            "V0_current": round(V0_current, 8),
            # Kalman hedge (2D: alpha + beta)
            "hedge_ratio": round(beta_kalman, 6),
            "hedge_ratio_method": "kalman_2d",
            "alpha_kalman": round(kalman_alpha, 6),
            # Tier 1 structural
            "kappa0": round(structural_kappa0, 4) if structural_kappa0 else None,
            # 3/2 vol (from CIR log-OU mapping)
            **(structural_vol_params or {}),
            # ESTAR disabled
            "delta_kappa": 0.0,
            "gamma": float(cal_cfg["gamma"]),
            # Funding
            "net_funding_rate": round(fr, 8),
            # Spread value
            "spread_value": round(float(spread[bar_idx]), 6),
        }
        calibrations.append(record)

    return calibrations


def main():
    parser = argparse.ArgumentParser(description="Calibrate crypto pair")
    parser.add_argument("--config", default="config/crypto.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    import time as _time
    print("Running two-tier calibration...")
    _t0 = _time.time()
    calibrations = calibrate_crypto_pair(".", config)
    print(f"  {len(calibrations)} calibration records in {_time.time()-_t0:.1f}s")

    if calibrations:
        H_vals = [c["H"] for c in calibrations]
        kappa_vals = [c["kappa0"] for c in calibrations if c["kappa0"] is not None]
        hedge_vals = [c["hedge_ratio"] for c in calibrations]
        print(f"  H (primary) range: [{min(H_vals):.3f}, {max(H_vals):.3f}], mean={np.mean(H_vals):.3f}")
        for h_key in ["H_whittle", "H_log_qv", "H_seg_sig", "H_dfa",
                       "H_rs", "H_variogram", "H_gph"]:
            h_vals = [c[h_key] for c in calibrations if c.get(h_key) is not None]
            if h_vals:
                print(f"  {h_key:15s} range: [{min(h_vals):.3f}, {max(h_vals):.3f}], mean={np.mean(h_vals):.3f}")
        if kappa_vals:
            print(f"  kappa0 range: [{min(kappa_vals):.2f}, {max(kappa_vals):.2f}], mean={np.mean(kappa_vals):.2f}")
        print(f"  hedge_ratio range: [{min(hedge_vals):.4f}, {max(hedge_vals):.4f}], mean={np.mean(hedge_vals):.4f}")

    out_path = os.path.join(results_dir, config["results"]["calibrations"])
    with open(out_path, "w") as f:
        json.dump(calibrations, f, indent=2, default=str)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
