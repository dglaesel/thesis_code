"""Two-tier rolling calibration for SOL/ETH crypto perpetual futures.

Uses the SAME calibration methods as the petroleum reference implementation:
  - estimate_ou_discrete() for OU parameter estimation
  - estimate_H_log_qv() for Hurst estimation (calibrated polynomial on log-QV)
  - andrews_median_unbiased_rho() for kappa0 bias correction
  - calibrate_cir_log_ou() for CIR vol parameters (mapped to 3/2 model)

Architecture mirrors historical_calibrate.py:
  - Tier 1 (structural, weekly, 90-day lookback): kappa0 via Andrews median-unbiased;
    3/2 vol params from daily RV via log-OU + Kendall
  - Tier 2 (state, every 6h = 72 bars, 30-day lookback): mu, V0, H (log-QV + variogram),
    Kalman hedge ratio (incremental)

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
    andrews_median_unbiased_rho,
    calibrate_cir_log_ou,
    kendall_bias_corrected_rho,
)
from scripts.crypto.crypto_prepare_data import _kalman_update_returns
from scripts.historical_calibrate import (
    estimate_H_log_qv,
    estimate_ou_discrete,
)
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

    return {
        "alpha_32": round(float(alpha_32), 4),
        "beta_32": round(float(beta_32), 4),
        "xi_32": round(float(xi_32), 4),
        "V0_32": round(float(V0), 8),
        "theta_equiv": round(float(theta_cir), 8),
        "method": cir_result.get("method", "cir_log_ou"),
        "feller_satisfied": cir_result.get("feller_satisfied", True),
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

    bars = pd.read_parquet(bars_path)
    daily_rv = pd.read_csv(daily_rv_path)
    daily_rv["date"] = pd.to_datetime(daily_rv["date"]).dt.date

    spread = bars["spread"].values
    timestamps = bars["timestamp"].values
    n_bars = len(spread)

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

    # Initialize Kalman on returns (crypto-specific, avoids level scale mismatch)
    init_n = min(hedge_cfg.get("init_window", 2880), n_bars)
    lp_a = np.log(bars["close_a"].values)
    lp_b = np.log(bars["close_b"].values)
    if init_n >= 20:
        dlp_a = np.diff(lp_a[:init_n])
        dlp_b = np.diff(lp_b[:init_n])
        denom = float(dlp_b @ dlp_b)
        beta_kalman = float(dlp_b @ dlp_a / denom) if denom > 1e-30 else 1.0
    else:
        beta_kalman = 1.0
    P_kalman = 1.0

    # Run Kalman forward on returns to accumulate state
    for i in range(1, min(state_lookback_bars, n_bars)):
        da = lp_a[i] - lp_a[i - 1]
        db = lp_b[i] - lp_b[i - 1]
        beta_kalman, P_kalman = _kalman_update_returns(
            beta_kalman, P_kalman, da, db, kalman_delta, kalman_Ve,
        )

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

        # Update Kalman hedge ratio on returns (only new bars, no double-processing)
        kalman_start = max(last_kalman_bar + 1, bar_idx - state_freq)
        for i in range(kalman_start, bar_idx):
            if i < n_bars and i >= 1:
                da = lp_a[i] - lp_a[i - 1]
                db = lp_b[i] - lp_b[i - 1]
                beta_kalman, P_kalman = _kalman_update_returns(
                    beta_kalman, P_kalman, da, db, kalman_delta, kalman_Ve,
                )
        last_kalman_bar = bar_idx - 1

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

        # Hurst estimation: log-QV (primary, fast) + variogram (backup)
        H_log_qv = estimate_H_log_qv(state_spread)
        H_variogram = estimate_H_variogram(state_spread, lags=variogram_lags)

        # Primary H: variogram (log-QV polynomial gives unreliable values for
        # crypto spread scale; variogram is more robust across scales)
        H = H_variogram if not np.isnan(H_variogram) else H_log_qv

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
            # Tier 2 state: Hurst
            "H": round(H, 4),
            "H_log_qv": round(H_log_qv, 4) if not np.isnan(H_log_qv) else None,
            "H_variogram": round(H_variogram, 4),
            # Tier 2 state: OU
            "mu": round(mu, 6),
            "rho_ols": round(rho_ols, 6),
            "sigma_resid": round(sigma_resid, 8),
            "V0_current": round(V0_current, 8),
            # Kalman hedge
            "hedge_ratio": round(beta_kalman, 6),
            "hedge_P": round(P_kalman, 8),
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
        H_qv = [c["H_log_qv"] for c in calibrations if c["H_log_qv"] is not None]
        H_var = [c["H_variogram"] for c in calibrations]
        kappa_vals = [c["kappa0"] for c in calibrations if c["kappa0"] is not None]
        hedge_vals = [c["hedge_ratio"] for c in calibrations]
        print(f"  H (primary) range: [{min(H_vals):.3f}, {max(H_vals):.3f}], mean={np.mean(H_vals):.3f}")
        if H_qv:
            print(f"  H_log_qv range: [{min(H_qv):.3f}, {max(H_qv):.3f}], mean={np.mean(H_qv):.3f}")
        print(f"  H_variogram range: [{min(H_var):.3f}, {max(H_var):.3f}], mean={np.mean(H_var):.3f}")
        if kappa_vals:
            print(f"  kappa0 range: [{min(kappa_vals):.2f}, {max(kappa_vals):.2f}], mean={np.mean(kappa_vals):.2f}")
        print(f"  hedge_ratio range: [{min(hedge_vals):.4f}, {max(hedge_vals):.4f}], mean={np.mean(hedge_vals):.4f}")

    out_path = os.path.join(results_dir, config["results"]["calibrations"])
    with open(out_path, "w") as f:
        json.dump(calibrations, f, indent=2, default=str)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
