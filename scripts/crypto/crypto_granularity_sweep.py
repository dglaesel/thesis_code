#!/usr/bin/env python3
"""
Data-driven granularity and K selection for crypto pairs (24/7 trading).

For each (frequency, K) combination, computes:
  - Episode count and length (in calendar days)
  - Half-life at each frequency (not just daily!) -- crypto may mean-revert
    faster at high frequency
  - Spread autocorrelation at bar level (lag 1 and lag 5)
  - Rolling ADF fraction (% of 252-bar-equivalent windows rejecting unit root)
  - All 7 H estimators (Whittle, LogQV, SegSig, DFA, R/S, Variogram, GPH)
  - Per-episode calibration stability (kappa and H coefficient of variation)
  - Multi-scale segmented signature features

Key differences from equities version:
  - 24/7 trading: no RTH filter, 288 bars/day at 5-min
  - Spread column pre-computed with Kalman hedge ratio in bars_5m.csv
  - Frequencies: 5min (288/day), 15min (96/day), 30min (48/day), 1h (24/day)
  - K values: [144, 288, 576, 864, 1440] = [0.5, 1, 2, 3, 5] days
  - IS/OOS split: IS = start to 2022-12-31, OOS = 2023-01-01+

Usage:
    python scripts/crypto/crypto_granularity_sweep.py \\
        --data-dir data/crypto/processed \\
        --out-dir results/crypto \\
        --pair SOL_ETH
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup: import estimate_hurst_whittle from scripts/historical_data.py
# ---------------------------------------------------------------------------
_script_dir = os.path.dirname(os.path.abspath(__file__))
_scripts_dir = os.path.abspath(os.path.join(_script_dir, ".."))
_project_root = os.path.abspath(os.path.join(_scripts_dir, ".."))
sys.path.insert(0, _scripts_dir)
sys.path.insert(0, _project_root)

from historical_data import estimate_hurst_whittle


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Polynomial coefficients from h_estimator experiment (97 synthetic H values)
# Tier 2 (ESTAR+CIR spread model): np.polyval format [c3, c2, c1, c0]
LOG_QV_COEFFS = np.array([0.000231, 0.001720, -0.078662, 0.233155])
SEG_SIG_W100_COEFFS = np.array([0.002104, 0.030056, -0.031219, -0.224082])
# Multi-scale segmented signature windows
SEG_SIG_WINDOWS = [5, 10, 20, 50, 100]

# Crypto-specific: 24/7 trading
BARS_PER_DAY = {
    "5min": 288,   # 24*60/5
    "15min": 96,   # 24*60/15
    "30min": 48,   # 24*60/30
    "1h": 24,      # 24*60/60
}
FREQUENCIES = ["5min", "15min", "30min", "1h"]
RESAMPLE_RULES = {
    "5min": "5min",   # identity (native resolution)
    "15min": "15min",
    "30min": "30min",
    "1h": "1h",
}

# K values: [0.5, 1, 2, 3, 5] days at 5-min native resolution
# These are in terms of BARS at each frequency, not fixed across frequencies.
# We define them as multiples of calendar days:
K_DAYS = [0.5, 1, 2, 3, 5]
# Actual K values at 5-min (for reference / naming):
K_VALUES_5MIN = [144, 288, 576, 864, 1440]

PETROLEUM_REFERENCE = {
    "freq": "hourly",
    "bars_per_day": 18.1,
    "K": 500,
    "days_per_episode": 27.6,
    "n_episodes": 89,
    "half_life_days": None,
}

IS_OOS_CUTOFF_DEFAULT = pd.Timestamp("2023-01-01", tz="UTC")


# ---------------------------------------------------------------------------
# Helper estimators (copied from equities_granularity_sweep.py)
# ---------------------------------------------------------------------------
def estimate_H_log_qv(spread: np.ndarray) -> float:
    """H from quadratic variation via cubic polynomial. ~1268 FLOPs."""
    qv = np.sum(np.diff(spread) ** 2)
    if qv <= 0:
        return np.nan
    return float(np.clip(np.polyval(LOG_QV_COEFFS, np.log(qv)), 0.05, 0.95))


def estimate_H_seg_sig_w100(spread: np.ndarray) -> float:
    """H from segmented level-2 log-signature (W=100 segments).

    Computes sum of |Levy area| across 100 contiguous segments of the
    time-augmented path (t, Z). Maps log(sum) -> H via cubic polynomial.
    Only needs level-2 signatures (Levy area = [e_0, e_1] bracket).
    """
    try:
        import iisignature
    except ImportError:
        return np.nan

    n = len(spread)
    W = 100
    ws = n // W
    if ws < 2:
        return np.nan

    t = np.linspace(0, 1, n)
    path = np.column_stack([t, spread])
    s_prep = iisignature.prepare(2, 2)  # dim=2, level=2 only

    acc = 0.0
    for w_idx in range(W):
        i0 = w_idx * ws
        i1 = min(i0 + ws, n - 1) + 1
        ls = iisignature.logsig(path[i0:i1], s_prep)  # (3,): [e_0, e_1, [e_0,e_1]]
        acc += abs(ls[2])  # |Levy area|

    if acc <= 0:
        return np.nan
    return float(np.clip(np.polyval(SEG_SIG_W100_COEFFS, np.log(acc)), 0.05, 0.95))


def compute_multiscale_seg_sig(spread: np.ndarray) -> dict:
    """Compute segmented signature features at multiple window scales.

    Returns dict with seg_sig_w{W} = sum of |Levy area| for each W in
    [5, 10, 20, 50, 100]. These capture roughness at different time scales.
    """
    try:
        import iisignature
    except ImportError:
        return {f"seg_sig_w{W}": np.nan for W in SEG_SIG_WINDOWS}

    n = len(spread)
    t = np.linspace(0, 1, n)
    path = np.column_stack([t, spread])
    s_prep = iisignature.prepare(2, 2)

    result = {}
    for W in SEG_SIG_WINDOWS:
        ws = n // W
        if ws < 2:
            result[f"seg_sig_w{W}"] = np.nan
            continue
        acc = 0.0
        for w_idx in range(W):
            i0 = w_idx * ws
            i1 = min(i0 + ws, n - 1) + 1
            ls = iisignature.logsig(path[i0:i1], s_prep)
            acc += abs(ls[2])
        result[f"seg_sig_w{W}"] = round(acc, 6)
    return result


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
# Spread-level statistics
# ---------------------------------------------------------------------------
def compute_half_life_bars(spread_bars: np.ndarray) -> float:
    """AR(1) half-life in BARS (not days): HL = -log(2) / log(rho).

    For crypto we compute half-life at each bar frequency, not just daily.
    Convert to days by dividing by bars_per_day.
    """
    z_lag = spread_bars[:-1]
    z_lead = spread_bars[1:]
    X = np.column_stack([np.ones(len(z_lag)), z_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
    rho = float(coefs[1])
    if rho <= 0 or rho >= 1:
        return np.inf
    return -math.log(2) / math.log(rho)


def rolling_adf_fraction(spread: np.ndarray, window: int = 252) -> float:
    """Fraction of rolling windows where ADF rejects at 5%.

    Window size adapts: for high-freq data we use the provided window
    (which should be set to a meaningful number of bars, e.g. 1 day worth).
    """
    from statsmodels.tsa.stattools import adfuller
    n = len(spread)
    if n < window + 10:
        return np.nan
    n_windows = n - window + 1
    n_reject = 0
    # Step for speed (adequate for a sweep)
    step = max(1, n_windows // 200)
    evaluated = 0
    for start in range(0, n_windows, step):
        segment = spread[start : start + window]
        try:
            result = adfuller(segment, maxlag=10, autolag="AIC")
            if result[1] < 0.05:
                n_reject += 1
        except Exception:
            pass
        evaluated += 1
    return n_reject / max(evaluated, 1)


def autocorrelation(x: np.ndarray, lag: int = 1) -> float:
    """Sample autocorrelation at given lag."""
    n = len(x)
    if n <= lag:
        return np.nan
    xm = x - x.mean()
    c0 = float(np.dot(xm, xm))
    if c0 == 0:
        return 0.0
    clag = float(np.dot(xm[:n - lag], xm[lag:]))
    return clag / c0


def per_episode_stability(
    spread_bars: np.ndarray, K: int
) -> dict:
    """Estimate kappa and H within non-overlapping K-bar episodes.

    Returns dict with:
      n_episodes, kappa_mean, kappa_std, kappa_cv, H_mean, H_std, H_cv
    """
    n = len(spread_bars)
    n_episodes = n // K
    if n_episodes < 3:
        return {"n_episodes": n_episodes}

    kappas = []
    hs = []
    for ep in range(n_episodes):
        seg = spread_bars[ep * K : (ep + 1) * K]
        if len(seg) < 50:
            continue

        # Quick kappa from AR(1) on segment
        z_lag = seg[:-1]
        z_lead = seg[1:]
        X = np.column_stack([np.ones(len(z_lag)), z_lag])
        try:
            coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
            rho = float(np.clip(coefs[1], 1e-6, 1.0 - 1e-6))
            # kappa in bars^-1, not annualised -- just for CV comparison
            kappa = -math.log(rho)
            if 0 < kappa < 10:
                kappas.append(kappa)
        except Exception:
            pass

        # H via log_qv (fast)
        H = estimate_H_log_qv(seg)
        if np.isfinite(H):
            hs.append(H)

    result = {"n_episodes": n_episodes}
    if kappas:
        km = np.mean(kappas)
        ks = np.std(kappas)
        result.update({
            "kappa_mean": round(km, 4),
            "kappa_std": round(ks, 4),
            "kappa_cv": round(ks / max(km, 1e-6), 3),
        })
    if hs:
        hm = np.mean(hs)
        hs_std = np.std(hs)
        result.update({
            "H_mean": round(hm, 4),
            "H_std": round(hs_std, 4),
            "H_cv": round(hs_std / max(hm, 1e-6), 3),
        })
    return result


# ---------------------------------------------------------------------------
# Resample 5-min bars to lower frequencies
# ---------------------------------------------------------------------------
def resample_bars(df_5m: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample 5-min aligned bars to a lower frequency.

    Takes OHLCV for both legs and resamples using standard bar aggregation:
      open = first, high = max, low = min, close = last, volume = sum.
    The spread and hedge_ratio use last-value (close-aligned).
    """
    if freq == "5min":
        return df_5m.copy()

    df = df_5m.set_index("timestamp")

    # Resample price columns
    agg = {}
    for suffix in ["_a", "_b"]:
        agg[f"open{suffix}"] = (f"open{suffix}", "first")
        agg[f"high{suffix}"] = (f"high{suffix}", "max")
        agg[f"low{suffix}"] = (f"low{suffix}", "min")
        agg[f"close{suffix}"] = (f"close{suffix}", "last")
        agg[f"volume{suffix}"] = (f"volume{suffix}", "sum")

    # Spread and hedge ratio: use last value in window
    for col in ["spread", "hedge_ratio", "log_price_a", "log_price_b"]:
        if col in df.columns:
            agg[col] = (col, "last")

    resampled = df.resample(RESAMPLE_RULES[freq]).agg(**agg).dropna(
        subset=["close_a", "close_b"]
    )
    resampled = resampled.reset_index()
    return resampled


# ---------------------------------------------------------------------------
# Main sweep for one pair
# ---------------------------------------------------------------------------
def sweep_pair(
    pair_name: str,
    data_dir: str,
    is_oos_cutoff: pd.Timestamp = None,
) -> dict:
    """Run granularity sweep for one crypto pair."""
    if is_oos_cutoff is None:
        is_oos_cutoff = IS_OOS_CUTOFF_DEFAULT

    pair_dir = os.path.join(data_dir, pair_name)
    bars_path = os.path.join(pair_dir, "bars_5m.csv")

    if not os.path.exists(bars_path):
        raise FileNotFoundError(f"bars_5m.csv not found at {bars_path}")

    # --- Load 5-min bar data ---
    print(f"Loading {bars_path}...")
    df_5m = pd.read_csv(bars_path)
    df_5m["timestamp"] = pd.to_datetime(df_5m["timestamp"], utc=True)
    df_5m = df_5m.sort_values("timestamp").reset_index(drop=True)

    n_bars_total = len(df_5m)
    n_days_total = df_5m["timestamp"].dt.date.nunique()
    date_start = df_5m["timestamp"].iloc[0]
    date_end = df_5m["timestamp"].iloc[-1]

    # Check for pre-computed spread
    has_spread = "spread" in df_5m.columns
    has_hedge = "hedge_ratio" in df_5m.columns

    if has_spread:
        spread_5m = df_5m["spread"].values
    else:
        # Fallback: compute with OLS (not Kalman) on full sample
        lp_a = np.log(df_5m["close_a"].values)
        lp_b = np.log(df_5m["close_b"].values)
        X = np.column_stack([np.ones(len(lp_b)), lp_b])
        coefs, _, _, _ = np.linalg.lstsq(X, lp_a, rcond=None)
        beta_ols = float(coefs[1])
        spread_5m = lp_a - beta_ols * lp_b
        df_5m["spread"] = spread_5m

    # IS/OOS split info
    is_mask = df_5m["timestamp"] < is_oos_cutoff
    n_is = int(is_mask.sum())
    n_oos = n_bars_total - n_is

    # Mean hedge ratio (from Kalman if available)
    mean_hedge = float(df_5m["hedge_ratio"].mean()) if has_hedge else np.nan

    # Daily spread for daily-level stats
    df_daily = df_5m.copy()
    df_daily["date"] = df_daily["timestamp"].dt.date
    spread_daily = df_daily.groupby("date")["spread"].last().values

    # Full-sample daily half-life
    hl_daily = compute_half_life_bars(spread_daily)  # in days (since 1 bar = 1 day)

    # Rolling ADF on daily spread
    adf_frac_daily = rolling_adf_fraction(spread_daily, window=252)

    # Full-sample H from daily
    H_daily = estimate_hurst_whittle(spread_daily)

    pair_result = {
        "pair_name": pair_name,
        "n_bars_5m": n_bars_total,
        "n_days": n_days_total,
        "date_range": f"{date_start.date()} to {date_end.date()}",
        "is_oos_cutoff": str(is_oos_cutoff.date()),
        "n_bars_IS": n_is,
        "n_bars_OOS": n_oos,
        "spread_source": "Kalman (pre-computed)" if has_spread else "OLS (fallback)",
        "mean_hedge_ratio": round(mean_hedge, 4) if np.isfinite(mean_hedge) else None,
        "half_life_daily_days": round(hl_daily, 1) if np.isfinite(hl_daily) else None,
        "rolling_adf_frac_daily_5pct": round(adf_frac_daily, 4) if np.isfinite(adf_frac_daily) else None,
        "H_daily_whittle": round(H_daily, 4) if np.isfinite(H_daily) else None,
        "frequencies": {},
    }

    print(f"\n{'='*70}")
    print(f"CRYPTO GRANULARITY SWEEP: {pair_name}")
    print(f"{'='*70}")
    print(f"  Total 5m bars:  {n_bars_total:,}")
    print(f"  Calendar days:  {n_days_total}")
    print(f"  Date range:     {date_start.date()} to {date_end.date()}")
    print(f"  IS / OOS:       {n_is:,} / {n_oos:,} bars (cutoff {is_oos_cutoff.date()})")
    print(f"  Spread source:  {'Kalman (pre-computed)' if has_spread else 'OLS (fallback)'}")
    print(f"  Mean hedge:     {mean_hedge:.4f}" if np.isfinite(mean_hedge) else "  Mean hedge:     N/A")
    print(f"  HL (daily):     {hl_daily:.1f} days" if np.isfinite(hl_daily) else "  HL (daily):     inf")
    print(f"  Roll ADF 5%:    {adf_frac_daily:.1%}" if np.isfinite(adf_frac_daily) else "  Roll ADF 5%:    N/A")
    print(f"  H (daily):      {H_daily:.4f}" if np.isfinite(H_daily) else "  H (daily):      N/A")

    # --- Per-frequency analysis ---
    for freq in FREQUENCIES:
        bpd = BARS_PER_DAY[freq]
        print(f"\n  --- {freq} ({bpd} bars/day) ---")

        # Resample
        df_freq = resample_bars(df_5m, freq)
        n_bars = len(df_freq)
        actual_bpd = n_bars / max(n_days_total, 1)

        # Spread at this frequency
        spread_bars = df_freq["spread"].values

        # K values for this frequency (convert from days)
        k_values = [int(round(d * bpd)) for d in K_DAYS]
        # Filter out K values < 50 bars (too small for meaningful episodes)
        k_values = [k for k in k_values if k >= 12]

        # --- Half-life at THIS frequency (critical for crypto) ---
        hl_bars = compute_half_life_bars(spread_bars)
        hl_days = hl_bars / bpd if np.isfinite(hl_bars) else np.inf

        # Bar-level autocorrelation
        ac1 = autocorrelation(spread_bars, 1)
        ac5 = autocorrelation(spread_bars, 5)

        # Rolling ADF at bar level (use 1-day-equivalent window)
        adf_window = max(bpd, 50)  # at least 50 bars
        adf_frac = rolling_adf_fraction(spread_bars, window=int(adf_window))

        # H from intraday
        H_whittle = estimate_hurst_whittle(spread_bars)
        H_logqv = estimate_H_log_qv(spread_bars)
        H_segsig = estimate_H_seg_sig_w100(spread_bars)

        # Classical H estimators (on increments, except variogram on levels)
        dZ = np.diff(spread_bars)
        H_dfa_val = h_dfa(dZ)
        H_rs_val = h_rs(dZ)
        H_vario_val = h_variogram(spread_bars)  # levels, not increments
        H_gph_val = h_gph(dZ)

        # Multi-scale segmented signatures
        ms_seg = compute_multiscale_seg_sig(spread_bars)

        freq_result = {
            "n_bars": n_bars,
            "bars_per_day_expected": bpd,
            "bars_per_day_actual": round(actual_bpd, 1),
            "half_life_bars": round(hl_bars, 1) if np.isfinite(hl_bars) else None,
            "half_life_days": round(hl_days, 2) if np.isfinite(hl_days) else None,
            "ac_lag1": round(ac1, 4),
            "ac_lag5": round(ac5, 4),
            "rolling_adf_frac_5pct": round(adf_frac, 4) if np.isfinite(adf_frac) else None,
            "H_whittle_intraday": round(H_whittle, 4) if np.isfinite(H_whittle) else None,
            "H_log_qv": round(H_logqv, 4) if np.isfinite(H_logqv) else None,
            "H_seg_sig_w100": round(H_segsig, 4) if np.isfinite(H_segsig) else None,
            "H_dfa": round(H_dfa_val, 4) if np.isfinite(H_dfa_val) else None,
            "H_rs": round(H_rs_val, 4) if np.isfinite(H_rs_val) else None,
            "H_variogram": round(H_vario_val, 4) if np.isfinite(H_vario_val) else None,
            "H_gph": round(H_gph_val, 4) if np.isfinite(H_gph_val) else None,
            "multiscale_seg_sig": ms_seg,
            "K_analysis": {},
        }

        print(f"    Bars: {n_bars:,}, actual bpd: {actual_bpd:.1f}")
        print(f"    HL: {hl_bars:.1f} bars = {hl_days:.2f} days" if np.isfinite(hl_bars)
              else "    HL: inf")
        print(f"    AC(1)={ac1:.4f}, AC(5)={ac5:.4f}")
        print(f"    H(Whittle)={H_whittle:.4f}" if np.isfinite(H_whittle)
              else "    H(Whittle)=N/A")

        # --- Per-K analysis ---
        for K in k_values:
            n_episodes = n_bars // K
            if n_episodes < 1:
                continue
            days_per_ep = K / bpd
            ep_ge_hl = days_per_ep >= hl_days if np.isfinite(hl_days) else None

            stability = per_episode_stability(spread_bars, K)

            k_result = {
                "K": K,
                "days_equivalent": round(days_per_ep, 2),
                "n_episodes": n_episodes,
                "episode_ge_halflife": ep_ge_hl,
                **stability,
            }
            freq_result["K_analysis"][f"K={K}"] = k_result

        pair_result["frequencies"][freq] = freq_result

    return pair_result


# ---------------------------------------------------------------------------
# Print comparison tables
# ---------------------------------------------------------------------------
def print_comparison(results: dict):
    """Print formatted comparison tables."""

    for pair_name, pr in results.items():
        hl_daily = pr.get("half_life_daily_days")
        hl_str = f"{hl_daily:.1f}" if hl_daily else "N/A"

        print(f"\n{'='*100}")
        print(f"  {pair_name}  |  HL(daily)={hl_str}d  "
              f"|  ADF%={pr.get('rolling_adf_frac_daily_5pct', 0):.1%}  "
              f"|  H(daily)={pr.get('H_daily_whittle', 0):.3f}  "
              f"|  hedge={pr.get('mean_hedge_ratio', 0):.3f}")
        print(f"{'='*100}")

        # ---------------------------------------------------------------
        # Table 1: Main comparison (freq x K)
        # ---------------------------------------------------------------
        # Collect all K values across frequencies for header
        all_k_days = K_DAYS
        k_headers = "  ".join(f"{f'{d}d':>14s}" for d in all_k_days)
        print(f"\n  {'Freq':<6s} {'bpd':>5s} {'HL(d)':>7s} {'AC(1)':>7s} "
              f"{'H_wht':>7s} {'ADF%':>6s} | {k_headers}")
        k_subheader = "  ".join(f"{'K  ep d/ep':>14s}" for _ in all_k_days)
        print(f"  {'':6s} {'':5s} {'':7s} {'':7s} "
              f"{'':7s} {'':6s} | {k_subheader}")
        print(f"  {'-'*100}")

        for freq, fr in pr.get("frequencies", {}).items():
            bpd = fr.get("bars_per_day_expected", 0)
            hl_d = fr.get("half_life_days")
            hl_d_str = f"{hl_d:.2f}" if hl_d else "inf"
            ac1 = fr.get("ac_lag1", 0)
            h_w = fr.get("H_whittle_intraday")
            h_str = f"{h_w:.3f}" if h_w else "N/A"
            adf_f = fr.get("rolling_adf_frac_5pct")
            adf_str = f"{adf_f:.1%}" if adf_f is not None else "N/A"

            k_parts = []
            for d in all_k_days:
                K = int(round(d * bpd))
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if ka:
                    nep = ka["n_episodes"]
                    dep = ka["days_equivalent"]
                    k_parts.append(f"{K:>4d} {nep:>3d} {dep:>5.1f}")
                else:
                    k_parts.append(f"{'---':>14s}")

            k_str = "  ".join(k_parts)
            print(f"  {freq:<6s} {bpd:>5d} {hl_d_str:>7s} {ac1:>7.4f} "
                  f"{h_str:>7s} {adf_str:>6s} | {k_str}")

        # ---------------------------------------------------------------
        # Table 2: Half-life at each frequency (crypto-specific!)
        # ---------------------------------------------------------------
        print(f"\n  Half-life at each frequency (critical for crypto):")
        print(f"  {'Freq':<6s} {'HL (bars)':>10s} {'HL (days)':>10s} {'HL (hours)':>10s}")
        print(f"  {'-'*40}")
        for freq, fr in pr.get("frequencies", {}).items():
            bpd = fr.get("bars_per_day_expected", 0)
            hl_b = fr.get("half_life_bars")
            hl_d = fr.get("half_life_days")
            if hl_b and hl_d:
                hl_h = hl_d * 24
                print(f"  {freq:<6s} {hl_b:>10.1f} {hl_d:>10.2f} {hl_h:>10.1f}")
            else:
                print(f"  {freq:<6s} {'inf':>10s} {'inf':>10s} {'inf':>10s}")

        # ---------------------------------------------------------------
        # Table 3: H estimator comparison (all 7 side by side per frequency)
        # ---------------------------------------------------------------
        H_NAMES = [
            ("H_whittle_intraday", "Whittle"),
            ("H_log_qv", "LogQV"),
            ("H_seg_sig_w100", "SegSig"),
            ("H_dfa", "DFA"),
            ("H_rs", "R/S"),
            ("H_variogram", "Vario"),
            ("H_gph", "GPH"),
        ]
        print(f"\n  H estimator comparison (full-sample, per frequency):")
        header = f"  {'Freq':<6s}"
        for _, name in H_NAMES:
            header += f"  {name:>7s}"
        header += "  | mean   std"
        print(header)
        print(f"  {'-'*80}")

        for freq, fr in pr.get("frequencies", {}).items():
            row = f"  {freq:<6s}"
            h_vals = []
            for key, _ in H_NAMES:
                v = fr.get(key)
                if v is not None:
                    row += f"  {v:>7.3f}"
                    h_vals.append(v)
                else:
                    row += f"  {'N/A':>7s}"
            if h_vals:
                row += f"  | {np.mean(h_vals):.3f}  {np.std(h_vals):.3f}"
            print(row)

        # ---------------------------------------------------------------
        # Table 4: Per-episode calibration stability (kappa CV / H CV)
        # ---------------------------------------------------------------
        print(f"\n  Per-episode calibration stability (kappa CV / H CV):")
        print(f"  {'Freq':<6s}", end="")
        for d in all_k_days:
            print(f"  {f'{d}d':>16s}", end="")
        print()
        print(f"  {'-'*90}")

        for freq, fr in pr.get("frequencies", {}).items():
            bpd = fr.get("bars_per_day_expected", 0)
            print(f"  {freq:<6s}", end="")
            for d in all_k_days:
                K = int(round(d * bpd))
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if ka and "kappa_cv" in ka and "H_cv" in ka:
                    print(f"  k={ka['kappa_cv']:.2f} H={ka['H_cv']:.2f}", end="")
                elif ka:
                    print(f"  {'(too few)':>16s}", end="")
                else:
                    print(f"  {'---':>16s}", end="")
            print()

        # ---------------------------------------------------------------
        # Recommendation logic
        # ---------------------------------------------------------------
        print(f"\n  Half-life constraint: episode >= {hl_str} calendar days (daily HL)")
        print(f"  Petroleum reference: K=500, 18.1 bars/day, 27.6 days/ep, 89 episodes")
        print(f"  Note: Crypto HL may be SHORTER at higher frequencies!")

        viable = []
        for freq, fr in pr.get("frequencies", {}).items():
            bpd = fr.get("bars_per_day_expected", 0)
            freq_hl = fr.get("half_life_days")
            for d in all_k_days:
                K = int(round(d * bpd))
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if not ka:
                    continue
                dep = ka.get("days_equivalent", 0)
                # Use frequency-specific HL for viability check
                if freq_hl and dep >= freq_hl and ka["n_episodes"] >= 30:
                    viable.append((freq, K, ka["n_episodes"], dep, freq_hl))

        if viable:
            print(f"\n  Viable combos (episode >= freq-HL, episodes >= 30):")
            for freq, K, nep, dep, fhl in sorted(viable, key=lambda x: -x[2]):
                print(f"    {freq:>5s} K={K:>5d}: {nep:>4d} episodes, "
                      f"{dep:.1f} d/ep (freq HL={fhl:.2f}d)")
        else:
            print(f"\n  WARNING: No combo satisfies both episode >= freq-HL and episodes >= 30")
            print(f"  With carry-forward, shorter episodes are acceptable")
            print(f"  Consider: closest to HL with most episodes")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Data-driven granularity and K selection for crypto pairs (24/7)"
    )
    parser.add_argument(
        "--pair", default="SOL_ETH",
        help="Pair name, e.g. SOL_ETH (default: SOL_ETH)",
    )
    parser.add_argument(
        "--data-dir", default="data/crypto/processed",
        help="Root directory for processed crypto data",
    )
    parser.add_argument(
        "--out-dir", default="results/crypto",
        help="Directory for sweep results",
    )
    parser.add_argument(
        "--oos-start", default=None,
        help="OOS start date (e.g. 2024-07-01). Default: 2023-01-01",
    )
    args = parser.parse_args()

    # Parse OOS cutoff
    if args.oos_start:
        oos_cutoff = pd.Timestamp(args.oos_start, tz="UTC")
    else:
        oos_cutoff = IS_OOS_CUTOFF_DEFAULT

    print("=" * 70)
    print("CRYPTO GRANULARITY SWEEP (24/7 TRADING)")
    print(f"  Pair: {args.pair}")
    print(f"  Frequencies: {FREQUENCIES}")
    print(f"  K (days): {K_DAYS} -> K (5min bars): {K_VALUES_5MIN}")
    print(f"  IS/OOS cutoff: {oos_cutoff.date()}")
    print("=" * 70)

    pair_dir = os.path.join(args.data_dir, args.pair)
    bars_path = os.path.join(pair_dir, "bars_5m.csv")
    if not os.path.exists(bars_path):
        print(f"\n  ERROR: {bars_path} not found.")
        print(f"  Run crypto_prepare_data.py first to create the bars file.")
        sys.exit(1)

    results = {args.pair: sweep_pair(args.pair, args.data_dir, is_oos_cutoff=oos_cutoff)}

    # Print comparison tables
    print_comparison(results)

    # Save JSON
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "granularity_sweep.json")

    # Convert any remaining numpy types for JSON serialization
    def _json_safe(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj) if np.isfinite(obj) else None
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=_json_safe)
    print(f"\n\nSaved: {out_path}")


if __name__ == "__main__":
    main()
