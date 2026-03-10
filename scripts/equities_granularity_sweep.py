#!/usr/bin/env python3
"""
Data-driven granularity and K selection for equity pairs.

For each (pair, frequency, K) combination, computes:
  - Episode count and length (in trading days)
  - Half-life vs episode length (can the strategy observe mean-reversion?)
  - Spread autocorrelation at bar level
  - Rolling ADF fraction (% of 252-day windows rejecting unit root at 5%)
  - Hurst H (Whittle on full sample)
  - Per-episode calibration stability (kappa and H coefficient of variation)

Outputs comparison table + JSON for informed decision.

Usage:
    python scripts/equities_granularity_sweep.py \
        --pairs V_MA XLF_VFH \
        --data-dir data/equities/processed \
        --out-dir results/equities
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)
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

K_VALUES = [200, 300, 500, 750]
PETROLEUM_REFERENCE = {
    "freq": "hourly",
    "bars_per_day": 18.1,
    "K": 500,
    "days_per_episode": 27.6,
    "n_episodes": 89,
    "half_life_days": None,  # not directly comparable
}


# ---------------------------------------------------------------------------
# Helper estimators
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
    """Detrended Fluctuation Analysis on increments → H."""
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
    """Rescaled Range (R/S) on increments → H."""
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


def compute_half_life(spread_daily: np.ndarray) -> float:
    """AR(1) half-life in trading days: HL = -log(2) / log(rho)."""
    z_lag = spread_daily[:-1]
    z_lead = spread_daily[1:]
    X = np.column_stack([np.ones(len(z_lag)), z_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
    rho = float(coefs[1])
    if rho <= 0 or rho >= 1:
        return np.inf
    return -math.log(2) / math.log(rho)


def rolling_adf_fraction(spread_daily: np.ndarray, window: int = 252) -> float:
    """Fraction of 252-day rolling windows where ADF rejects at 5%."""
    from statsmodels.tsa.stattools import adfuller
    n = len(spread_daily)
    if n < window + 10:
        return np.nan
    n_windows = n - window + 1
    n_reject = 0
    # Step by 5 days for speed (adequate for a sweep)
    step = max(1, n_windows // 200)
    evaluated = 0
    for start in range(0, n_windows, step):
        segment = spread_daily[start : start + window]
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
            # kappa in bars^-1, not annualised — just for CV comparison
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
# Main sweep for one pair
# ---------------------------------------------------------------------------
def sweep_pair(
    pair_name: str,
    data_dir: str,
    frequencies: list[str],
) -> dict:
    """Run granularity sweep for one equity pair."""

    pair_dir = os.path.join(data_dir, pair_name)

    # --- Load daily data for spread-level analysis ---
    daily_path = os.path.join(pair_dir, "daily.csv")
    daily_df = pd.read_csv(daily_path, parse_dates=["date"])
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    n_trading_days = len(daily_df)

    # Full-sample OLS hedge ratio on daily log prices
    lp_a = np.log(daily_df["close_a"].values)
    lp_b = np.log(daily_df["close_b"].values)
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
    X = add_constant(lp_b)
    model = OLS(lp_a, X).fit()
    beta_ols = float(model.params[1])

    # Daily spread
    spread_daily = lp_a - beta_ols * lp_b
    half_life = compute_half_life(spread_daily)
    adf_frac = rolling_adf_fraction(spread_daily)

    # Full-sample H from daily
    H_daily = estimate_hurst_whittle(spread_daily)

    pair_result = {
        "pair_name": pair_name,
        "n_trading_days": n_trading_days,
        "date_range": f"{daily_df['date'].iloc[0].date()} to {daily_df['date'].iloc[-1].date()}",
        "beta_ols": round(beta_ols, 4),
        "half_life_days": round(half_life, 1) if np.isfinite(half_life) else None,
        "rolling_adf_frac_5pct": round(adf_frac, 4) if np.isfinite(adf_frac) else None,
        "H_daily_whittle": round(H_daily, 4) if np.isfinite(H_daily) else None,
        "frequencies": {},
    }

    print(f"\n{'='*70}")
    print(f"GRANULARITY SWEEP: {pair_name}")
    print(f"{'='*70}")
    print(f"  Trading days: {n_trading_days}")
    print(f"  Beta (OLS):   {beta_ols:.4f}")
    print(f"  Half-life:    {half_life:.1f} days")
    print(f"  Roll ADF 5%:  {adf_frac:.1%}")
    print(f"  H (daily):    {H_daily:.4f}")

    # --- Per-frequency analysis ---
    for freq in frequencies:
        aligned_path = os.path.join(pair_dir, freq, "aligned.csv")
        if not os.path.exists(aligned_path):
            print(f"\n  {freq}: SKIP (aligned.csv not found)")
            continue

        df = pd.read_csv(aligned_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["date"] = df["timestamp"].dt.date

        n_bars = len(df)
        n_days = df["date"].nunique()
        bars_per_day = n_bars / max(n_days, 1)

        # Spread at this frequency
        spread_bars = np.log(df["close_a"].values) - beta_ols * np.log(df["close_b"].values)

        # Bar-level autocorrelation
        ac1 = autocorrelation(spread_bars, 1)
        ac5 = autocorrelation(spread_bars, 5)

        # H from intraday (better than daily)
        H_intra = estimate_hurst_whittle(spread_bars)
        H_logqv = estimate_H_log_qv(spread_bars)
        H_segsig = estimate_H_seg_sig_w100(spread_bars)

        # Classical H estimators (on increments, except variogram on levels)
        dZ = np.diff(spread_bars)
        H_dfa_val = h_dfa(dZ)
        H_rs_val = h_rs(dZ)
        H_vario_val = h_variogram(spread_bars)  # levels, not increments
        H_gph_val = h_gph(dZ)

        # Multi-scale segmented signatures (roughness at different scales)
        ms_seg = compute_multiscale_seg_sig(spread_bars)

        freq_result = {
            "n_bars": n_bars,
            "n_days": n_days,
            "bars_per_day": round(bars_per_day, 1),
            "ac_lag1": round(ac1, 4),
            "ac_lag5": round(ac5, 4),
            "H_whittle_intraday": round(H_intra, 4) if np.isfinite(H_intra) else None,
            "H_log_qv": round(H_logqv, 4) if np.isfinite(H_logqv) else None,
            "H_seg_sig_w100": round(H_segsig, 4) if np.isfinite(H_segsig) else None,
            "H_dfa": round(H_dfa_val, 4) if np.isfinite(H_dfa_val) else None,
            "H_rs": round(H_rs_val, 4) if np.isfinite(H_rs_val) else None,
            "H_variogram": round(H_vario_val, 4) if np.isfinite(H_vario_val) else None,
            "H_gph": round(H_gph_val, 4) if np.isfinite(H_gph_val) else None,
            "multiscale_seg_sig": ms_seg,
            "K_analysis": {},
        }

        for K in K_VALUES:
            n_episodes = n_bars // K
            if n_episodes < 1:
                continue
            days_per_ep = K / bars_per_day
            ep_ge_hl = days_per_ep >= half_life if np.isfinite(half_life) else None

            stability = per_episode_stability(spread_bars, K)

            k_result = {
                "n_episodes": n_episodes,
                "days_per_episode": round(days_per_ep, 1),
                "episode_ge_halflife": ep_ge_hl,
                **stability,
            }
            freq_result["K_analysis"][f"K={K}"] = k_result

        pair_result["frequencies"][freq] = freq_result

    return pair_result


# ---------------------------------------------------------------------------
# Print comparison table
# ---------------------------------------------------------------------------
def print_comparison(results: dict):
    """Print formatted comparison table across all pairs, freqs, and K values."""

    for pair_name, pr in results.items():
        hl = pr.get("half_life_days")
        hl_str = f"{hl:.1f}" if hl else "N/A"

        print(f"\n{'='*90}")
        print(f"  {pair_name}  |  HL={hl_str}d  |  ADF%={pr.get('rolling_adf_frac_5pct', 0):.1%}  "
              f"|  H(daily)={pr.get('H_daily_whittle', 0):.3f}  |  beta={pr.get('beta_ols', 0):.3f}")
        print(f"{'='*90}")

        # Header
        k_headers = "  ".join(f"{'K='+str(k):>12s}" for k in K_VALUES)
        print(f"\n  {'Freq':<8s} {'Bars/d':>7s} {'AC(1)':>7s} {'H_intra':>8s} | {k_headers}")
        k_subheader = "  ".join(f"{'ep d/ep HL?':>12s}" for _ in K_VALUES)
        print(f"  {'':8s} {'':7s} {'':7s} {'':8s} | {k_subheader}")
        print(f"  {'-'*84}")

        for freq, fr in pr.get("frequencies", {}).items():
            bpd = fr.get("bars_per_day", 0)
            ac1 = fr.get("ac_lag1", 0)
            h_i = fr.get("H_whittle_intraday")
            h_str = f"{h_i:.3f}" if h_i else "N/A"

            k_parts = []
            for K in K_VALUES:
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if ka:
                    nep = ka["n_episodes"]
                    dep = ka["days_per_episode"]
                    hl_flag = "Y" if ka.get("episode_ge_halflife") else "N"
                    if ka.get("episode_ge_halflife") is None:
                        hl_flag = "?"
                    k_parts.append(f"{nep:>3d} {dep:>5.1f} {hl_flag:>2s}")
                else:
                    k_parts.append(f"{'---':>12s}")

            k_str = "  ".join(k_parts)
            print(f"  {freq:<8s} {bpd:>7.1f} {ac1:>7.4f} {h_str:>8s} | {k_str}")

        # H estimator comparison table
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
        header = f"  {'Freq':<8s}"
        for _, name in H_NAMES:
            header += f"  {name:>7s}"
        header += "  | mean   std"
        print(header)
        print(f"  {'-'*80}")

        for freq, fr in pr.get("frequencies", {}).items():
            row = f"  {freq:<8s}"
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

        # Per-episode stability table
        print(f"\n  Per-episode calibration stability (kappa CV / H CV):")
        print(f"  {'Freq':<8s}", end="")
        for K in K_VALUES:
            print(f"  {'K='+str(K):>16s}", end="")
        print()

        for freq, fr in pr.get("frequencies", {}).items():
            print(f"  {freq:<8s}", end="")
            for K in K_VALUES:
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if ka and "kappa_cv" in ka and "H_cv" in ka:
                    print(f"  k={ka['kappa_cv']:.2f} H={ka['H_cv']:.2f}", end="")
                elif ka:
                    print(f"  {'(too few)':>16s}", end="")
                else:
                    print(f"  {'---':>16s}", end="")
            print()

        # Recommendation logic
        print(f"\n  Half-life constraint: episode >= {hl_str} trading days")
        print(f"  Petroleum reference: K=500, 18.1 bars/day, 27.6 days/ep, 89 episodes")

        viable = []
        for freq, fr in pr.get("frequencies", {}).items():
            for K in K_VALUES:
                ka = fr.get("K_analysis", {}).get(f"K={K}")
                if not ka:
                    continue
                if ka.get("episode_ge_halflife") and ka["n_episodes"] >= 30:
                    viable.append((freq, K, ka["n_episodes"], ka["days_per_episode"]))

        if viable:
            print(f"\n  Viable combos (episode >= HL, episodes >= 30):")
            for freq, K, nep, dep in sorted(viable, key=lambda x: -x[2]):
                print(f"    {freq:>6s} K={K:>4d}: {nep:>3d} episodes, {dep:.1f} d/ep")
        else:
            print(f"\n  WARNING: No combo satisfies both episode >= HL and episodes >= 30")
            print(f"  With carry-forward, shorter episodes are acceptable")
            print(f"  Consider: closest to HL with most episodes")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Data-driven granularity and K selection for equity pairs"
    )
    parser.add_argument(
        "--pairs", nargs="*", default=["V_MA", "XLF_VFH"],
        help="Which pairs to sweep (default: V_MA XLF_VFH)",
    )
    parser.add_argument(
        "--data-dir", default="data/equities/processed",
        help="Root directory for processed pair data",
    )
    parser.add_argument(
        "--out-dir", default="results/equities",
        help="Directory for sweep results",
    )
    parser.add_argument(
        "--frequencies", nargs="*", default=["5min", "15min", "30min"],
        help="Frequencies to sweep (default: 5min 15min 30min)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("EQUITY GRANULARITY SWEEP")
    print(f"  Pairs: {args.pairs}")
    print(f"  Frequencies: {args.frequencies}")
    print(f"  K values: {K_VALUES}")
    print("=" * 70)

    results = {}
    for pair in args.pairs:
        pair_dir = os.path.join(args.data_dir, pair)
        if not os.path.exists(os.path.join(pair_dir, "daily.csv")):
            print(f"\n  SKIP {pair}: daily.csv not found in {pair_dir}")
            continue
        results[pair] = sweep_pair(pair, args.data_dir, args.frequencies)

    # Print comparison table
    print_comparison(results)

    # Save JSON
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "granularity_sweep.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nSaved: {out_path}")


if __name__ == "__main__":
    main()
