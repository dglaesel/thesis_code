#!/usr/bin/env python3
"""Screen equity pair candidates: download via yfinance, compute rolling OLS
spread with alpha+beta, run mean-reversion diagnostics.

Pairs from Tier 1-4 of other_pairs_candidates.md (excluding Tier 5 borderline).

Usage:
    python scripts/experimental/screen_equity_pairs.py
"""
import os
import sys
import json
import math
import warnings
warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    import numpy as np
    import pandas as pd
    from scipy import stats
    from statsmodels.tsa.stattools import adfuller, coint
except ImportError as e:
    print(f"Missing dependency: {e}")
    sys.exit(1)


PAIRS = [
    # Tier 1: Structural twins
    ("GOOG", "GOOGL", "Tier1", "Class-share twin"),
    ("SPY", "IVV", "Tier1", "Duplicate index ETF"),
    ("BRK-B", "BRK-A", "Tier1", "Class-share (asym)"),
    # Tier 2: Same-basket ETFs
    ("HYG", "JNK", "Tier2", "HY credit ETFs"),
    ("IYR", "VNQ", "Tier2", "REIT ETFs"),
    ("XLK", "VGT", "Tier2", "Tech ETFs"),
    # Tier 3: Crack-spread equity analogs
    ("VLO", "MPC", "Tier3", "Refiner duopoly"),
    ("OXY", "XOM", "Tier3", "Energy E&P vs major"),
    # Tier 4: Sector pairs with short half-lives
    ("DHI", "LEN", "Tier4", "Homebuilders"),
    ("AMAT", "LRCX", "Tier4", "Semi-cap equipment"),
    ("TJX", "ROST", "Tier4", "Off-price retail"),
    ("HD", "LOW", "Tier4", "Home improvement"),
    ("KO", "PEP", "Tier4", "Beverages"),
    ("CSX", "NSC", "Tier4", "Eastern rails"),
]

# Reference: petroleum HO/RB and V/MA known values
REF = {
    "HO/RB (petro)": {"autocorr": -0.295, "VR5": 0.703, "half_life": 3.2},
    "V/MA (failed)": {"autocorr": -0.095, "VR5": 0.703, "half_life": 3.2},
}

START = "2015-01-01"
END = "2025-12-31"
OOS_START = "2021-01-01"
WINDOW = 252


def download_pair(a, b):
    """Download daily adjusted close for both tickers."""
    tickers = [a, b]
    data = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data
    # Ensure both columns exist
    for t in tickers:
        if t not in close.columns:
            return None
    return close[[a, b]].dropna()


def rolling_ols_spread(close_a, close_b, window=252):
    """Compute Z = log(A) - alpha - beta*log(B) with rolling OLS."""
    lp_a = np.log(close_a)
    lp_b = np.log(close_b)
    n = len(lp_a)

    alphas = np.full(n, np.nan)
    betas = np.full(n, np.nan)
    spreads = np.full(n, np.nan)

    for end_idx in range(window, n):
        y = lp_a[end_idx - window:end_idx]
        x = lp_b[end_idx - window:end_idx]
        X = np.column_stack([np.ones(window), x])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        alpha, beta = coef[0], coef[1]
        alphas[end_idx] = alpha
        betas[end_idx] = beta
        spreads[end_idx] = lp_a[end_idx] - alpha - beta * lp_b[end_idx]

    return spreads, alphas, betas


def diagnostics(z):
    """Compute mean-reversion diagnostics on a spread array."""
    result = {}

    # ADF
    try:
        adf_s, adf_p = adfuller(z, maxlag=int(np.sqrt(len(z))))[:2]
        result["adf_stat"] = round(adf_s, 4)
        result["adf_pvalue"] = round(adf_p, 6)
    except:
        result["adf_stat"] = None
        result["adf_pvalue"] = None

    # Variance ratios
    dz = np.diff(z)
    var1 = np.var(dz)
    for q in [5, 10, 20]:
        if len(z) > q + 10 and var1 > 1e-20:
            dz_q = z[q:] - z[:-q]
            result[f"VR_{q}"] = round(np.var(dz_q) / q / var1, 4)
        else:
            result[f"VR_{q}"] = None

    # Half-life
    z_lag = z[:-1] - z.mean()
    if np.std(z_lag) > 1e-12:
        beta_ar = np.polyfit(z_lag, dz, 1)[0]
        result["ar1"] = round(beta_ar, 4)
        result["half_life"] = round(-np.log(2) / beta_ar, 1) if beta_ar < 0 else float("inf")
    else:
        result["ar1"] = 0
        result["half_life"] = float("inf")

    # dZ autocorrelation
    if len(dz) > 3:
        result["dz_autocorr"] = round(float(np.corrcoef(dz[:-1], dz[1:])[0, 1]), 4)
    else:
        result["dz_autocorr"] = None

    # Rolling ADF 126d
    n_tests = 0
    n_reject = 0
    for start in range(0, len(z) - 126 + 1, 21):
        chunk = z[start:start + 126]
        try:
            _, p = adfuller(chunk, maxlag=int(np.sqrt(len(chunk))))[:2]
            n_tests += 1
            if p < 0.05:
                n_reject += 1
        except:
            pass
    result["rolling_adf_126d_pct"] = round(100 * n_reject / n_tests, 1) if n_tests > 0 else None

    result["z_std"] = round(z.std(), 6)
    result["n"] = len(z)

    return result


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
                           "notes")

    print("=" * 100)
    print(" EQUITY PAIR SCREENING — Rolling OLS Spread with alpha+beta")
    print("=" * 100)
    print()

    all_results = []

    for a, b, tier, desc in PAIRS:
        label = f"{a}/{b}"
        print(f"--- {label} ({tier}: {desc}) ---")

        close = download_pair(a, b)
        if close is None:
            print(f"  FAILED to download {a} or {b}")
            all_results.append({"pair": label, "tier": tier, "desc": desc, "error": "download_failed"})
            continue

        print(f"  Downloaded: {len(close)} days, {close.index[0].date()} to {close.index[-1].date()}")

        # Compute rolling OLS spread
        spreads, alphas, betas = rolling_ols_spread(close[a].values, close[b].values, WINDOW)

        # OOS slice
        oos_mask = np.array(close.index >= OOS_START)
        valid_mask = np.isfinite(spreads)
        oos_idx = np.where(oos_mask & valid_mask)[0]

        if len(oos_idx) < 100:
            print(f"  Too few OOS points: {len(oos_idx)}")
            all_results.append({"pair": label, "tier": tier, "desc": desc, "error": "too_few_oos"})
            continue

        z_oos = spreads[oos_idx]
        beta_oos = betas[oos_idx]

        # Diagnostics
        diag = diagnostics(z_oos)
        diag["pair"] = label
        diag["tier"] = tier
        diag["desc"] = desc
        diag["beta_mean"] = round(np.nanmean(beta_oos), 4)
        diag["beta_std"] = round(np.nanstd(beta_oos), 4)
        diag["oos_days"] = len(oos_idx)

        # Engle-Granger on raw log prices
        oos_close = close[oos_mask].dropna()
        try:
            t_stat, p_val, _ = coint(np.log(oos_close[a].values), np.log(oos_close[b].values))
            diag["eg_pvalue"] = round(p_val, 4)
        except:
            diag["eg_pvalue"] = None

        all_results.append(diag)

        vr5 = diag.get("VR_5", "?")
        hl = diag.get("half_life", "?")
        ac = diag.get("dz_autocorr", "?")
        print(f"  OOS: {diag['oos_days']}d  VR(5)={vr5}  HL={hl}d  dZ_ac={ac}  "
              f"ADF_p={diag.get('adf_pvalue','?')}  beta={diag['beta_mean']}+/-{diag['beta_std']}")
        print()

    # Summary table
    print()
    print("=" * 100)
    print(" SUMMARY (sorted by dZ autocorrelation, more negative = better)")
    print("=" * 100)
    print()

    valid = [r for r in all_results if "error" not in r and r.get("dz_autocorr") is not None]
    valid.sort(key=lambda r: r.get("dz_autocorr", 0))

    print(f"{'Pair':<15s} {'Tier':<6s} {'VR(5)':>7s} {'HL(d)':>7s} {'dZ_ac':>7s} {'ADF_p':>8s} "
          f"{'EG_p':>7s} {'roll126':>8s} {'beta_m':>7s} {'beta_s':>7s} {'Verdict':>10s}")
    print("-" * 100)

    for r in valid:
        vr5 = r.get("VR_5", 0) or 0
        hl = r.get("half_life", 999)
        ac = r.get("dz_autocorr", 0) or 0
        adf_p = r.get("adf_pvalue", 1) or 1
        eg_p = r.get("eg_pvalue", 1) or 1
        roll = r.get("rolling_adf_126d_pct", 0) or 0

        # Verdict
        if vr5 < 0.80 and hl < 10 and ac < -0.05:
            verdict = "PROMISING"
        elif vr5 < 0.90 and hl < 20:
            verdict = "MAYBE"
        else:
            verdict = "WEAK"

        hl_str = f"{hl:.1f}" if hl < 999 else "inf"

        print(f"{r['pair']:<15s} {r['tier']:<6s} {vr5:>7.4f} {hl_str:>7s} {ac:>7.4f} {adf_p:>8.4f} "
              f"{eg_p:>7.4f} {roll:>7.1f}% {r['beta_mean']:>7.4f} {r['beta_std']:>7.4f} {verdict:>10s}")

    # Reference lines
    print()
    print("  Reference: HO/RB petroleum  VR(5)=0.703  HL=3.2d  dZ_ac=-0.295")
    print("  Reference: V/MA (failed)    VR(5)=0.703  HL=3.2d  dZ_ac=-0.095")

    # Save
    out_path = os.path.join(out_dir, "equity_pairs_screening_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
