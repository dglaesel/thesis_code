#!/usr/bin/env python3
"""
Screening diagnostics for pairs trading candidates.

Comprehensive battery of H estimators, hedge ratio analysis,
mean-reversion tests, and volatility clustering diagnostics.
Used by equity screening and crypto screening pipelines.
"""
from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

# ---------------------------------------------------------------------------
# Lazy imports from codebase modules (deferred to avoid import-time failures
# when optional dependencies like iisignature are absent).
# ---------------------------------------------------------------------------

# Tier 2 polynomial coefficients (highest degree first, np.polyval convention)
_LOG_QV_COEFFS_T2 = np.array([0.000231, 0.001720, -0.078662, 0.233155])
_SEG_SIG_W100_COEFFS_T2 = np.array([0.002104, 0.030056, -0.031219, -0.224082])


# ============================================================================
# H estimation suite
# ============================================================================

def hurst_log_qv(spread: np.ndarray) -> float:
    """H estimate from log quadratic variation (cubic poly, Tier 2 coeffs)."""
    from historical_h_comparison import estimate_H_log_qv
    return float(estimate_H_log_qv(np.asarray(spread, dtype=np.float64),
                                    _LOG_QV_COEFFS_T2))


def hurst_seg_sig_w100(spread: np.ndarray) -> float:
    """H estimate from segmented log-signature, W=100 (Tier 2 coeffs)."""
    from historical_h_comparison import estimate_H_seg_sig_w100
    return float(estimate_H_seg_sig_w100(np.asarray(spread, dtype=np.float64),
                                          _SEG_SIG_W100_COEFFS_T2))


def hurst_seg_sig_multi(
    spread: np.ndarray,
    windows: list[int] | None = None,
) -> dict:
    """Multi-window segmented log-signature H estimates.

    For each window W: partition the spread into W segments, sum absolute
    Levy areas (level-2 log-signature component [e_0, e_1]) across segments,
    then map log(sum) -> H via the Tier 2 cubic polynomial.

    Parameters
    ----------
    spread : 1-D spread array (levels, not increments).
    windows : list of segment counts (default [5, 10, 20, 50, 100]).

    Returns
    -------
    dict with per-window raw Levy-area sums, estimated H values, and an
    overall median H.
    """
    try:
        import iisignature
    except ImportError:
        return {"error": "iisignature not available"}

    if windows is None:
        windows = [5, 10, 20, 50, 100]

    spread = np.asarray(spread, dtype=np.float64)
    n = len(spread)
    t = np.linspace(0.0, 1.0, n)
    path = np.column_stack([t, spread])
    s_prep = iisignature.prepare(2, 2)

    per_window: dict[int, dict] = {}
    h_values: list[float] = []

    for W in windows:
        ws = n // W
        if ws < 2:
            per_window[W] = {"levy_area_sum": np.nan, "H": np.nan}
            continue

        acc = 0.0
        for seg in range(W):
            i0 = seg * ws
            i1 = min(i0 + ws, n - 1) + 1
            ls = iisignature.logsig(path[i0:i1], s_prep)
            acc += abs(ls[2])

        if acc <= 0:
            per_window[W] = {"levy_area_sum": 0.0, "H": np.nan}
            continue

        H_est = float(np.clip(
            np.polyval(_SEG_SIG_W100_COEFFS_T2, np.log(acc)), 0.05, 0.95
        ))
        per_window[W] = {"levy_area_sum": float(acc), "H": H_est}
        h_values.append(H_est)

    return {
        "per_window": per_window,
        "median_H": float(np.median(h_values)) if h_values else np.nan,
    }


def hurst_whittle(spread: np.ndarray) -> float:
    """H estimate via exact local Whittle MLE on spread levels."""
    from historical_data import estimate_hurst_whittle
    return float(estimate_hurst_whittle(np.asarray(spread, dtype=np.float64)))


def hurst_dfa(spread: np.ndarray) -> float:
    """H estimate via Detrended Fluctuation Analysis on spread increments."""
    from h_estimator_worker import dfa_estimate
    dZ = np.diff(np.asarray(spread, dtype=np.float64))
    return float(dfa_estimate(dZ))


def hurst_rs(spread: np.ndarray) -> float:
    """H estimate via Rescaled Range (R/S) analysis on spread increments."""
    from h_estimator_worker import rs_estimate
    dZ = np.diff(np.asarray(spread, dtype=np.float64))
    return float(rs_estimate(dZ))


def hurst_variogram(spread: np.ndarray) -> float:
    """H estimate via variogram on spread increments."""
    from h_estimator_worker import variogram_estimate
    dZ = np.diff(np.asarray(spread, dtype=np.float64))
    return float(variogram_estimate(dZ))


def hurst_gph(spread: np.ndarray) -> float:
    """H estimate via Geweke-Porter-Hudak log-periodogram regression."""
    from h_estimator_worker import gph_estimate
    dZ = np.diff(np.asarray(spread, dtype=np.float64))
    return float(gph_estimate(dZ))


def hurst_all(spread: np.ndarray) -> dict:
    """Run ALL H estimators and return summary statistics.

    Returns
    -------
    dict with individual estimator values, summary stats (mean_H, median_H,
    std_H), and recommended_H (median of whittle, dfa, variogram -- the most
    robust trio for real-world data).
    """
    spread = np.asarray(spread, dtype=np.float64)

    estimators = {
        "log_qv": hurst_log_qv,
        "seg_sig_w100": hurst_seg_sig_w100,
        "whittle": hurst_whittle,
        "dfa": hurst_dfa,
        "rs": hurst_rs,
        "variogram": hurst_variogram,
        "gph": hurst_gph,
    }

    results: dict = {}
    all_h: list[float] = []

    for name, fn in estimators.items():
        try:
            h = fn(spread)
        except Exception as exc:
            h = np.nan
            results[f"{name}_error"] = str(exc)
        results[name] = float(h)
        if np.isfinite(h):
            all_h.append(h)

    if all_h:
        results["mean_H"] = float(np.mean(all_h))
        results["median_H"] = float(np.median(all_h))
        results["std_H"] = float(np.std(all_h))
    else:
        results["mean_H"] = np.nan
        results["median_H"] = np.nan
        results["std_H"] = np.nan

    # Recommended: median of the three most robust estimators
    robust = [results.get(k, np.nan) for k in ("whittle", "dfa", "variogram")]
    robust_finite = [v for v in robust if np.isfinite(v)]
    results["recommended_H"] = (
        float(np.median(robust_finite)) if robust_finite else np.nan
    )

    return results


# ============================================================================
# Hedge ratio analysis
# ============================================================================

def hedge_ratio_ols_rolling(
    lp1: np.ndarray,
    lp2: np.ndarray,
    window: int = 252,
) -> dict:
    """Rolling OLS hedge ratio (with intercept).

    Parameters
    ----------
    lp1, lp2 : log-prices of asset 1 and asset 2.
    window : rolling window size in observations.

    Returns
    -------
    dict with beta_series, mean, std, range, cv (coefficient of variation).
    """
    lp1 = np.asarray(lp1, dtype=np.float64)
    lp2 = np.asarray(lp2, dtype=np.float64)
    n = len(lp1)
    if n < window:
        raise ValueError(
            f"Series length {n} < window {window}; cannot compute rolling OLS."
        )

    beta_series = np.full(n, np.nan)
    for i in range(window - 1, n):
        y = lp1[i - window + 1 : i + 1]
        x = lp2[i - window + 1 : i + 1]
        X = np.column_stack([np.ones(window), x])
        coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        beta_series[i] = coefs[1]

    valid = beta_series[~np.isnan(beta_series)]
    mean_beta = float(np.mean(valid))
    std_beta = float(np.std(valid))
    return {
        "beta_series": beta_series,
        "mean": mean_beta,
        "std": std_beta,
        "range": (float(np.min(valid)), float(np.max(valid))),
        "cv": std_beta / abs(mean_beta) if abs(mean_beta) > 1e-15 else np.nan,
    }


def hedge_ratio_kalman(
    lp1: np.ndarray,
    lp2: np.ndarray,
    delta: float = 1e-4,
) -> dict:
    """Kalman-filter hedge ratio.

    Parameters
    ----------
    lp1, lp2 : log-prices.
    delta : state noise variance (controls adaptiveness).

    Returns
    -------
    dict with beta_series, P_series, mean, std, range.
    """
    from historical_bias_corrections import kalman_hedge_ratio

    lp1 = np.asarray(lp1, dtype=np.float64)
    lp2 = np.asarray(lp2, dtype=np.float64)

    beta_series, P_series = kalman_hedge_ratio(lp1, lp2, delta=delta)
    valid = beta_series[~np.isnan(beta_series)]
    return {
        "beta_series": beta_series,
        "P_series": P_series,
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "range": (float(np.min(valid)), float(np.max(valid))),
    }


def hedge_ratio_comparison(
    lp1: np.ndarray,
    lp2: np.ndarray,
) -> dict:
    """Run both OLS-rolling and Kalman hedge ratios and compare.

    Returns
    -------
    dict with ols, kalman results + correlation and mean divergence
    over the overlapping valid window.
    """
    ols_res = hedge_ratio_ols_rolling(lp1, lp2)
    kal_res = hedge_ratio_kalman(lp1, lp2)

    # Align on valid entries from both
    b_ols = ols_res["beta_series"]
    b_kal = kal_res["beta_series"]
    valid_mask = ~np.isnan(b_ols) & ~np.isnan(b_kal)

    if valid_mask.sum() >= 3:
        corr = float(np.corrcoef(b_ols[valid_mask], b_kal[valid_mask])[0, 1])
        mean_div = float(np.mean(np.abs(b_ols[valid_mask] - b_kal[valid_mask])))
    else:
        corr = np.nan
        mean_div = np.nan

    return {
        "ols": ols_res,
        "kalman": kal_res,
        "correlation": corr,
        "mean_divergence": mean_div,
    }


# ============================================================================
# Other diagnostics
# ============================================================================

def unit_root_each_leg(
    p1: np.ndarray,
    p2: np.ndarray,
) -> dict:
    """ADF on log-levels and first differences for each leg.

    Both legs should be I(1): levels non-stationary, differences stationary.

    Returns
    -------
    dict with leg1_level, leg1_diff, leg2_level, leg2_diff, each containing
    stat, pvalue, reject_5pct.
    """
    from statsmodels.tsa.stattools import adfuller

    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    def _adf_summary(series: np.ndarray) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = adfuller(series, maxlag=None, autolag="AIC")
        return {
            "stat": float(result[0]),
            "pvalue": float(result[1]),
            "reject_5pct": bool(result[1] < 0.05),
        }

    lp1 = np.log(np.maximum(p1, 1e-10))
    lp2 = np.log(np.maximum(p2, 1e-10))

    return {
        "leg1_level": _adf_summary(lp1),
        "leg1_diff": _adf_summary(np.diff(lp1)),
        "leg2_level": _adf_summary(lp2),
        "leg2_diff": _adf_summary(np.diff(lp2)),
    }


def halflife_mean_reversion(spread: np.ndarray) -> dict:
    """Half-life of mean reversion from AR(1) fit.

    Z_t = c + rho * Z_{t-1} + eps
    halflife = -log(2) / log(|rho|)

    Returns
    -------
    dict with rho, halflife_bars, halflife_days (assumes daily), se_rho.
    """
    spread = np.asarray(spread, dtype=np.float64)
    n = len(spread)
    if n < 3:
        return {"rho": np.nan, "halflife_bars": np.nan,
                "halflife_days": np.nan, "se_rho": np.nan}

    y = spread[1:]
    X = np.column_stack([np.ones(n - 1), spread[:-1]])
    coefs, residuals_ss, _, _ = np.linalg.lstsq(X, y, rcond=None)
    rho = float(coefs[1])

    # Standard error of rho
    fitted = X @ coefs
    resid = y - fitted
    sigma2 = float(np.sum(resid ** 2) / max(n - 3, 1))
    XtX_inv = np.linalg.inv(X.T @ X)
    se_rho = float(np.sqrt(sigma2 * XtX_inv[1, 1]))

    abs_rho = abs(rho)
    if abs_rho >= 1.0 or abs_rho < 1e-15:
        hl = np.inf
    else:
        hl = -math.log(2) / math.log(abs_rho)

    return {
        "rho": rho,
        "halflife_bars": float(hl),
        "halflife_days": float(hl),  # caller may adjust for intraday data
        "se_rho": se_rho,
    }


def rolling_adf_fraction(
    spread: np.ndarray,
    window: int = 252,
) -> dict:
    """Rolling ADF test: fraction of windows rejecting at 5% and 10%.

    Returns
    -------
    dict with fraction_5pct, fraction_10pct, n_windows.
    """
    from statsmodels.tsa.stattools import adfuller

    spread = np.asarray(spread, dtype=np.float64)
    n = len(spread)
    if n < window:
        return {"fraction_5pct": np.nan, "fraction_10pct": np.nan,
                "n_windows": 0}

    reject_5 = 0
    reject_10 = 0
    n_windows = 0

    for i in range(window - 1, n):
        chunk = spread[i - window + 1 : i + 1]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = adfuller(chunk, maxlag=None, autolag="AIC")
            pval = result[1]
            if pval < 0.05:
                reject_5 += 1
            if pval < 0.10:
                reject_10 += 1
            n_windows += 1
        except Exception:
            continue

    return {
        "fraction_5pct": reject_5 / n_windows if n_windows > 0 else np.nan,
        "fraction_10pct": reject_10 / n_windows if n_windows > 0 else np.nan,
        "n_windows": n_windows,
    }


def cir_vol_clustering(daily_rv: np.ndarray) -> dict:
    """AR(1) persistence on log(daily realized variance).

    Measures volatility clustering strength via the autoregressive coefficient
    and half-life of log-RV.

    Returns
    -------
    dict with rho, halflife, r_squared, mean_log_rv, std_log_rv.
    """
    daily_rv = np.asarray(daily_rv, dtype=np.float64)
    log_rv = np.log(np.maximum(daily_rv, 1e-10))

    n = len(log_rv)
    if n < 3:
        return {"rho": np.nan, "halflife": np.nan, "r_squared": np.nan,
                "mean_log_rv": np.nan, "std_log_rv": np.nan}

    y = log_rv[1:]
    X = np.column_stack([np.ones(n - 1), log_rv[:-1]])
    coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    rho = float(coefs[1])

    fitted = X @ coefs
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    abs_rho = abs(rho)
    if abs_rho >= 1.0 or abs_rho < 1e-15:
        hl = np.inf
    else:
        hl = -math.log(2) / math.log(abs_rho)

    return {
        "rho": rho,
        "halflife": float(hl),
        "r_squared": float(r_sq),
        "mean_log_rv": float(np.mean(log_rv)),
        "std_log_rv": float(np.std(log_rv)),
    }


# ============================================================================
# Master orchestrator
# ============================================================================

def full_screening(
    p1: np.ndarray,
    p2: np.ndarray,
    daily_rv: np.ndarray | None = None,
    dates: np.ndarray | pd.DatetimeIndex | None = None,
) -> dict:
    """Run the complete screening battery on a pair of price series.

    Parameters
    ----------
    p1, p2 : raw price series (not log).
    daily_rv : optional daily realized variance series (for vol clustering).
    dates : optional datetime array (currently unused but reserved for
        seasonal decomposition integration).

    Returns
    -------
    dict with keys: hurst, hedge_ratios, unit_roots, halflife, rolling_adf,
    and optionally vol_clustering.
    """
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    # Construct spread via OLS on log-prices
    lp1 = np.log(np.maximum(p1, 1e-10))
    lp2 = np.log(np.maximum(p2, 1e-10))

    X = np.column_stack([np.ones(len(lp2)), lp2])
    coefs, _, _, _ = np.linalg.lstsq(X, lp1, rcond=None)
    hedge_beta = float(coefs[1])
    spread = lp1 - hedge_beta * lp2

    results: dict = {
        "spread_hedge_ratio": hedge_beta,
    }

    # H estimation
    try:
        results["hurst"] = hurst_all(spread)
    except Exception as exc:
        results["hurst"] = {"error": str(exc)}

    # Hedge ratio analysis
    try:
        results["hedge_ratios"] = hedge_ratio_comparison(lp1, lp2)
    except Exception as exc:
        results["hedge_ratios"] = {"error": str(exc)}

    # Unit root tests
    try:
        results["unit_roots"] = unit_root_each_leg(p1, p2)
    except Exception as exc:
        results["unit_roots"] = {"error": str(exc)}

    # Half-life
    try:
        results["halflife"] = halflife_mean_reversion(spread)
    except Exception as exc:
        results["halflife"] = {"error": str(exc)}

    # Rolling ADF
    try:
        results["rolling_adf"] = rolling_adf_fraction(spread)
    except Exception as exc:
        results["rolling_adf"] = {"error": str(exc)}

    # Volatility clustering (if RV provided)
    if daily_rv is not None:
        try:
            results["vol_clustering"] = cir_vol_clustering(daily_rv)
        except Exception as exc:
            results["vol_clustering"] = {"error": str(exc)}

    return results
