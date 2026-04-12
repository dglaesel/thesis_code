"""Parameter estimation and walk-forward backtest on historical spread data.

Input: data/historical/<pair_name>/prices.csv  (columns: date, price1, price2)

Steps: Engle-Granger cointegration, Whittle Hurst estimation, CIR MLE,
ESTAR NLLS, 12-window walk-forward backtest with Lo-corrected Sharpe.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import yaml

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.phase2_core import (
    CIRParams,
    LOGSIG_DIMS,
    Phase2Params,
    build_time_augmented_path,
    compute_logsig_pool,
    compute_windowed_logsig_pool,
    kappa_state,
    rollout_baseline_rule,
    rollout_objective,
    simulate_tier2_spread_paths,
)
from src.policy import DNNPolicy, LinearPolicy
from src.risk_overlay import get_overlay, OVERLAYS


# ---------------------------------------------------------------------------
# Data classes for estimated parameters
# ---------------------------------------------------------------------------

@dataclass
class SpreadEstimates:
    """Estimated parameters from historical spread data."""
    pair_name: str
    # Cointegration
    coint_pvalue: float
    hedge_ratio: float
    # Hurst
    H_sig: float        # signature-based estimator
    H_whittle: float    # exact local Whittle
    # CIR
    alpha_cir: float
    theta_cir: float
    xi_cir: float
    # ESTAR
    kappa0_estar: float
    delta_kappa_estar: float
    gamma_estar: float
    mu_estar: float
    # Spread statistics
    z_mean: float
    z_std: float


# ---------------------------------------------------------------------------
# Step 1: Spread construction
# ---------------------------------------------------------------------------

def load_pair_data(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load prices.csv from *data_dir*.  Returns (dates, price1, price2)."""
    import pandas as pd
    csv_path = os.path.join(data_dir, "prices.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    dates = df["date"].values
    p1 = df["price1"].values.astype(np.float64)
    p2 = df["price2"].values.astype(np.float64)
    return dates, p1, p2


def construct_spread(
    p1: np.ndarray,
    p2: np.ndarray,
    window: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """Construct cointegrated log-price spread via Engle-Granger.

    Spread: Z_t = log(P1_t) - beta * log(P2_t)
    where beta is OLS hedge ratio from regressing log(P1) on log(P2).

    Returns (spread, hedge_ratio, coint_pvalue).
    """
    from statsmodels.tsa.stattools import coint
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    lp1 = np.log(p1)
    lp2 = np.log(p2)

    # Engle-Granger step 1: OLS on log prices
    X = add_constant(lp2)
    model = OLS(lp1, X).fit()
    hedge_ratio = float(model.params[1])
    spread = lp1 - hedge_ratio * lp2

    # Engle-Granger step 2: ADF cointegration test on log prices
    _, pvalue, _ = coint(lp1, lp2)

    return spread, hedge_ratio, float(pvalue)


# ---------------------------------------------------------------------------
# Step 2: Hurst estimation
# ---------------------------------------------------------------------------

def estimate_hurst_whittle(spread: np.ndarray, m: int | None = None) -> float:
    """Exact local Whittle estimator for the Hurst exponent.

    Operates on spread increments (fGn), where the spectral density is
    f(lambda) ~ lambda^{1-2H}.  Previous versions incorrectly applied
    the estimator to spread *levels*, causing H to pin at 0.99 for OU-
    like processes whose level spectrum looks like lambda^{-2}.
    """
    # Work on increments (fractional Gaussian noise)
    dZ = np.diff(spread)
    n = len(dZ)
    if n < 20:
        return np.nan
    if m is None:
        m = int(n ** 0.65)  # bandwidth
    m = min(m, n // 2)

    # Compute periodogram of increments
    x = dZ - dZ.mean()
    periodogram = np.abs(np.fft.rfft(x)[1:]) ** 2 / n

    # Use only first m frequencies
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    I_j = periodogram[:m]

    # Minimize Whittle likelihood: R(d) = log(1/m * sum(lam^(2d) * I)) - 2d/m * sum(log(lam))
    from scipy.optimize import minimize_scalar

    def whittle_obj(d):
        weights = lam ** (2 * d)
        return np.log(np.mean(weights * I_j)) - 2 * d * np.mean(np.log(lam))

    result = minimize_scalar(whittle_obj, bounds=(-0.49, 0.49), method="bounded")
    d_hat = result.x
    H = d_hat + 0.5
    return float(np.clip(H, 0.01, 0.99))


# ---------------------------------------------------------------------------
# Step 3: CIR calibration
# ---------------------------------------------------------------------------

def compute_realized_variance(
    spread: np.ndarray,
    timestamps: np.ndarray,
    rv_window_hours: int = 1,
    return_interval_minutes: int = 5,
) -> np.ndarray:
    """Realized variance from squared returns (daily proxy)."""
    returns = np.diff(spread)
    rv = returns ** 2
    return rv


# ---------------------------------------------------------------------------
# Two-Scale Realized Variance (Zhang, Mykland & Aït-Sahalia, JASA 2005).
# Used by the calibration data prep to denoise daily realized variance
# before it feeds into the CIR exact MLE.
# ---------------------------------------------------------------------------
def compute_daily_tsrv(
    log_returns: np.ndarray,
    K: int = 5,
) -> float:
    """Two-Scale Realized Variance for one trading day's intraday returns.

    Microstructure noise inflates the standard sum-of-squared-returns
    realized variance estimator: each squared return contains a noise
    contribution that does NOT vanish as the sampling frequency
    increases. Zhang, Mykland & Aït-Sahalia (2005) show that combining
    RV computed at TWO sampling frequencies (a "fast" all-bars scale and
    a "slow" subsampled scale) yields a noise-corrected estimator that
    is consistent for the integrated variance:

        TSRV = (1/K) Σ_k RV_slow^(k)  −  (n_bar / n) · RV_fast

    where:
        n           = number of intraday returns
        RV_fast     = Σ r_i² over all returns (the noisy estimator)
        RV_slow^(k) = RV computed on the k-th subsample of every K-th return
                      (k = 0, 1, ..., K−1)
        n_bar       = (n − K + 1) / K = average number of returns per subsample
        K           = number of subsample grids (typical K = 3–10 depending on n)

    The first term is an average over K subsampled grids — the "slow scale"
    where the noise gets diluted. The second term is the bias correction:
    the slow-scale RV is biased upward by `n_bar/n × E[RV_fast]` because the
    additional subsample noise gets averaged in. Subtracting this gives an
    unbiased estimator of the true integrated variance.

    Choosing K
    ----------
    Zhang-Mykland-Aït-Sahalia recommend K such that K ≈ c · n^(2/3) where c
    is a constant determined by the noise-to-signal ratio. For petroleum
    5-min returns over a 7h NYMEX day session (~80-90 returns/day), and
    equities 5-min returns over a 6.5h US equity session (~78 returns/day),
    n^(2/3) ≈ 18-20, so K=5 is a reasonable default. Larger K reduces noise
    bias more aggressively but loses statistical efficiency. Set K via the
    function arg to override.

    Parameters
    ----------
    log_returns : (n,) array of intraday log returns for ONE trading day.
        Must be NaN-free; the caller is responsible for filtering.
    K : int (default 5)
        Number of subsample grids.

    Returns
    -------
    Two-Scale Realized Variance estimate (float, ≥ 0).

    References
    ----------
    Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005). A tale of two
    time scales: determining integrated volatility with noisy
    high-frequency data. Journal of the American Statistical Association
    100(472), 1394-1411.
    """
    r = np.asarray(log_returns, dtype=np.float64)
    n = len(r)

    # Fall back to plain RV when there are too few observations to subsample
    if n < 2 * K:
        return float(np.sum(r * r))

    # Fast scale: sum of all squared returns (the noisy estimator)
    rv_fast = float(np.sum(r * r))

    # Slow scale: average RV over K offset subsamples.
    # We need NON-OVERLAPPING price increments at the slower frequency, so
    # reconstruct cumulative log-prices and take every-K-th increment.
    log_prices = np.concatenate([[0.0], np.cumsum(r)])  # length n + 1

    rv_slow_sum = 0.0
    for k in range(K):
        slow_prices = log_prices[k::K]
        if len(slow_prices) < 2:
            continue
        slow_returns = np.diff(slow_prices)
        rv_slow_sum += float(np.sum(slow_returns * slow_returns))
    rv_slow_avg = rv_slow_sum / K

    # Bias correction: subtract n_bar/n × RV_fast
    n_bar = (n - K + 1) / K
    raw_tsrv = rv_slow_avg - (n_bar / n) * rv_fast

    # ZMA finite-sample correction factor c(K) = 1 / (1 - n_bar/n).
    # This was missing in the first implementation; without it the values
    # are biased low by ~20% but the time-series autocorrelation structure
    # is unaffected (it's a constant scale).
    c_K = 1.0 / (1.0 - n_bar / n) if (1.0 - n_bar / n) > 1e-12 else 1.0
    tsrv = c_K * raw_tsrv

    # TSRV can be slightly negative on degenerate days (very few returns,
    # extreme noise, or near-zero true variance). Floor at 0 — the
    # downstream CIR estimator will treat 0 as the lower bound.
    return float(max(tsrv, 0.0))


# ---------------------------------------------------------------------------
# Spread realized variance (the FUNDAMENTAL fix for the alpha_cir = 200 issue).
#
# The CIR process in our SDE drives the variance of the SPREAD
#     Z_t = log(p_a_t) - alpha_t - beta_t * log(p_b_t)
# whose increment is
#     dZ_t = dlog(p_a_t) - beta_t * dlog(p_b_t)
# (alpha drops out of differences). The previous calibration code fed
# SINGLE-LEG realized variance (rv_HO for petroleum, rv_a for equities)
# to the CIR MLE, which is a model mismatch: single-leg variance includes
# the common-factor component that the hedge cancels. The hedge removes
# the slow-moving common factor, leaving a residual that has different
# (and typically faster + lower-magnitude) dynamics than either leg.
#
# Empirical consequence: theta_cir was being fit to ~0.10-0.13 (the
# annualized variance of HO daily returns) instead of the spread variance
# of ~0.005-0.02 (literature for HO/RB). The MLE absorbed the resulting
# noise as a high alpha (~200), giving a half-life < 1 trading day that
# is physically implausible.
#
# This function computes the spread realized variance from synchronized
# intraday returns of both legs and a per-day hedge ratio beta. The result
# replaces rv_HO / rv_a as the input to the CIR MLE.
# ---------------------------------------------------------------------------

def compute_daily_spread_rv(
    log_returns_a: np.ndarray,
    log_returns_b: np.ndarray,
    trading_dates: np.ndarray,
    beta_by_date: dict,
    min_returns_per_day: int = 30,
) -> "pd.DataFrame":
    """Daily realized variance of the SPREAD process dZ = dlog(p_a) - β·dlog(p_b).

    Parameters
    ----------
    log_returns_a : (n,) intraday log-returns of leg a (e.g. HO or V)
    log_returns_b : (n,) intraday log-returns of leg b (e.g. RB or MA),
        SYNCHRONIZED with log_returns_a (same length, same timestamps)
    trading_dates : (n,) trading-date string per bar (e.g. "2018-01-02")
    beta_by_date : dict mapping date string -> hedge ratio β to use for
        that day. Bars whose date is missing from beta_by_date are dropped.
    min_returns_per_day : minimum bars-with-valid-returns per day to keep.
        Days with fewer valid bars get rv_spread = NaN (matching the
        legacy compute_daily_rv behavior).

    Returns
    -------
    pandas DataFrame with columns:
        trading_date    (string)
        rv_spread       (float)
        n_returns_spread (int)

    Notes
    -----
    - β is held constant within each day (Option B from the design
      discussion). This matches the calibration script's spread definition,
      which uses the most-recent calibration β at each bar BUT only the
      day-start value is used here for simplicity.
    - dZ = dlog(p_a) - β · dlog(p_b). The α (intercept) term drops out of
      differences and never appears in the spread RV calculation.
    - alpha_cir, kappa0, theta_cir, xi_cir of the SPREAD CIR are typically
      5-30x smaller than those of single-leg variance for cointegrated
      pairs because the hedge removes the common factor.
    """
    import pandas as pd  # local import to avoid hard dependency at module load

    r_a = np.asarray(log_returns_a, dtype=np.float64)
    r_b = np.asarray(log_returns_b, dtype=np.float64)
    dates = np.asarray(trading_dates)
    if not (len(r_a) == len(r_b) == len(dates)):
        raise ValueError(
            f"length mismatch: r_a={len(r_a)} r_b={len(r_b)} dates={len(dates)}"
        )

    # Drop bars with NaN in either leg or in the date
    valid = np.isfinite(r_a) & np.isfinite(r_b)
    r_a = r_a[valid]
    r_b = r_b[valid]
    dates = dates[valid]

    out_rows: list[dict] = []
    n_total_days = 0
    n_dropped_no_beta = 0
    n_dropped_too_short = 0

    # Group by trading date (preserve sort order)
    from itertools import groupby
    sort_idx = np.argsort(dates, kind="stable")
    r_a = r_a[sort_idx]
    r_b = r_b[sort_idx]
    dates_sorted = dates[sort_idx]

    for date_str, idx_iter in groupby(range(len(dates_sorted)), key=lambda i: dates_sorted[i]):
        idx = list(idx_iter)
        n_total_days += 1

        # Per-day β lookup. If missing (date predates the first calibration),
        # drop the day.
        beta = beta_by_date.get(str(date_str))
        if beta is None:
            n_dropped_no_beta += 1
            out_rows.append({
                "trading_date": str(date_str),
                "rv_spread": float("nan"),
                "n_returns_spread": int(len(idx)),
            })
            continue

        if len(idx) < min_returns_per_day:
            n_dropped_too_short += 1
            out_rows.append({
                "trading_date": str(date_str),
                "rv_spread": float("nan"),
                "n_returns_spread": int(len(idx)),
            })
            continue

        # Compute spread returns dZ = dlog_a - β · dlog_b
        # for each 5-min bar in this day
        dZ = r_a[idx] - float(beta) * r_b[idx]
        rv_spread = float(np.sum(dZ * dZ))

        out_rows.append({
            "trading_date": str(date_str),
            "rv_spread": rv_spread,
            "n_returns_spread": int(len(idx)),
        })

    print(f"    spread RV: {n_total_days} trading days, "
          f"{n_dropped_no_beta} no-beta, {n_dropped_too_short} too few bars")

    return pd.DataFrame(out_rows)


def compute_block_spread_rv(
    daily_rv_df: "pd.DataFrame",
    rv_col: str = "rv_spread",
    date_col: str = "trading_date",
    block_size: int = 5,
    min_days_per_block: int = 4,
) -> "pd.DataFrame":
    """Aggregate daily spread RV into non-overlapping K-trading-day blocks.

    The fundamental fix for the alpha_cir = 200 issue is to switch the CIR
    MLE input from single-leg RV to spread RV. The SECONDARY fix — needed
    when daily spread RV is still microstructure-noise-contaminated (as
    seen on petroleum 5-min data, where rho_1(rv_spread) = 0.73 instead
    of the literature ~0.85-0.95) — is to aggregate the daily spread RV
    into non-overlapping multi-day blocks. Each block sums dZ^2 over
    `block_size` consecutive trading days, which integrates through
    intra-week microstructure noise without violating the IID-noise
    assumption that killed TSRV (Section 3 of notes/tsrv_failure_analysis.md).

    Parameters
    ----------
    daily_rv_df : DataFrame with daily spread RV. Must contain `date_col`
        and `rv_col`. Order is preserved (the function sorts internally).
    rv_col : column name of the daily spread RV to aggregate (default
        "rv_spread"; the column produced by compute_daily_spread_rv).
    date_col : column name of the per-row trading date.
    block_size : block length in trading days (default 5 = weekly).
    min_days_per_block : minimum number of valid (non-NaN) days in a
        block for the block to be kept. Blocks with fewer valid days
        get rv_spread_{block_size}d = NaN.

    Returns
    -------
    DataFrame with columns
        {date_col}                : trading date (string)
        rv_spread_{block_size}d   : block sum of rv_spread, set on the
                                    LAST date of each non-overlapping block
                                    and NaN elsewhere.
        n_days_{block_size}d      : number of valid days in the block
                                    (0 on non-block-end rows).

    Notes
    -----
    - Blocks are non-overlapping. Trading day i (0-indexed, within the
      sorted unique-date series) belongs to block ⌊i / block_size⌋.
    - For partial blocks (n_valid < block_size but >= min_days_per_block),
      the sum is rescaled by block_size / n_valid so the column has a
      uniform per-block magnitude. This matches the standard HAR-RV
      handling of partial weeks.
    - When this column is consumed by the CIR MLE, the corresponding
      timestep is dt = block_size / 252 (e.g. 5/252 for weekly), and
      the annualisation factor is 252 / block_size (= 50.4 for weekly).
      The calibration scripts auto-detect this column and switch dt
      accordingly.
    """
    import pandas as pd

    block_col = f"rv_spread_{block_size}d"
    n_col = f"n_days_{block_size}d"

    df = daily_rv_df[[date_col, rv_col]].copy()
    df[date_col] = df[date_col].astype(str).str[:10]
    df = df.sort_values(date_col).reset_index(drop=True)

    n = len(df)
    rv = df[rv_col].to_numpy(dtype=float)

    out_block = np.full(n, np.nan, dtype=float)
    out_n = np.zeros(n, dtype=int)

    n_full_blocks = 0
    n_partial_blocks = 0
    n_dropped_blocks = 0

    for start in range(0, n, block_size):
        end = min(start + block_size, n)  # exclusive
        block_rv = rv[start:end]
        valid = block_rv[np.isfinite(block_rv)]
        n_valid = int(len(valid))

        if n_valid < min_days_per_block:
            n_dropped_blocks += 1
            continue

        block_sum = float(np.sum(valid))
        if n_valid < block_size:
            # Rescale partial block to the full block_size equivalent
            block_sum = block_sum * (block_size / float(n_valid))
            n_partial_blocks += 1
        else:
            n_full_blocks += 1

        out_block[end - 1] = block_sum
        out_n[end - 1] = n_valid

    df[block_col] = out_block
    df[n_col] = out_n

    print(f"    block RV (size={block_size}): "
          f"{n_full_blocks} full + {n_partial_blocks} partial = "
          f"{n_full_blocks + n_partial_blocks} kept; "
          f"{n_dropped_blocks} dropped (< {min_days_per_block} valid days)")

    return df[[date_col, block_col, n_col]]


def calibrate_cir_mle(
    rv_series: np.ndarray,
    dt: float = 1.0 / 252,
) -> CIRParams:
    """Calibrate CIR parameters via MLE with non-central chi-squared transition density.

    dV_t = alpha*(theta - V_t)dt + xi*sqrt(V_t)dW_t
    """
    from scipy.optimize import minimize
    from scipy.stats import ncx2

    V = np.maximum(rv_series, 1e-10)
    n = len(V) - 1

    def neg_loglik(params):
        alpha, theta, xi = params
        if alpha <= 0 or theta <= 0 or xi <= 0:
            return 1e10
        # Feller condition check
        if 2 * alpha * theta < xi * xi:
            return 1e10

        exp_adt = math.exp(-alpha * dt)
        c = xi * xi * (1 - exp_adt) / (4 * alpha)
        if c <= 0:
            return 1e10
        df = 4 * alpha * theta / (xi * xi)

        ll = 0.0
        for i in range(n):
            nc = V[i] * exp_adt / c  # non-centrality
            if nc < 0:
                return 1e10
            x = V[i + 1] / c
            if x <= 0:
                return 1e10
            lp = ncx2.logpdf(x, df, nc)
            if not np.isfinite(lp):
                return 1e10
            ll += lp - np.log(c)  # Jacobian for change of variable

        return -ll

    # Initial guess from moments
    V_mean = V.mean()
    V_var = V.var()
    alpha0 = 3.0
    theta0 = V_mean
    xi0 = max(0.1, np.sqrt(2 * alpha0 * V_var / V_mean))

    result = minimize(
        neg_loglik, [alpha0, theta0, xi0],
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )

    alpha, theta, xi = result.x
    return CIRParams(
        alpha_cir=float(max(alpha, 0.1)),
        theta=float(max(theta, 1e-6)),
        xi=float(max(xi, 0.01)),
        V0=float(V[0]),
    )


# ---------------------------------------------------------------------------
# Step 4: ESTAR calibration
# ---------------------------------------------------------------------------

def calibrate_estar(
    spread: np.ndarray,
    dt: float = 1.0 / 252,
) -> tuple[float, float, float, float]:
    """Calibrate ESTAR mean-reversion via concentrated NLLS.

    kappa(z) = kappa0 + delta_kappa * (1 - exp(-gamma * (z - mu)^2))

    Parameters
    ----------
    spread : array of spread values (e.g. hourly log-price spread)
    dt : time between consecutive observations in **annualised** units.
         For hourly bars: dt = 1/(252 * n_bars_per_day).

    Returns (kappa0, delta_kappa, gamma, mu) — all in annualised units.
    """
    from scipy.optimize import minimize

    z = spread
    dz = np.diff(z)
    z_lag = z[:-1]
    mu_est = float(z.mean())

    def residuals(params):
        kappa0, dk, gamma = params
        if kappa0 <= 0 or dk < 0 or gamma <= 0:
            return 1e10
        kap = kappa0 + dk * (1 - np.exp(-gamma * (z_lag - mu_est) ** 2))
        predicted_dz = -kap * (z_lag - mu_est) * dt
        resid = dz - predicted_dz
        return float(np.sum(resid ** 2))

    # Try multiple starting points — kappa0 range depends on dt
    best_rss = 1e20
    best_params = [5.0, 5.0, 50.0]
    for k0 in [2.0, 5.0, 10.0, 20.0]:
        for dk0 in [0.0, 5.0, 10.0]:
            for g0 in [10.0, 50.0, 100.0]:
                try:
                    result = minimize(
                        residuals, [k0, dk0, g0],
                        method="Nelder-Mead",
                        options={"maxiter": 10000},
                    )
                    if result.fun < best_rss:
                        best_rss = result.fun
                        best_params = result.x.tolist()
                except Exception:
                    continue

    kappa0, dk, gamma = best_params
    return (
        float(max(kappa0, 0.1)),
        float(max(dk, 0.0)),
        float(max(gamma, 0.1)),
        mu_est,
    )


# ---------------------------------------------------------------------------
# Step 5-7: Walk-forward backtest
# ---------------------------------------------------------------------------

def lo_corrected_sharpe(returns: np.ndarray, q: int = 5) -> float:
    """Sharpe ratio with Lo (2002) autocorrelation correction."""
    n = len(returns)
    if n < q + 1:
        return 0.0
    mu = returns.mean()
    sigma = returns.std()
    if sigma < 1e-10:
        return 0.0
    sr = mu / sigma

    # Newey-West style autocorrelation correction
    rho_sum = 0.0
    for k in range(1, q + 1):
        rho_k = np.corrcoef(returns[k:], returns[:-k])[0, 1]
        if np.isfinite(rho_k):
            weight = 1 - k / (q + 1)
            rho_sum += weight * rho_k

    correction = 1 + 2 * rho_sum
    if correction <= 0:
        return 0.0
    return float(sr / np.sqrt(correction))


def deflated_sharpe(sr: float, n: int, n_trials: int = 4) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).  Returns p-value."""
    from scipy.stats import norm
    if n < 2:
        return 1.0
    # Expected max SR under null (n_trials independent strategies)
    e_max_sr = norm.ppf(1 - 1 / n_trials) * (1 - 0.5772 / np.log(n_trials))
    sr_std = 1.0 / np.sqrt(n)
    if sr_std < 1e-10:
        return 1.0
    z = (sr - e_max_sr) / sr_std
    return float(1 - norm.cdf(z))


def _compute_multiscale_features(
    Z: torch.Tensor,
    T: float,
    K: int,
    m_max: int,
    N: int,
    windows: list[int],
    iis_method: str = "O",
) -> tuple[np.ndarray, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Compute prefix + windowed log-signature features and norm stats.

    Returns:
        (prefix_feats, window_feats_list, norm_stats)
        - prefix_feats: shape (M, K+1, logsig_dim)
        - window_feats_list: list of shape (M, K+1, logsig_dim), one per window
        - norm_stats: list of (mean, std) for [prefix, w1, w2, ...]
    """
    paths_aug = build_time_augmented_path(Z, T, K)
    prefix = compute_logsig_pool(paths_aug, m_max=m_max, method=iis_method)
    prefix_np = prefix.numpy().astype(np.float32, copy=False)

    norm_stats = []
    # Prefix norm stats
    p_mean = prefix_np.mean(axis=(0, 1)).astype(np.float32)
    p_std = prefix_np.std(axis=(0, 1)).astype(np.float32)
    norm_stats.append((p_mean, p_std))

    window_feats = []
    for w in windows:
        wpool = compute_windowed_logsig_pool(paths_aug, m_max, w, method=iis_method)
        wpool_np = wpool.numpy().astype(np.float32, copy=False)
        w_mean = wpool_np.mean(axis=(0, 1)).astype(np.float32)
        w_std = wpool_np.std(axis=(0, 1)).astype(np.float32)
        norm_stats.append((w_mean, w_std))
        window_feats.append(wpool_np)

    return prefix_np, window_feats, norm_stats


def _assemble_features(
    prefix: np.ndarray,
    window_feats: list[np.ndarray],
    norm_stats: list[tuple[np.ndarray, np.ndarray]],
    dim_n: int,
    idx=None,
) -> torch.Tensor:
    """Normalize and concatenate multi-scale features into a single tensor."""
    parts = []
    all_pools = [prefix] + window_feats
    for i, pool in enumerate(all_pools):
        raw = pool if idx is None else pool[idx]
        raw = raw[:, :, :dim_n].copy()
        mean, std = norm_stats[i]
        raw = (raw - mean[:dim_n]) / (std[:dim_n] + 1e-8)
        parts.append(raw)
    return torch.tensor(np.concatenate(parts, axis=2), dtype=torch.float64)


def _train_signature_policy(
    *,
    Z_sim: torch.Tensor,
    params: Phase2Params,
    N: int,
    arch: str,
    windows: list[int],
    m_max: int,
    num_epochs: int,
    batch_size: int,
    hidden: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[torch.nn.Module, list[tuple[np.ndarray, np.ndarray]]]:
    """Train a signature policy on simulated paths with multi-scale features.

    Returns (trained_policy, norm_stats) where norm_stats can be reused for test.
    """
    dim_n = LOGSIG_DIMS[N]
    n_groups = 1 + len(windows)
    policy_input_dim = n_groups * dim_n

    # Compute multi-scale features from simulated paths
    prefix_np, window_feats, norm_stats = _compute_multiscale_features(
        Z_sim, params.T, params.K, m_max, N, windows,
    )

    # Build policy
    if arch == "adnn":
        policy = DNNPolicy(in_dim=policy_input_dim, hidden=hidden)
    else:
        policy = LinearPolicy(input_dim=policy_input_dim)

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    M_sim = Z_sim.shape[0]
    rng = np.random.default_rng(seed)

    for epoch in range(num_epochs):
        perm = rng.permutation(M_sim)
        for start in range(0, M_sim, batch_size):
            idx = perm[start:start + batch_size]
            feats_batch = _assemble_features(
                prefix_np, window_feats, norm_stats, dim_n, idx=idx,
            )
            Z_batch = Z_sim[idx]
            optimizer.zero_grad()
            J, _ = rollout_objective(
                Z=Z_batch, features=feats_batch, policy=policy, params=params,
            )
            loss = -J.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

    return policy, norm_stats


def walk_forward_backtest(
    spread: np.ndarray,
    estimates: SpreadEstimates,
    config: dict,
    n_windows: int = 12,
    train_sim_M: int = 8192,
    train_epochs: int = 200,
    N: int = 2,
    arch: str = "alin",
    windows: list[int] | None = None,
    hidden: int = 64,
    base_seed: int = 0,
    overlay_name: str = "none",
) -> dict:
    """Walk-forward backtest: simulate-train, real-test over *n_windows* windows.

    Seed convention (consistent with production):
        Per-window simulation seed = base_seed + w_idx * 1000
        Per-window training RNG seed = base_seed + w_idx * 1000 + 999
        CIR offset = config tier2.seed_cir_offset (default 10000)
    """
    n = len(spread)
    window_size = n // n_windows
    if window_size < 10:
        raise ValueError(f"Window size {window_size} too small (n={n}, n_windows={n_windows})")

    p2 = config.get("phase2", {})
    m_max = int(p2.get("m_max", 4))
    K_sim = int(config.get("K", 500))
    T_sim = float(config.get("T", 1.0))
    seed_cir_offset = int(config.get("tier2", {}).get("seed_cir_offset", 10000))
    if windows is None:
        windows = []

    cir_params = CIRParams(
        alpha_cir=estimates.alpha_cir,
        theta=estimates.theta_cir,
        xi=estimates.xi_cir,
        V0=estimates.theta_cir,
    )

    overlay = get_overlay(overlay_name)
    results_by_window = []

    for w_idx in range(n_windows):
        start = w_idx * window_size
        end = min((w_idx + 1) * window_size, n)
        z_test = spread[start:end]
        K_test = len(z_test) - 1

        if K_test < 5:
            continue

        # --- Risk overlay ---
        decision = overlay.evaluate(spread, start)
        overlay_sizing = decision.sizing

        # Build params for real test evaluation
        test_params = Phase2Params(
            sigma_min=0.0, delta_sigma=0.0, beta=1.0,
            kappa0=estimates.kappa0_estar,
            delta_kappa=estimates.delta_kappa_estar,
            gamma_k=estimates.gamma_estar,
            mu=estimates.mu_estar,
            T=K_test / 252.0,
            K=K_test,
            alpha=float(config["alpha"]),
            phi=float(config["phi"]),
            eta=float(config.get("eta", 0.0)),
            c=float(config.get("c", 0.0)),
            v_bar=float(config["v_bar"]),
            Q0=0.0,
        )

        # Reshape test data for rollout
        z_np = z_test.reshape(1, -1).astype(np.float64)

        # --- No-trade baseline (always computed, overlay-independent) ---
        def no_trade_rule(_k, _z, _q):
            return np.zeros_like(_q)

        j_nt, _ = rollout_baseline_rule(Z=z_np, params=test_params, control_rule=no_trade_rule)

        window_result = {
            "window": w_idx,
            "start": start,
            "end": end,
            "K": K_test,
            "J_no_trade": float(j_nt.mean()),
            "overlay_trade": decision.trade,
            "overlay_sizing": decision.sizing,
            "overlay_info": decision.info,
        }

        # If overlay blocks this window, skip all active strategies
        if not decision.trade:
            window_result["J_ou_linear"] = float(j_nt.mean())
            window_result["J_zscore"] = float(j_nt.mean())
            window_result["J_signature"] = float(j_nt.mean())
            print(f"[historical] window {w_idx}: BLOCKED by overlay "
                  f"({overlay_name}, {decision.info})")
            results_by_window.append(window_result)
            continue

        # Apply sizing: scale v_bar for active strategies
        effective_v_bar = float(config["v_bar"]) * overlay_sizing
        sized_params = Phase2Params(
            sigma_min=0.0, delta_sigma=0.0, beta=1.0,
            kappa0=estimates.kappa0_estar,
            delta_kappa=estimates.delta_kappa_estar,
            gamma_k=estimates.gamma_estar,
            mu=estimates.mu_estar,
            T=K_test / 252.0,
            K=K_test,
            alpha=float(config["alpha"]),
            phi=float(config["phi"]),
            eta=float(config.get("eta", 0.0)),
            c=float(config.get("c", 0.0)),
            v_bar=effective_v_bar,
            Q0=0.0,
        )

        # --- Baselines on real data (with overlay-scaled v_bar) ---
        def ou_rule(_k, z_k, q, cz=1.0, cq=0.5):
            return -cz * (z_k - estimates.mu_estar) - cq * q

        j_ou, _ = rollout_baseline_rule(Z=z_np, params=sized_params, control_rule=ou_rule)

        z_std = max(estimates.z_std, 1e-8)
        _mu = estimates.z_mean
        _v_bar_eff = effective_v_bar
        _dt = sized_params.T / sized_params.K

        def zscore_rule(_k, z_k, q, entry=1.5, exit_=0.5):
            score = (z_k - _mu) / z_std
            target = np.where(
                np.abs(score) >= entry, -np.sign(score),
                np.where(np.abs(score) <= exit_, 0.0, q),
            )
            return np.clip((target - q) / _dt, -_v_bar_eff, _v_bar_eff)

        j_zs, _ = rollout_baseline_rule(Z=z_np, params=sized_params, control_rule=zscore_rule)

        window_result["J_ou_linear"] = float(j_ou.mean())
        window_result["J_zscore"] = float(j_zs.mean())

        # --- Signature policy: simulate, train, evaluate ---
        sim_params = Phase2Params(
            sigma_min=0.0, delta_sigma=0.0, beta=1.0,
            kappa0=estimates.kappa0_estar,
            delta_kappa=estimates.delta_kappa_estar,
            gamma_k=estimates.gamma_estar,
            mu=estimates.mu_estar,
            T=T_sim,
            K=K_sim,
            alpha=float(config["alpha"]),
            phi=float(config["phi"]),
            eta=float(config.get("eta", 0.0)),
            c=float(config.get("c", 0.0)),
            v_bar=float(config["v_bar"]),
            Q0=0.0,
        )

        try:
            # Seed convention: base_seed + w_idx * 1000 for simulation,
            # + 999 for training RNG (matches production warm-restart spacing)
            window_seed = base_seed + w_idx * 1000

            _, Z_sim, _ = simulate_tier2_spread_paths(
                H=estimates.H_whittle,
                M=train_sim_M,
                params=sim_params,
                cir_params=cir_params,
                seed=window_seed,
                seed_cir_offset=seed_cir_offset,
                fbm_method="davies-harte",
            )

            policy, norm_stats = _train_signature_policy(
                Z_sim=Z_sim,
                params=sim_params,
                N=N,
                arch=arch,
                windows=windows,
                m_max=m_max,
                num_epochs=train_epochs,
                batch_size=min(1024, train_sim_M),
                hidden=hidden,
                seed=window_seed + 999,
            )

            # Evaluate trained policy on real test data (with overlay-scaled v_bar)
            z_test_torch = torch.from_numpy(z_np)
            dim_n = LOGSIG_DIMS[N]
            test_prefix, test_wfeats, _ = _compute_multiscale_features(
                z_test_torch, sized_params.T, K_test, m_max, N, windows,
            )
            test_features = _assemble_features(
                test_prefix, test_wfeats, norm_stats, dim_n,
            )

            with torch.no_grad():
                j_sig, _ = rollout_objective(
                    Z=z_test_torch, features=test_features,
                    policy=policy, params=sized_params,
                )
            window_result["J_signature"] = float(j_sig.mean())

        except Exception as e:
            print(f"[historical] window {w_idx}: signature policy failed: {e}")
            window_result["J_signature"] = None

        results_by_window.append(window_result)

    return {
        "n_windows": n_windows,
        "window_size": window_size,
        "N": N,
        "arch": arch,
        "windows": windows,
        "overlay": overlay_name,
        "results": results_by_window,
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Historical data pipeline.")
    p.add_argument("--pair-dir", type=str, required=True,
                    help="Directory containing prices.csv for one pair.")
    p.add_argument("--pair-name", type=str, required=True,
                    help="Label for the pair (e.g. 'soybean_crush').")
    p.add_argument("--config", type=str, default="config/default.yaml")
    p.add_argument("--output-dir", type=str, default="results/historical")
    p.add_argument("--n-windows", type=int, default=12)
    p.add_argument("--N", type=int, default=2, choices=[1, 2, 3, 4],
                    help="Log-signature truncation level.")
    p.add_argument("--arch", type=str, default="alin", choices=["alin", "adnn"],
                    help="Policy architecture.")
    p.add_argument("--windows", type=str, default="5,20,50",
                    help="Comma-separated window sizes for multi-scale features.")
    p.add_argument("--train-sim-M", type=int, default=8192,
                    help="Number of simulated paths per walk-forward window.")
    p.add_argument("--train-epochs", type=int, default=200,
                    help="Training epochs per walk-forward window.")
    p.add_argument("--hidden", type=int, default=64,
                    help="DNN hidden layer width.")
    p.add_argument("--seed", type=int, default=0,
                    help="Base random seed (consistent with production seed grid).")
    p.add_argument("--overlay", type=str, default="none",
                    choices=list(OVERLAYS.keys()) + ["all"],
                    help="Risk overlay variant: none (A), rho_gate (B), "
                         "streamlined (C), or 'all' to run all three.")
    return p.parse_args()


def main():
    args = _parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_dir = os.path.join(args.output_dir, args.pair_name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Step 1: Load and construct spread
    print(f"[historical] Loading data from {args.pair_dir}")
    dates, p1, p2 = load_pair_data(args.pair_dir)
    spread, hedge_ratio, coint_pval = construct_spread(p1, p2)
    print(f"[historical] Spread constructed: hedge_ratio={hedge_ratio:.4f}, "
          f"coint_pvalue={coint_pval:.4f}, n={len(spread)}")

    # Step 2: Hurst estimation
    H_whittle = estimate_hurst_whittle(spread)
    H_sig = H_whittle  # placeholder — use signature-based estimator when available
    print(f"[historical] Hurst: H_whittle={H_whittle:.4f}")

    # Step 3: CIR calibration
    rv = compute_realized_variance(spread, dates)
    cir_params = calibrate_cir_mle(rv)
    print(f"[historical] CIR: alpha={cir_params.alpha_cir:.4f}, "
          f"theta={cir_params.theta:.6f}, xi={cir_params.xi:.4f}")

    # Step 4: ESTAR calibration
    kappa0, dk, gamma, mu = calibrate_estar(spread)
    print(f"[historical] ESTAR: kappa0={kappa0:.4f}, delta_kappa={dk:.4f}, "
          f"gamma={gamma:.4f}, mu={mu:.4f}")

    # Collect estimates
    estimates = SpreadEstimates(
        pair_name=args.pair_name,
        coint_pvalue=coint_pval,
        hedge_ratio=hedge_ratio,
        H_sig=H_sig,
        H_whittle=H_whittle,
        alpha_cir=cir_params.alpha_cir,
        theta_cir=cir_params.theta,
        xi_cir=cir_params.xi,
        kappa0_estar=kappa0,
        delta_kappa_estar=dk,
        gamma_estar=gamma,
        mu_estar=mu,
        z_mean=float(spread.mean()),
        z_std=float(spread.std()),
    )

    # Save parameter estimates
    est_path = os.path.join(out_dir, "parameter_estimates.json")
    with open(est_path, "w", encoding="utf-8") as f:
        json.dump(asdict(estimates), f, indent=2)
    print(f"[historical] Estimates saved to {est_path}")

    # Step 5-7: Walk-forward backtest
    windows = sorted(int(w) for w in args.windows.split(",")) if args.windows else []

    overlay_variants = list(OVERLAYS.keys()) if args.overlay == "all" else [args.overlay]

    for ov_name in overlay_variants:
        print(f"\n[historical] Running walk-forward backtest ({args.n_windows} windows), "
              f"N={args.N}, arch={args.arch}, ms_windows={windows}, "
              f"overlay={ov_name}")
        bt_results = walk_forward_backtest(
            spread, estimates, config, n_windows=args.n_windows,
            train_sim_M=args.train_sim_M, train_epochs=args.train_epochs,
            N=args.N, arch=args.arch, windows=windows, hidden=args.hidden,
            base_seed=args.seed, overlay_name=ov_name,
        )

        # Compute aggregate metrics
        if bt_results["results"]:
            j_ou = [w["J_ou_linear"] for w in bt_results["results"]]
            j_zs = [w["J_zscore"] for w in bt_results["results"]]
            j_nt = [w["J_no_trade"] for w in bt_results["results"]]
            j_sig = [w["J_signature"] for w in bt_results["results"]
                     if w.get("J_signature") is not None]
            bt_results["aggregate"] = {
                "J_ou_linear_mean": float(np.mean(j_ou)),
                "J_zscore_mean": float(np.mean(j_zs)),
                "J_no_trade_mean": float(np.mean(j_nt)),
                "lo_sharpe_ou": lo_corrected_sharpe(np.array(j_ou)),
                "lo_sharpe_zscore": lo_corrected_sharpe(np.array(j_zs)),
                "deflated_sharpe_ou": deflated_sharpe(
                    lo_corrected_sharpe(np.array(j_ou)), len(j_ou),
                ),
            }
            if j_sig:
                bt_results["aggregate"]["J_signature_mean"] = float(np.mean(j_sig))
                bt_results["aggregate"]["lo_sharpe_signature"] = lo_corrected_sharpe(
                    np.array(j_sig))
                bt_results["aggregate"]["deflated_sharpe_signature"] = deflated_sharpe(
                    lo_corrected_sharpe(np.array(j_sig)), len(j_sig),
                )

        suffix = f"_overlay_{ov_name}" if len(overlay_variants) > 1 else ""
        bt_path = os.path.join(out_dir, f"backtest_results{suffix}.json")
        with open(bt_path, "w", encoding="utf-8") as f:
            json.dump(bt_results, f, indent=2)
        print(f"[historical] Backtest results saved to {bt_path}")

    print(f"\n[historical] done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
