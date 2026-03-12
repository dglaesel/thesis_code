"""Risk and performance metrics.

Extracted from historical_bank_evaluate.py and phase2_train.py.
"""

from __future__ import annotations

import numpy as np

from src.risk_metrics import (
    compute_calmar_ratio,
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_sortino_ratio,
)


def compute_risk_block(W_T: np.ndarray, W_path: np.ndarray, T: float) -> dict:
    """Compute all risk metrics from terminal wealth and wealth paths."""
    sharpe = compute_sharpe_ratio(W_T, T=T)
    mdd = compute_max_drawdown(W_path)
    sortino = float(compute_sortino_ratio(W_T, T=T))
    calmar = float(compute_calmar_ratio(sharpe["mean_wt"], mdd["mean_mdd"], T=T))
    return {
        "sharpe": sharpe["sharpe"],
        "mean_wt": sharpe["mean_wt"],
        "std_wt": sharpe["std_wt"],
        "sortino": sortino,
        "calmar": calmar,
        "mean_mdd": mdd["mean_mdd"],
        "median_mdd": mdd["median_mdd"],
        "q95_mdd": mdd["q95_mdd"],
        "max_mdd": mdd["max_mdd"],
        "std_mdd": mdd["std_mdd"],
    }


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
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014). Returns p-value."""
    from scipy.stats import norm
    if n < 2:
        return 1.0
    e_max_sr = norm.ppf(1 - 1 / n_trials) * (1 - 0.5772 / np.log(n_trials))
    sr_std = 1.0 / np.sqrt(n)
    if sr_std < 1e-10:
        return 1.0
    z = (sr - e_max_sr) / sr_std
    return float(1 - norm.cdf(z))
