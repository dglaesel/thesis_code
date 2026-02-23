"""Risk metrics for pathwise evaluation of trading strategies.

Implements cross-sectional Sharpe ratio, per-path max drawdown,
Sortino ratio, and Calmar ratio from Monte Carlo wealth trajectories.
"""

from __future__ import annotations

import numpy as np


def compute_sharpe_ratio(W_T: np.ndarray, T: float = 1.0) -> dict:
    """Cross-sectional Sharpe ratio from per-path terminal wealth.

    Sharpe = mean(W_T) / std(W_T) * sqrt(1/T)

    Args:
        W_T: array of shape [M], per-path terminal wealth
        T: horizon in years (default 1.0)

    Returns:
        dict with keys: sharpe, mean_wt, std_wt, n_paths
    """
    W_T = np.asarray(W_T, dtype=np.float64)
    mean_wt = float(np.mean(W_T))
    std_wt = float(np.std(W_T))
    if std_wt < 1e-15:
        sharpe = float("inf") if mean_wt > 0 else float("-inf") if mean_wt < 0 else 0.0
    else:
        sharpe = mean_wt / std_wt * np.sqrt(1.0 / T)
    return {
        "sharpe": float(sharpe),
        "mean_wt": mean_wt,
        "std_wt": std_wt,
        "n_paths": int(W_T.shape[0]),
    }


def compute_max_drawdown(W_path: np.ndarray) -> dict:
    """Per-path max drawdown from full wealth trajectories.

    MDD_i = max_{0 <= s <= t <= T} (W_i(s) - W_i(t))

    Args:
        W_path: array of shape [M, K+1], full wealth trajectories

    Returns:
        dict with keys: mean_mdd, median_mdd, q95_mdd, max_mdd, std_mdd
    """
    W_path = np.asarray(W_path, dtype=np.float64)
    running_max = np.maximum.accumulate(W_path, axis=1)
    drawdowns = running_max - W_path
    per_path_mdd = np.max(drawdowns, axis=1)
    return {
        "mean_mdd": float(np.mean(per_path_mdd)),
        "median_mdd": float(np.median(per_path_mdd)),
        "q95_mdd": float(np.percentile(per_path_mdd, 95)),
        "max_mdd": float(np.max(per_path_mdd)),
        "std_mdd": float(np.std(per_path_mdd)),
    }


def compute_sortino_ratio(W_T: np.ndarray, T: float = 1.0) -> float:
    """Sortino = mean(W_T) / downside_std(W_T) * sqrt(1/T).

    Downside deviation uses only negative W_T values.
    """
    W_T = np.asarray(W_T, dtype=np.float64)
    neg = W_T[W_T < 0]
    if len(neg) == 0:
        return float("inf")
    downside_std = float(np.sqrt(np.mean(neg ** 2)))
    if downside_std < 1e-15:
        return float("inf")
    return float(np.mean(W_T)) / downside_std * np.sqrt(1.0 / T)


def compute_calmar_ratio(mean_wt: float, mean_mdd: float, T: float = 1.0) -> float:
    """Calmar ratio = annualised return / mean max drawdown."""
    if mean_mdd <= 1e-15:
        return float("inf") if mean_wt > 0 else 0.0
    return (mean_wt / T) / mean_mdd
