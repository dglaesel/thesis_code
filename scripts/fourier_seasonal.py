#!/usr/bin/env python3
"""
Fourier seasonal decomposition for commodity/equity spreads.

Fits harmonic components to capture seasonal patterns in the spread,
then removes them to produce a deseasonalized series for improved
cointegration testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit_fourier_seasonal(
    spread: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex,
    n_harmonics: int,
    period_days: int = 252,
) -> dict:
    """Fit Fourier harmonics to a spread time series.

    Parameters
    ----------
    spread : 1-D array of spread values (hourly or daily).
    dates : corresponding datetime-like array (used to compute fractional
        year position via ordinal day differences).
    n_harmonics : number of Fourier harmonics (e.g. 2 or 3).
    period_days : period in *trading* days (252 for annual).

    Returns
    -------
    dict with keys:
        coefficients  -- OLS coefficient vector (intercept + cos/sin pairs)
        fitted_seasonal -- fitted seasonal component (same length as spread)
        residual      -- deseasonalized spread (spread - fitted_seasonal)
        r_squared     -- R^2 of the Fourier regression
        n_harmonics   -- echo of input
        period_days   -- echo of input
    """
    spread = np.asarray(spread, dtype=np.float64)
    n = len(spread)
    if n < 2 * n_harmonics + 1:
        raise ValueError(
            f"Need at least {2 * n_harmonics + 1} observations for "
            f"{n_harmonics} harmonics, got {n}."
        )

    # Convert dates to ordinal days and compute fractional position in period
    dates = pd.DatetimeIndex(dates)
    ordinals = np.array([d.toordinal() for d in dates], dtype=np.float64)
    t = ordinals - ordinals[0]  # days since start

    # Build design matrix: [1, cos(2pi*1*t/P), sin(2pi*1*t/P), ...]
    X = np.ones((n, 1 + 2 * n_harmonics), dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * t / period_days
        X[:, 2 * k - 1] = np.cos(angle)
        X[:, 2 * k] = np.sin(angle)

    # OLS fit: beta = (X'X)^{-1} X'y
    beta, residuals_ss, _, _ = np.linalg.lstsq(X, spread, rcond=None)
    fitted = X @ beta
    resid = spread - fitted

    # R^2
    ss_tot = np.sum((spread - np.mean(spread)) ** 2)
    ss_res = np.sum(resid ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "coefficients": beta,
        "fitted_seasonal": fitted,
        "residual": resid,
        "r_squared": float(r_squared),
        "n_harmonics": n_harmonics,
        "period_days": period_days,
    }


def deseasonalize(
    spread: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex,
    n_harmonics_list: list[int] | None = None,
) -> dict:
    """Fit multiple harmonic orders and return deseasonalized series for each.

    Parameters
    ----------
    spread : 1-D spread array.
    dates : corresponding datetime-like array.
    n_harmonics_list : list of harmonic counts to try (default [2, 3]).

    Returns
    -------
    dict keyed by n_harmonics, e.g.::

        {2: {"spread_deseas": array, "fit_result": dict},
         3: {"spread_deseas": array, "fit_result": dict}}
    """
    if n_harmonics_list is None:
        n_harmonics_list = [2, 3]

    results: dict[int, dict] = {}
    for nh in n_harmonics_list:
        try:
            fit = fit_fourier_seasonal(spread, dates, n_harmonics=nh)
            results[nh] = {
                "spread_deseas": fit["residual"],
                "fit_result": fit,
            }
        except ValueError as exc:
            results[nh] = {
                "spread_deseas": None,
                "fit_result": {"error": str(exc)},
            }
    return results


def plot_seasonal(
    spread: np.ndarray,
    seasonal: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex,
    pair_name: str,
    out_path: str,
) -> None:
    """Save a two-panel figure: spread + seasonal overlay, deseasonalized.

    Parameters
    ----------
    spread : raw spread values.
    seasonal : fitted seasonal component (same length as spread).
    dates : datetime index for x-axis.
    pair_name : label for the figure title.
    out_path : path for the saved PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = pd.DatetimeIndex(dates)
    deseas = np.asarray(spread, dtype=np.float64) - np.asarray(
        seasonal, dtype=np.float64
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: spread + seasonal overlay
    ax = axes[0]
    ax.plot(dates, spread, linewidth=0.7, label="Spread", color="steelblue")
    ax.plot(
        dates,
        seasonal,
        linewidth=1.5,
        label="Fourier seasonal",
        color="orangered",
        alpha=0.85,
    )
    ax.set_ylabel("Spread")
    ax.set_title(f"{pair_name} -- Fourier Seasonal Decomposition")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Bottom: deseasonalized
    ax = axes[1]
    ax.plot(dates, deseas, linewidth=0.7, color="seagreen")
    ax.set_ylabel("Deseasonalized spread")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
