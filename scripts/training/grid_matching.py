"""PCA grid matching for walk-forward evaluation.

Extracted from historical_bank_evaluate.py.
"""

from __future__ import annotations

import numpy as np


PCA_PARAM_NAMES = ["kappa0", "alpha_cir", "theta_cir", "xi_cir", "H"]


def build_grid_matrix(grid_points: list[dict]) -> np.ndarray:
    """Extract (n_grid, 5) matrix of PCA parameters from grid_points list."""
    rows = []
    for gp in grid_points:
        rows.append([gp[name] for name in PCA_PARAM_NAMES])
    return np.array(rows, dtype=np.float64)


def standardise_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise standardise. Returns (X_std, means, stds)."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    return (X - means) / stds, means, stds


def find_closest_grid_point(
    cal: dict,
    grid_matrix_std: np.ndarray,
    grid_means: np.ndarray,
    grid_stds: np.ndarray,
) -> tuple[int, float, bool]:
    """Find grid point closest to calibration in standardised L2 distance.

    Returns (grid_idx, distance, out_of_bounds).
    """
    # Corrected ensemble: median of 4 classical estimators
    h_vals = [
        cal[k] for k in ("H_dfa", "H_rs", "H_variogram", "H_gph")
        if cal.get(k) is not None and np.isfinite(cal[k]) and 0.05 < cal[k] < 0.95
    ]
    H = float(np.median(h_vals)) if len(h_vals) >= 2 else 0.5

    kappa0 = cal.get("kappa0_structural") or cal.get("kappa0", 5.0)
    alpha_cir = cal.get("alpha_cir_structural") or cal.get("alpha_cir", 3.0)

    vec = np.array([
        kappa0,
        alpha_cir,
        cal.get("theta_cir", 0.04),
        cal.get("xi_cir", 0.30),
        H,
    ], dtype=np.float64)

    vec_std = (vec - grid_means) / grid_stds
    dists = np.linalg.norm(grid_matrix_std - vec_std, axis=1)

    best_idx = int(np.argmin(dists))
    min_dist = float(dists[best_idx])

    grid_min = grid_matrix_std.min(axis=0)
    grid_max = grid_matrix_std.max(axis=0)
    oob = bool(np.any(vec_std < grid_min) or np.any(vec_std > grid_max))

    return best_idx, min_dist, oob


def find_most_recent_cal(
    cal_by_date: dict[str, dict],
    target_date: str,
    all_dates: list[str],
) -> dict | None:
    """Find the most recent calibration on or before target_date."""
    if target_date in cal_by_date:
        return cal_by_date[target_date]
    for d in reversed(all_dates):
        if d <= target_date and d in cal_by_date:
            return cal_by_date[d]
    return None
