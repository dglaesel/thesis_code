#!/usr/bin/env python3
"""
Grid construction for historical study policy bank.

Takes rolling calibration output (from historical_calibrate.py), performs
PCA on IS-period parameter trajectories, then builds an LHS grid in the
reduced PC space and maps back to physical parameters.

Steps:
  1. Load IS calibrations (date < 2018-01-01)
  2. Build 7D vectors: (kappa0, delta_kappa, gamma, alpha_cir, theta_cir, xi_cir, H)
  3. Standardise → PCA, keep d_eff components (>90% cumulative variance)
  4. LHS in PC space with 15% safety margin
  5. Inverse-transform to 7D, clip to physical constraints
  6. Save grid JSON

Usage:
  python scripts/historical_grid.py \
      --results-dir results/historical --out-dir results/historical
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Physical constraints
# ---------------------------------------------------------------------------
# Grid columns: all 7 parameters in the output
PARAM_NAMES = [
    "kappa0", "delta_kappa", "gamma",
    "alpha_cir", "theta_cir", "xi_cir", "H",
]

# PCA columns: only the parameters that vary across calibration windows.
# delta_kappa and gamma require far more data than 60-day windows to identify
# (ESTAR nonlinearity is weak per-window); they are set to fixed defaults.
PCA_PARAM_NAMES = ["kappa0", "alpha_cir", "theta_cir", "xi_cir", "H"]
FIXED_PARAMS = {"delta_kappa": 0.0, "gamma": 50.0}

# Fallback bounds: (min, max) per parameter — all annualised units
# Used only when no IS calibration data is available for data-driven bounds.
PARAM_BOUNDS = {
    "kappa0":      (0.5, 30.0),
    "delta_kappa": (0.0, 50.0),
    "gamma":       (0.1, 500.0),
    "alpha_cir":   (0.5, 20.0),
    "theta_cir":   (1e-4, 1.0),       # annualised variance (√θ ∈ [0.01, 1.0])
    "xi_cir":      (0.01, 5.0),       # annualised vol-of-vol
    "H":           (0.05, 0.95),
}


def compute_data_driven_bounds(
    X: np.ndarray,
    margin_frac: float = 0.20,
) -> dict[str, tuple[float, float]]:
    """Compute per-parameter bounds from IS calibration data.

    Uses [P1 - margin*(P99-P1), P99 + margin*(P99-P1)] then clips to
    physical constraints (positivity, Hurst in (0,1), etc.).
    """
    physical_floor = {
        "kappa0": 0.5, "alpha_cir": 0.1, "theta_cir": 1e-4,
        "xi_cir": 0.01, "H": 0.05,
    }
    physical_ceil = {
        "kappa0": 200.0, "alpha_cir": 100.0, "theta_cir": 5.0,
        "xi_cir": 15.0, "H": 0.95,
    }
    bounds = {}
    for j, name in enumerate(PCA_PARAM_NAMES):
        p1 = float(np.percentile(X[:, j], 1))
        p99 = float(np.percentile(X[:, j], 99))
        span = p99 - p1
        lo = p1 - margin_frac * span
        hi = p99 + margin_frac * span
        lo = max(lo, physical_floor[name])
        hi = min(hi, physical_ceil[name])
        bounds[name] = (lo, hi)
    # Fixed params keep default bounds
    for name in FIXED_PARAMS:
        bounds[name] = PARAM_BOUNDS[name]
    return bounds


def load_is_calibrations(results_dir: str, pair_name: str, is_cutoff: str = "2018-01-01"):
    """Load IS-period calibration vectors from calibrations.json.

    Returns (n_days, 5) matrix with columns matching PCA_PARAM_NAMES:
      [kappa0, alpha_cir, theta_cir, xi_cir, H]

    Uses corrected H ensemble: median of {H_dfa, H_rs, H_variogram, H_gph}.
    Requires at least 2 valid estimators per calibration window.
    """
    path = os.path.join(results_dir, pair_name, "calibrations.json")
    with open(path) as f:
        data = json.load(f)

    rows = []
    for cal in data["calibrations"]:
        if cal["date"] >= is_cutoff:
            continue
        # Corrected ensemble: median of 4 classical estimators
        h_vals = [
            cal[k] for k in ("H_dfa", "H_rs", "H_variogram", "H_gph")
            if cal.get(k) is not None and np.isfinite(cal[k]) and 0.05 < cal[k] < 0.95
        ]
        if len(h_vals) < 2:
            continue
        H = float(np.median(h_vals))
        # Prefer structural (bias-corrected) fields when available
        kappa0 = cal.get("kappa0_structural") or cal["kappa0"]
        alpha_cir = cal.get("alpha_cir_structural") or cal["alpha_cir"]
        rows.append([
            kappa0,
            alpha_cir,
            cal["theta_cir"],
            cal["xi_cir"],
            H,
        ])

    X = np.array(rows)
    print(f"  Loaded {len(X)} IS calibration vectors from {path}")
    return X


def build_grid(
    X: np.ndarray,
    n_grid: int | None = None,
    var_threshold: float = 0.90,
    margin_frac: float = 0.15,
    seed: int = 42,
    bounds_override: dict[str, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, dict]:
    """PCA + LHS grid construction on calibrated parameters.

    Runs PCA on the 5D varying parameters (PCA_PARAM_NAMES), then maps back
    to the full 7D output (PARAM_NAMES) by inserting fixed defaults for
    delta_kappa and gamma.

    Parameters
    ----------
    X : (n_days, 5) IS calibration matrix (columns = PCA_PARAM_NAMES)
    n_grid : number of grid points (default: max(50, 10*d_eff))
    var_threshold : cumulative variance threshold for PCA
    margin_frac : safety margin on PC ranges (fraction)
    seed : RNG seed for LHS
    bounds_override : per-parameter (min, max) bounds; if None, uses
        data-driven bounds computed from X

    Returns
    -------
    grid_7d : (n_grid, 7) grid in full parameter space (PARAM_NAMES order)
    info : dict with PCA diagnostics
    """
    if bounds_override is None:
        bounds_override = compute_data_driven_bounds(X, margin_frac=0.20)
        print(f"  Data-driven bounds:")
        for name in PCA_PARAM_NAMES:
            lo, hi = bounds_override[name]
            print(f"    {name:15s}: [{lo:.4f}, {hi:.4f}]")
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from scipy.stats.qmc import LatinHypercube

    n_samples, n_pca_dim = X.shape
    assert n_pca_dim == len(PCA_PARAM_NAMES), \
        f"Expected {len(PCA_PARAM_NAMES)} columns, got {n_pca_dim}"

    # --- Standardise ---
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    # --- PCA ---
    pca = PCA()
    X_pc = pca.fit_transform(X_std)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    d_eff = int(np.searchsorted(cumvar, var_threshold) + 1)
    d_eff = min(d_eff, n_pca_dim)
    print(f"  PCA: d_eff={d_eff}/{n_pca_dim}, cumulative variance={cumvar[d_eff-1]:.4f}")
    print(f"  Eigenvalue spectrum: {pca.explained_variance_ratio_[:d_eff+1].round(4)}")

    # --- LHS in PC space ---
    if n_grid is None:
        n_grid = max(50, 10 * d_eff)

    X_pc_reduced = X_pc[:, :d_eff]
    pc_min = X_pc_reduced.min(axis=0)
    pc_max = X_pc_reduced.max(axis=0)
    pc_range = pc_max - pc_min

    # Add safety margin
    pc_min_ext = pc_min - margin_frac * pc_range
    pc_max_ext = pc_max + margin_frac * pc_range

    sampler = LatinHypercube(d=d_eff, seed=seed)
    lhs_unit = sampler.random(n=n_grid)  # (n_grid, d_eff) in [0,1]

    # Scale to extended PC range
    lhs_pc = pc_min_ext + lhs_unit * (pc_max_ext - pc_min_ext)

    # --- Inverse transform: PC -> standardised -> original (5D) ---
    lhs_full = np.zeros((n_grid, n_pca_dim))
    lhs_full[:, :d_eff] = lhs_pc

    grid_std = pca.inverse_transform(lhs_full)
    grid_5d = scaler.inverse_transform(grid_std)

    # Clip PCA dimensions to bounds
    for j, name in enumerate(PCA_PARAM_NAMES):
        lo, hi = bounds_override.get(name, PARAM_BOUNDS[name])
        grid_5d[:, j] = np.clip(grid_5d[:, j], lo, hi)

    # --- Assemble full 7D grid (PARAM_NAMES order) ---
    grid_7d = np.zeros((n_grid, len(PARAM_NAMES)))
    for j, name in enumerate(PARAM_NAMES):
        if name in FIXED_PARAMS:
            grid_7d[:, j] = FIXED_PARAMS[name]
        else:
            pca_idx = PCA_PARAM_NAMES.index(name)
            grid_7d[:, j] = grid_5d[:, pca_idx]

    # Enforce Feller condition: 2*alpha*theta > xi^2
    alpha_idx = PARAM_NAMES.index("alpha_cir")
    theta_idx = PARAM_NAMES.index("theta_cir")
    xi_idx = PARAM_NAMES.index("xi_cir")

    n_feller_fix = 0
    for i in range(n_grid):
        alpha = grid_7d[i, alpha_idx]
        theta = grid_7d[i, theta_idx]
        xi = grid_7d[i, xi_idx]
        if 2 * alpha * theta <= xi * xi:
            # Reduce xi to satisfy Feller
            xi_max = np.sqrt(2 * alpha * theta * 0.95)  # 5% safety
            grid_7d[i, xi_idx] = max(0.01, xi_max)
            n_feller_fix += 1

    if n_feller_fix > 0:
        print(f"  Feller fix applied to {n_feller_fix}/{n_grid} grid points")

    info = {
        "n_is_samples": n_samples,
        "n_pca_dims": n_pca_dim,
        "pca_param_names": PCA_PARAM_NAMES,
        "fixed_params": FIXED_PARAMS,
        "d_effective": d_eff,
        "explained_variance": round(float(cumvar[d_eff - 1]), 4),
        "eigenvalues": pca.explained_variance_ratio_.tolist(),
        "cumulative_variance": cumvar.tolist(),
        "pc_range_min": pc_min.tolist(),
        "pc_range_max": pc_max.tolist(),
        "margin_frac": margin_frac,
        "n_feller_fix": n_feller_fix,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_std": scaler.scale_.tolist(),
    }

    return grid_7d, info


def main():
    parser = argparse.ArgumentParser(
        description="Build PCA+LHS parameter grid from IS calibrations"
    )
    parser.add_argument("--results-dir", default="results/historical")
    parser.add_argument("--out-dir", default="results/historical")
    parser.add_argument("--n-grid", type=int, default=None,
                        help="Number of grid points (default: max(50, 10*d_eff))")
    parser.add_argument("--var-threshold", type=float, default=0.90,
                        help="Cumulative variance threshold for PCA")
    parser.add_argument("--margin", type=float, default=0.15,
                        help="Safety margin on PC ranges")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = ["petroleum"]

    for pair_name in pairs:
        print(f"\n{'='*60}")
        print(f"Grid construction: {pair_name}")
        print(f"{'='*60}")

        cal_path = os.path.join(args.results_dir, pair_name, "calibrations.json")
        if not os.path.exists(cal_path):
            print(f"  SKIP: {cal_path} not found")
            continue

        X = load_is_calibrations(args.results_dir, pair_name)
        if len(X) < 20:
            print(f"  SKIP: only {len(X)} IS samples (need >= 20)")
            continue

        # IS parameter summary
        print(f"\n  IS parameter ranges (PCA dimensions):")
        for j, name in enumerate(PCA_PARAM_NAMES):
            vals = X[:, j]
            print(f"    {name:15s}: mean={vals.mean():.4f}  "
                  f"std={vals.std():.4f}  "
                  f"[{np.percentile(vals, 5):.4f}, {np.percentile(vals, 95):.4f}]")
        print(f"  Fixed parameters:")
        for name, val in FIXED_PARAMS.items():
            print(f"    {name:15s}: {val}")

        grid_7d, info = build_grid(
            X,
            n_grid=args.n_grid,
            var_threshold=args.var_threshold,
            margin_frac=args.margin,
            seed=args.seed,
        )

        n_grid = len(grid_7d)
        print(f"\n  Grid: {n_grid} points, d_eff={info['d_effective']}, "
              f"var={info['explained_variance']:.4f}")

        # Grid summary
        print(f"\n  Grid parameter ranges:")
        for j, name in enumerate(PARAM_NAMES):
            vals = grid_7d[:, j]
            print(f"    {name:15s}: mean={vals.mean():.4f}  "
                  f"[{vals.min():.4f}, {vals.max():.4f}]")

        # Save
        pair_out = os.path.join(args.out_dir, pair_name)
        os.makedirs(pair_out, exist_ok=True)

        grid_points = []
        for i in range(n_grid):
            point = {"idx": i}
            for j, name in enumerate(PARAM_NAMES):
                point[name] = round(float(grid_7d[i, j]), 6)
            grid_points.append(point)

        output = {
            "pair_name": pair_name,
            "n_grid_points": n_grid,
            "d_effective": info["d_effective"],
            "explained_variance": info["explained_variance"],
            "param_names": PARAM_NAMES,
            "pca_param_names": info["pca_param_names"],
            "fixed_params": info["fixed_params"],
            "eigenvalues": [round(v, 6) for v in info["eigenvalues"]],
            "cumulative_variance": [round(v, 6) for v in info["cumulative_variance"]],
            "n_feller_fix": info["n_feller_fix"],
            "grid_points": grid_points,
        }

        out_path = os.path.join(pair_out, "param_grid.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\n  Saved {out_path}")


if __name__ == "__main__":
    main()
