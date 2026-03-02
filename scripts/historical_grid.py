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
PARAM_NAMES = [
    "kappa0", "delta_kappa", "gamma",
    "alpha_cir", "theta_cir", "xi_cir", "H",
]

# Bounds: (min, max) per parameter
PARAM_BOUNDS = {
    "kappa0":      (0.5, 30.0),
    "delta_kappa": (0.0, 30.0),
    "gamma":       (1.0, 200.0),
    "alpha_cir":   (0.1, 30.0),
    "theta_cir":   (1e-6, 0.5),
    "xi_cir":      (0.01, 2.0),
    "H":           (0.05, 0.95),
}


def load_is_calibrations(results_dir: str, pair_name: str, is_cutoff: str = "2018-01-01"):
    """Load IS-period calibration vectors from calibrations.json."""
    path = os.path.join(results_dir, pair_name, "calibrations.json")
    with open(path) as f:
        data = json.load(f)

    rows = []
    for cal in data["calibrations"]:
        if cal["date"] >= is_cutoff:
            continue
        # Skip rows with missing H
        if cal["H_whittle"] is None:
            continue
        rows.append([
            cal["kappa0"],
            cal["delta_kappa"],
            cal["gamma"],
            cal["alpha_cir"],
            cal["theta_cir"],
            cal["xi_cir"],
            cal["H_whittle"],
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
) -> tuple[np.ndarray, dict]:
    """PCA + LHS grid construction.

    Parameters
    ----------
    X : (n_days, 7) IS calibration matrix
    n_grid : number of grid points (default: max(50, 10*d_eff))
    var_threshold : cumulative variance threshold for PCA
    margin_frac : safety margin on PC ranges (fraction)
    seed : RNG seed for LHS

    Returns
    -------
    grid_7d : (n_grid, 7) grid in original parameter space
    info : dict with PCA diagnostics
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from scipy.stats.qmc import LatinHypercube

    n_samples, n_dim = X.shape
    assert n_dim == len(PARAM_NAMES)

    # --- Standardise ---
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    # --- PCA ---
    pca = PCA()
    X_pc = pca.fit_transform(X_std)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    d_eff = int(np.searchsorted(cumvar, var_threshold) + 1)
    d_eff = min(d_eff, n_dim)
    print(f"  PCA: d_eff={d_eff}, cumulative variance={cumvar[d_eff-1]:.4f}")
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

    # --- Inverse transform: PC -> standardised -> original ---
    # Pad with zeros for dimensions beyond d_eff
    lhs_full = np.zeros((n_grid, n_dim))
    lhs_full[:, :d_eff] = lhs_pc

    grid_std = pca.inverse_transform(lhs_full)
    grid_7d = scaler.inverse_transform(grid_std)

    # --- Clip to physical constraints ---
    for j, name in enumerate(PARAM_NAMES):
        lo, hi = PARAM_BOUNDS[name]
        grid_7d[:, j] = np.clip(grid_7d[:, j], lo, hi)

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
        print(f"\n  IS parameter ranges:")
        for j, name in enumerate(PARAM_NAMES):
            vals = X[:, j]
            print(f"    {name:15s}: mean={vals.mean():.4f}  "
                  f"std={vals.std():.4f}  "
                  f"[{np.percentile(vals, 5):.4f}, {np.percentile(vals, 95):.4f}]")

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
