#!/usr/bin/env python3
"""Grid construction for crypto pairs — thin wrapper around historical_grid.py.

Reads crypto calibrations.json (which has 'timestamp' instead of 'date' and
3/2 vol params instead of CIR), calls the same PCA + LHS grid builder.

Usage:
    python scripts/crypto_grid.py \
        --pair BTC_ETH \
        --results-dir results/crypto --out-dir results/crypto \
        --is-cutoff 2023-01-01
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from historical_grid import (
    PCA_PARAM_NAMES,
    PARAM_NAMES,
    build_grid,
)


def load_is_calibrations_crypto(
    results_dir: str, pair_name: str, is_cutoff: str = "2023-01-01"
):
    """Load IS-period calibration vectors from crypto calibrations.json.

    Crypto calibrations use 'timestamp' (not 'date') and may have CIR or 3/2
    vol params. We extract the 5 PCA params: kappa0, alpha_cir, theta_cir,
    xi_cir, H. For 3/2 model, we map: alpha_cir = alpha_32, theta_cir =
    alpha_32/beta_32 (stationary mean of V), xi_cir = xi_32.
    """
    path = os.path.join(results_dir, pair_name, "calibrations.json")
    with open(path) as f:
        data = json.load(f)

    cals = data if isinstance(data, list) else data.get("calibrations", data)

    rows = []
    for cal in cals:
        # Date handling: crypto uses 'timestamp', petroleum/equities use 'date'
        ts = cal.get("date") or cal.get("timestamp", "")
        date_str = str(ts)[:10]
        if date_str >= is_cutoff:
            continue

        # H: median of 4 classical estimators
        h_vals = [
            cal[k] for k in ("H_dfa", "H_rs", "H_variogram", "H_gph")
            if cal.get(k) is not None and np.isfinite(cal[k]) and 0.05 < cal[k] < 0.95
        ]
        if len(h_vals) < 2:
            continue
        H = float(np.median(h_vals))

        kappa0 = cal.get("kappa0")
        if kappa0 is None:
            continue

        # Vol params: prefer CIR; fall back to 3/2 mapping
        if cal.get("alpha_cir") is not None:
            alpha_cir = cal["alpha_cir"]
            theta_cir = cal["theta_cir"]
            xi_cir = cal["xi_cir"]
        elif cal.get("alpha_32") is not None:
            # 3/2 -> CIR-equivalent: E[V] = alpha_32/beta_32
            alpha_cir = cal["alpha_32"]
            beta_32 = cal.get("beta_32", 10.0)
            theta_cir = alpha_cir / max(beta_32, 0.01)
            xi_cir = cal.get("xi_32", 0.1)
        else:
            continue

        rows.append([kappa0, alpha_cir, theta_cir, xi_cir, H])

    X = np.array(rows) if rows else np.empty((0, 5))
    print(f"  Loaded {len(X)} IS calibration vectors from {path}")
    return X


def main():
    parser = argparse.ArgumentParser(
        description="Build PCA+LHS parameter grid from crypto IS calibrations"
    )
    parser.add_argument("--pair", required=True, help="Pair name, e.g. BTC_ETH")
    parser.add_argument("--results-dir", default="results/crypto")
    parser.add_argument("--out-dir", default="results/crypto")
    parser.add_argument("--is-cutoff", default="2023-01-01",
                        help="IS/OOS split date (default: 2023-01-01)")
    parser.add_argument("--n-grid", type=int, default=None)
    parser.add_argument("--var-threshold", type=float, default=0.90)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Grid construction: {args.pair} (crypto)")
    print(f"{'='*60}")

    X = load_is_calibrations_crypto(args.results_dir, args.pair, args.is_cutoff)
    if len(X) < 20:
        print(f"  SKIP: only {len(X)} IS samples (need >= 20)")
        sys.exit(0)

    # IS parameter summary
    print(f"\n  IS parameter ranges:")
    for j, name in enumerate(PCA_PARAM_NAMES):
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

    # Save
    pair_out = os.path.join(args.out_dir, args.pair)
    os.makedirs(pair_out, exist_ok=True)

    grid_points = []
    for i in range(n_grid):
        point = {"idx": i}
        for j, name in enumerate(PARAM_NAMES):
            point[name] = round(float(grid_7d[i, j]), 6)
        grid_points.append(point)

    output = {
        "pair_name": args.pair,
        "asset_class": "crypto",
        "is_cutoff": args.is_cutoff,
        "n_grid_points": n_grid,
        "d_effective": info["d_effective"],
        "explained_variance": info["explained_variance"],
        "param_names": PARAM_NAMES,
        "pca_param_names": info["pca_param_names"],
        "fixed_params": info["fixed_params"],
        "eigenvalues": [round(v, 6) for v in info["eigenvalues"]],
        "n_feller_fix": info["n_feller_fix"],
        "grid_points": grid_points,
    }

    out_path = os.path.join(pair_out, "param_grid.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved {out_path}")


if __name__ == "__main__":
    main()
