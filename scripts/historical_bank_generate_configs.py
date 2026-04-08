#!/usr/bin/env python3
"""
Generate per-grid-point YAML configs for historical policy bank training.

Reads param_grid.json (from Phase 3) and a base config template, then writes
one YAML config per grid point with the tier2 parameters overridden.

Usage:
    python scripts/historical_bank_generate_configs.py \
        --grid results/historical/petroleum/param_grid.json \
        --base-config config/historical_bank.yaml \
        --out-dir config/historical_bank_configs/
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-grid-point configs for historical bank training."
    )
    parser.add_argument(
        "--grid", required=True,
        help="Path to param_grid.json from Phase 3.",
    )
    parser.add_argument(
        "--base-config", default="config/historical_bank.yaml",
        help="Base YAML config template.",
    )
    parser.add_argument(
        "--out-dir", default="config/historical_bank_configs/",
        help="Output directory for per-grid-point YAML files.",
    )
    args = parser.parse_args()

    # Load grid
    with open(args.grid, "r", encoding="utf-8") as f:
        grid_data = json.load(f)

    grid_points = grid_data["grid_points"]
    n_grid = len(grid_points)
    print(f"Loaded {n_grid} grid points from {args.grid}")

    # Load base config
    with open(args.base_config, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    for gp in grid_points:
        idx = gp["idx"]
        cfg = copy.deepcopy(base_config)

        # Override parameters from grid point
        if "tier2" in cfg:
            # Petroleum / equities: CIR stochastic volatility
            cfg["tier2"]["kappa0"] = gp["kappa0"]
            cfg["tier2"]["delta_kappa"] = gp["delta_kappa"]
            cfg["tier2"]["gamma"] = gp["gamma"]
            cfg["tier2"]["alpha_cir"] = gp["alpha_cir"]
            cfg["tier2"]["theta"] = gp["theta_cir"]
            cfg["tier2"]["xi"] = gp["xi_cir"]
            cfg["tier2"]["V0"] = gp["theta_cir"]  # V0 = long-run variance
        elif "vol_32" in cfg:
            # Crypto: 3/2 stochastic volatility (CIR-equivalent mapping)
            cfg["calibration"]["kappa0_floor"] = min(gp["kappa0"], cfg["calibration"].get("kappa0_floor", 0.5))
            cfg["calibration"]["delta_kappa"] = gp["delta_kappa"]
            cfg["calibration"]["gamma"] = gp["gamma"]
            cfg["vol_32"]["alpha_cir"] = gp["alpha_cir"]
            cfg["vol_32"]["theta_cir"] = gp["theta_cir"]
            cfg["vol_32"]["xi_cir"] = gp["xi_cir"]
        else:
            # Fallback: create tier2 section
            cfg["tier2"] = {
                "kappa0": gp["kappa0"],
                "delta_kappa": gp["delta_kappa"],
                "gamma": gp["gamma"],
                "alpha_cir": gp["alpha_cir"],
                "theta": gp["theta_cir"],
                "xi": gp["xi_cir"],
                "V0": gp["theta_cir"],
            }

        # Store grid point H for training script
        cfg["H_grid_point"] = gp["H"]

        out_path = os.path.join(args.out_dir, f"gp_{idx:03d}.yaml")
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"Written {n_grid} configs to {args.out_dir}")


if __name__ == "__main__":
    main()
