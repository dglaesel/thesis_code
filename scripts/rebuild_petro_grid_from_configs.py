#!/usr/bin/env python3
"""Rebuild results/historical/petroleum/param_grid.json from per-gp YAML configs.

Background
----------
The petroleum eval (`scripts/run_eval_1104.py` -> `evaluator_v2.py:755`) reads
the grid file from:

    results/historical/petroleum/param_grid.json

The bank loader uses each grid_point's H to construct the run_dir for the
trained policy. If the grid file at that path is stale (i.e. its H values
don't match the H values training was actually run with), the bank loader
finds zero policies and SignaturePolicyStrategy returns 0 — exactly the
April 1104 eval bug.

The training-time truth is encoded in `config/petroleum_qmax_configs/gp_*.yaml`,
which were generated from the original grid and passed straight to the
training array. Each per-gp config has the full (kappa0, alpha_cir, theta,
xi, H_grid_point) row that the training task used.

This script reads all gp_*.yaml files in config/petroleum_qmax_configs/,
assembles a `param_grid.json` with the same schema the eval expects, and
writes it to results/historical/petroleum/param_grid.json (with a backup
of any existing file).

Read-only with respect to the trained data and the YAML configs. Only
writes the new grid file (and a .bak of the previous one, if any).

Usage
-----
    python scripts/rebuild_petro_grid_from_configs.py
    python scripts/rebuild_petro_grid_from_configs.py --dry-run
    python scripts/rebuild_petro_grid_from_configs.py \
        --configs-dir config/petroleum_qmax_configs \
        --out-path results/historical/petroleum/param_grid.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--configs-dir", default="config/petroleum_qmax_configs",
                   help="Directory containing gp_*.yaml configs.")
    p.add_argument("--out-path",
                   default="results/historical/petroleum/param_grid.json",
                   help="Where to write the rebuilt grid file.")
    p.add_argument("--pair-name", default="petroleum")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be written without touching anything.")
    return p.parse_args()


def load_one_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    tier2 = cfg.get("tier2", {})
    H = cfg.get("H_grid_point")
    if H is None:
        raise ValueError(f"{path}: missing top-level H_grid_point field")
    needed = ("kappa0", "delta_kappa", "gamma", "alpha_cir", "theta", "xi")
    for k in needed:
        if k not in tier2:
            raise ValueError(f"{path}: missing tier2.{k}")
    # Map per-gp YAML field names -> grid_matching.py canonical names
    return {
        "kappa0":      float(tier2["kappa0"]),
        "delta_kappa": float(tier2["delta_kappa"]),
        "gamma":       float(tier2["gamma"]),
        "alpha_cir":   float(tier2["alpha_cir"]),
        "theta_cir":   float(tier2["theta"]),     # YAML "theta" -> grid "theta_cir"
        "xi_cir":      float(tier2["xi"]),        # YAML "xi"    -> grid "xi_cir"
        "H":           float(H),                  # YAML "H_grid_point" -> grid "H"
    }


def main() -> int:
    args = parse_args()
    configs_dir = Path(args.configs_dir)
    out_path = Path(args.out_path)

    if not configs_dir.is_dir():
        print(f"ERROR: {configs_dir} does not exist", file=sys.stderr)
        return 1

    yaml_files = sorted(configs_dir.glob("gp_*.yaml"))
    if not yaml_files:
        print(f"ERROR: no gp_*.yaml files in {configs_dir}", file=sys.stderr)
        return 1
    print(f"[rebuild] found {len(yaml_files)} config files in {configs_dir}")

    grid_points: list[dict] = []
    for yf in yaml_files:
        # Filename: gp_000.yaml -> idx 0
        stem = yf.stem  # "gp_000"
        try:
            idx = int(stem.split("_", 1)[1])
        except (IndexError, ValueError):
            print(f"  SKIP: cannot parse idx from {yf.name}", file=sys.stderr)
            continue
        row = load_one_config(yf)
        row = {"idx": idx, **row}
        grid_points.append(row)

    grid_points.sort(key=lambda r: r["idx"])
    n = len(grid_points)
    print(f"[rebuild] assembled {n} grid points")

    # Sanity print
    print(f"[rebuild] gp_000  H={grid_points[0]['H']:.6f}  "
          f"kappa0={grid_points[0]['kappa0']:.4f}  "
          f"alpha={grid_points[0]['alpha_cir']:.4f}")
    print(f"[rebuild] gp_{n-1:03d}  H={grid_points[-1]['H']:.6f}  "
          f"kappa0={grid_points[-1]['kappa0']:.4f}  "
          f"alpha={grid_points[-1]['alpha_cir']:.4f}")

    payload = {
        "pair_name":     args.pair_name,
        "n_grid_points": n,
        "param_names":   ["kappa0", "delta_kappa", "gamma",
                          "alpha_cir", "theta_cir", "xi_cir", "H"],
        "pca_param_names": ["kappa0", "alpha_cir", "theta_cir", "xi_cir", "H"],
        "fixed_params":  {"delta_kappa": 0.0, "gamma": 50.0},
        "source": "rebuilt from config/petroleum_qmax_configs/gp_*.yaml",
        "grid_points":   grid_points,
    }

    if args.dry_run:
        print(f"[rebuild] DRY RUN — would write {n} points to {out_path}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        bak = out_path.with_suffix(".json.bak")
        shutil.copy2(out_path, bak)
        print(f"[rebuild] backed up existing -> {bak}")

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[rebuild] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
