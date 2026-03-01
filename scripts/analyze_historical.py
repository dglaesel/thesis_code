"""Aggregate parameter estimates and backtest results across historical pairs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)


def _parse_args():
    p = argparse.ArgumentParser(description="Analyze historical data results.")
    p.add_argument("--results-dir", type=str, default="results/historical")
    p.add_argument("--output-dir", type=str, default="results/analysis")
    return p.parse_args()


def collect_pair_results(results_dir: str) -> dict:
    """Collect parameter estimates and backtest results for all pairs."""
    pairs = {}
    if not os.path.isdir(results_dir):
        return pairs

    for pair_name in os.listdir(results_dir):
        pair_dir = os.path.join(results_dir, pair_name)
        if not os.path.isdir(pair_dir):
            continue

        pair_data = {"name": pair_name}

        # Parameter estimates
        est_path = os.path.join(pair_dir, "parameter_estimates.json")
        if os.path.exists(est_path):
            with open(est_path, "r", encoding="utf-8") as f:
                pair_data["estimates"] = json.load(f)

        # Backtest results
        bt_path = os.path.join(pair_dir, "backtest_results.json")
        if os.path.exists(bt_path):
            with open(bt_path, "r", encoding="utf-8") as f:
                pair_data["backtest"] = json.load(f)

        if len(pair_data) > 1:  # has at least estimates or backtest
            pairs[pair_name] = pair_data

    return pairs


def print_parameter_table(pairs: dict) -> None:
    """Print parameter estimates table."""
    print("\n=== Parameter Estimates ===")
    header = f"{'Pair':<20} {'H_whittle':>9} {'kappa0':>8} {'Dk':>8} {'gamma':>8} {'alpha_cir':>10} {'theta':>8} {'xi':>6} {'coint_p':>8}"
    print(header)
    print("-" * len(header))

    for name, data in sorted(pairs.items()):
        est = data.get("estimates", {})
        print(f"{name:<20} "
              f"{est.get('H_whittle', 'N/A'):>9.4f} "
              f"{est.get('kappa0_estar', 'N/A'):>8.3f} "
              f"{est.get('delta_kappa_estar', 'N/A'):>8.3f} "
              f"{est.get('gamma_estar', 'N/A'):>8.2f} "
              f"{est.get('alpha_cir', 'N/A'):>10.3f} "
              f"{est.get('theta_cir', 'N/A'):>8.5f} "
              f"{est.get('xi_cir', 'N/A'):>6.3f} "
              f"{est.get('coint_pvalue', 'N/A'):>8.4f}")


def print_backtest_table(pairs: dict) -> None:
    """Print backtest results table."""
    print("\n=== Backtest Results (Walk-Forward) ===")
    header = f"{'Pair':<20} {'J_OU':>10} {'J_ZScore':>10} {'J_NoTrade':>10} {'Sharpe_OU':>10}"
    print(header)
    print("-" * len(header))

    for name, data in sorted(pairs.items()):
        bt = data.get("backtest", {}).get("aggregate", {})
        if not bt:
            continue
        print(f"{name:<20} "
              f"{bt.get('J_ou_linear_mean', 0):>10.6f} "
              f"{bt.get('J_zscore_mean', 0):>10.6f} "
              f"{bt.get('J_no_trade_mean', 0):>10.6f} "
              f"{bt.get('lo_sharpe_ou', 0):>10.4f}")


def main():
    args = _parse_args()
    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print(f"[analyze_historical] Collecting results from {args.results_dir}")
    pairs = collect_pair_results(args.results_dir)
    print(f"[analyze_historical] Found {len(pairs)} pairs")

    if not pairs:
        print("[analyze_historical] No results found. Run historical_data.py first.")
        return

    print_parameter_table(pairs)
    print_backtest_table(pairs)

    # Validate estimates
    print("\n=== Parameter Plausibility Checks ===")
    for name, data in sorted(pairs.items()):
        est = data.get("estimates", {})
        H = est.get("H_whittle", None)
        k0 = est.get("kappa0_estar", None)
        issues = []
        if H is not None and (H < 0.05 or H > 0.95):
            issues.append(f"H={H:.3f} outside plausible range [0.05, 0.95]")
        if k0 is not None and k0 <= 0:
            issues.append(f"kappa0={k0:.3f} is non-positive")
        if issues:
            print(f"  {name}: WARNING — {'; '.join(issues)}")
        else:
            print(f"  {name}: OK")

    # Save combined output
    out_path = os.path.join(out_dir, "historical_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    print(f"\n[analyze_historical] Combined results saved to {out_path}")


if __name__ == "__main__":
    main()
