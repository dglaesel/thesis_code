"""Filtration equality analysis (P7): Delta_gap convergence as K -> infty."""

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
    p = argparse.ArgumentParser(description="Analyze filtration equality experiments (P7).")
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--runs-root", type=str, default="results/phase2/runs")
    p.add_argument("--output-dir", type=str, default="results/analysis")
    p.add_argument("--K-values", type=str, default="200,500,1000,2000",
                    help="Comma-separated K values to analyze.")
    return p.parse_args()


def collect_filtration_results(runs_root: str, run_id: str, K_values: list[int]) -> dict:
    """Collect standard vs oracle results for each K value."""
    results = {}

    for K in K_values:
        filt_run_id = f"{run_id}_filtK{K}"
        tier2_root = os.path.join(runs_root, filt_run_id, "tier_T2")
        if not os.path.isdir(tier2_root):
            print(f"[analyze_filtration] Tier 2 dir not found for K={K}: {tier2_root}")
            continue

        standard_runs = []
        oracle_runs = []

        for dirpath, _dirs, files in os.walk(tier2_root):
            if "summary.json" not in files:
                continue
            summary_path = os.path.join(dirpath, "summary.json")
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

            if summary.get("oracle", False):
                oracle_runs.append(summary)
            else:
                standard_runs.append(summary)

        results[K] = {
            "standard": standard_runs,
            "oracle": oracle_runs,
        }

    return results


def compute_delta_gap(results: dict) -> dict:
    """Compute Delta_gap = J_oracle - J_standard for each K."""
    analysis = {}

    for K, data in sorted(results.items()):
        std_J = [r["test_metrics"]["J"] for r in data["standard"] if "test_metrics" in r]
        orc_J = [r["test_metrics"]["J"] for r in data["oracle"] if "test_metrics" in r]

        if not std_J or not orc_J:
            continue

        std_mean = float(np.mean(std_J))
        orc_mean = float(np.mean(orc_J))
        delta_gap = orc_mean - std_mean

        analysis[K] = {
            "K": K,
            "n_standard": len(std_J),
            "n_oracle": len(orc_J),
            "J_standard_mean": std_mean,
            "J_standard_std": float(np.std(std_J)),
            "J_oracle_mean": orc_mean,
            "J_oracle_std": float(np.std(orc_J)),
            "delta_gap": delta_gap,
            "delta_gap_pct": 100 * delta_gap / abs(std_mean) if abs(std_mean) > 1e-10 else 0.0,
        }

    return analysis


def main():
    args = _parse_args()
    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    K_values = sorted(int(k) for k in args.K_values.split(","))
    print(f"[analyze_filtration] K values: {K_values}")

    results = collect_filtration_results(args.runs_root, args.run_id, K_values)
    gap_analysis = compute_delta_gap(results)

    output = {
        "run_id": args.run_id,
        "K_values": K_values,
        "delta_gap_analysis": {str(k): v for k, v in gap_analysis.items()},
    }

    out_path = os.path.join(out_dir, f"filtration_analysis_{args.run_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"[analyze_filtration] Analysis saved to {out_path}")

    # Print summary table
    print("\n=== P7: Filtration Equality — Delta_gap Convergence ===")
    print(f"{'K':>6}  {'J_std':>10}  {'J_oracle':>10}  {'Delta_gap':>10}  {'%':>8}")
    print("-" * 50)
    for K in sorted(gap_analysis.keys()):
        g = gap_analysis[K]
        print(f"{K:6d}  {g['J_standard_mean']:10.6f}  {g['J_oracle_mean']:10.6f}  "
              f"{g['delta_gap']:10.6f}  {g['delta_gap_pct']:7.2f}%")

    if len(gap_analysis) >= 2:
        gaps = [gap_analysis[K]["delta_gap"] for K in sorted(gap_analysis.keys())]
        if all(abs(g) < abs(gaps[0]) * 0.5 for g in gaps[1:]):
            print("\n[P7 SUPPORTED] Delta_gap is shrinking as K increases.")
        else:
            print("\n[P7 INCONCLUSIVE] Delta_gap not clearly converging.")


if __name__ == "__main__":
    main()
