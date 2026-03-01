"""Tier 2 analysis: P6 (stochastic vol premium), P8 (ESTAR premium)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.phase2_core import format_float_tag


def _parse_args():
    p = argparse.ArgumentParser(description="Analyze Tier 2 results (P6, P8).")
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--runs-root", type=str, default="results/phase2/runs")
    p.add_argument("--output-dir", type=str, default="results/analysis")
    return p.parse_args()


def _load_summary(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_tier2_results(runs_root: str, run_id: str) -> list[dict]:
    """Collect all Tier 2 summary.json files into a flat list."""
    results = []
    tier2_root = os.path.join(runs_root, run_id, "tier_T2")
    if not os.path.isdir(tier2_root):
        print(f"[analyze_tier2] Tier 2 directory not found: {tier2_root}")
        return results

    for dirpath, _dirs, files in os.walk(tier2_root):
        if "summary.json" in files:
            summary = _load_summary(os.path.join(dirpath, "summary.json"))
            if summary:
                results.append(summary)

    return results


def analyze_p6_stochvol_premium(results: list[dict]) -> dict:
    """P6: Does the signature policy outperform OU-linear and Z-score under stochastic vol?"""
    analysis = {"H_values": {}}

    for r in results:
        H = r["H"]
        H_key = format_float_tag(H)
        N = r["N"]
        arch = r["arch"]

        if H_key not in analysis["H_values"]:
            analysis["H_values"][H_key] = {"policy_J": [], "ou_J": [], "zscore_J": []}

        entry = analysis["H_values"][H_key]
        test_J = r.get("test_metrics", {}).get("J", None)
        ou_J = r.get("baselines", {}).get("OU_linear", {}).get("J_test", None)
        zs_J = r.get("baselines", {}).get("ZScore", {}).get("J_test", None)

        if test_J is not None:
            entry["policy_J"].append(test_J)
        if ou_J is not None:
            entry["ou_J"].append(ou_J)
        if zs_J is not None:
            entry["zscore_J"].append(zs_J)

    # Compute aggregate stats
    for H_key, entry in analysis["H_values"].items():
        if entry["policy_J"] and entry["ou_J"]:
            policy_mean = np.mean(entry["policy_J"])
            ou_mean = np.mean(entry["ou_J"])
            premium_ou = policy_mean - ou_mean
            entry["policy_mean_J"] = float(policy_mean)
            entry["ou_mean_J"] = float(ou_mean)
            entry["premium_vs_ou"] = float(premium_ou)
        if entry["policy_J"] and entry["zscore_J"]:
            zs_mean = np.mean(entry["zscore_J"])
            entry["zscore_mean_J"] = float(zs_mean)
            entry["premium_vs_zscore"] = float(np.mean(entry["policy_J"]) - zs_mean)

    return analysis


def analyze_p8_estar_premium(results: list[dict]) -> dict:
    """P8: Does ESTAR mean-reversion amplify the signature policy advantage?"""
    analysis = {"by_N": {}, "by_arch": {}}

    for r in results:
        N = r["N"]
        arch = r["arch"]
        test_J = r.get("test_metrics", {}).get("J", None)
        if test_J is None:
            continue

        N_key = f"N{N}"
        if N_key not in analysis["by_N"]:
            analysis["by_N"][N_key] = []
        analysis["by_N"][N_key].append(test_J)

        if arch not in analysis["by_arch"]:
            analysis["by_arch"][arch] = []
        analysis["by_arch"][arch].append(test_J)

    # Aggregate
    for key in analysis["by_N"]:
        vals = analysis["by_N"][key]
        analysis["by_N"][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    for key in analysis["by_arch"]:
        vals = analysis["by_arch"][key]
        analysis["by_arch"][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    return analysis


def main():
    args = _parse_args()
    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print(f"[analyze_tier2] Collecting results for run_id={args.run_id}")
    results = collect_tier2_results(args.runs_root, args.run_id)
    print(f"[analyze_tier2] Found {len(results)} Tier 2 runs")

    if not results:
        print("[analyze_tier2] No results found. Exiting.")
        return

    p6 = analyze_p6_stochvol_premium(results)
    p8 = analyze_p8_estar_premium(results)

    output = {
        "run_id": args.run_id,
        "n_runs": len(results),
        "P6_stochvol_premium": p6,
        "P8_estar_premium": p8,
    }

    out_path = os.path.join(out_dir, f"tier2_analysis_{args.run_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"[analyze_tier2] Analysis saved to {out_path}")

    # Print summary
    print("\n=== P6: Stochastic Volatility Premium ===")
    for H_key, entry in p6["H_values"].items():
        pm = entry.get("policy_mean_J")
        om = entry.get("ou_mean_J")
        prem = entry.get("premium_vs_ou")
        if pm is not None and om is not None:
            print(f"  H={H_key}: policy_mean={pm:.6f}, ou_mean={om:.6f}, premium={prem:.6f}")
        else:
            print(f"  H={H_key}: insufficient data")

    print("\n=== P8: ESTAR Premium by N ===")
    for N_key, stats in p8["by_N"].items():
        print(f"  {N_key}: mean_J={stats['mean']:.6f} +/- {stats['std']:.6f} (n={stats['n']})")


if __name__ == "__main__":
    main()
