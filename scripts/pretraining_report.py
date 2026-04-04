#!/usr/bin/env python3
"""Generate a human-readable pretraining summary report.

Reads all JSON outputs from a completed pretraining pipeline run and
produces a single text report with key metrics and go/no-go decisions.

Usage:
    python scripts/pretraining_report.py \
        --asset-class petroleum \
        --results-dir results/historical_adjusted \
        --pair-name petroleum \
        --output results/historical_adjusted/petroleum/pretraining_report.txt

    python scripts/pretraining_report.py \
        --asset-class equities \
        --results-dir results/equities \
        --pair-name V_MA --freq 15min

    python scripts/pretraining_report.py \
        --asset-class crypto \
        --results-dir results/crypto \
        --pair-name BTC_ETH
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime


def _load_json(path: str) -> dict | list | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _fmt(val, decimals=4):
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def generate_report(
    asset_class: str,
    results_dir: str,
    pair_name: str,
    freq: str | None = None,
) -> str:
    """Generate the full report as a string."""

    # Determine paths
    if freq:
        base = os.path.join(results_dir, pair_name, freq)
    else:
        base = os.path.join(results_dir, pair_name)

    lines = []
    w = lines.append
    sep = "=" * 70

    w(sep)
    w(f"  PRETRAINING REPORT: {pair_name} ({asset_class})")
    if freq:
        w(f"  Frequency: {freq}")
    w(f"  Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    w(f"  Results dir: {base}")
    w(sep)

    # ---- 1. Calibration summary ----
    cal_path = os.path.join(base, "calibrations.json")
    cals_raw = _load_json(cal_path)
    if cals_raw:
        cals = cals_raw if isinstance(cals_raw, list) else cals_raw.get("calibrations", [])
        import numpy as np
        w(f"\n1. CALIBRATION ({len(cals)} records)")
        w("-" * 40)

        has_alpha = any(c.get("alpha_kalman") is not None for c in cals)
        w(f"   2D Kalman (alpha_kalman): {'YES' if has_alpha else 'NO'}")

        for key in ["hedge_ratio", "alpha_kalman", "kappa0", "H",
                     "alpha_cir", "theta_cir", "xi_cir", "rho_ols"]:
            vals = [c[key] for c in cals if c.get(key) is not None]
            if vals:
                arr = np.array(vals, dtype=float)
                w(f"   {key:20s}: mean={arr.mean():.4f}  std={arr.std():.4f}  "
                  f"[{np.percentile(arr,5):.4f}, {np.percentile(arr,95):.4f}]")

        # H estimator comparison
        w(f"\n   H estimator comparison:")
        for hk in ["H_dfa", "H_rs", "H_variogram", "H_gph", "H_whittle", "H_log_qv"]:
            vals = [c[hk] for c in cals if c.get(hk) is not None and np.isfinite(c[hk])]
            if vals:
                arr = np.array(vals)
                w(f"   {hk:20s}: mean={arr.mean():.3f}  std={arr.std():.3f}")

        # Blowup rate
        rho_vals = [c.get("rho_ols", 0) for c in cals]
        n_blowup = sum(1 for r in rho_vals if r >= 1.0)
        w(f"\n   Blowup rate (rho>=1.0): {n_blowup}/{len(cals)} "
          f"({n_blowup/max(len(cals),1)*100:.1f}%)")
    else:
        w(f"\n1. CALIBRATION: NOT FOUND ({cal_path})")

    # ---- 2. Frozen-beta analysis ----
    fb_path = os.path.join(base, "frozen_beta", "frozen_beta_analysis.json")
    if not os.path.exists(fb_path):
        fb_path = os.path.join(results_dir, pair_name, "frozen_beta", "frozen_beta_analysis.json")
    fb = _load_json(fb_path)
    if fb:
        w(f"\n2. FROZEN-BETA ANALYSIS")
        w("-" * 40)
        w(f"   Beta OOS: mean={_fmt(fb.get('beta_oos_mean'))}, std={_fmt(fb.get('beta_oos_std'))}")
        w(f"   Alpha OOS: mean={_fmt(fb.get('alpha_oos_mean'))}, std={_fmt(fb.get('alpha_oos_std'))}")
        w(f"\n   {'K':>6} {'days':>6} {'drift%':>8} {'rho':>8} {'H':>6} {'ADF%':>6} {'n_ep':>6}")
        w(f"   {'-'*48}")
        for r in fb.get("results_per_K", []):
            w(f"   {r['K']:>6} {r['calendar_days']:>5.0f}d "
              f"{r['beta_drift_pct']:>7.1f}% "
              f"{r['ar1_rho_median']:>8.4f} "
              f"{r['H_variogram_median']:>5.3f} "
              f"{r['adf_reject_pct']:>5.0f}% "
              f"{r['n_episodes']:>6}")

        # Recommendation
        valid = [r for r in fb.get("results_per_K", []) if r["beta_drift_pct"] <= 10.0]
        if valid:
            best = max(valid, key=lambda r: r["K"])
            w(f"\n   RECOMMENDED: K={best['K']} ({best['calendar_days']:.0f} days, "
              f"drift={best['beta_drift_pct']:.1f}%, {best['n_episodes']} episodes)")
        else:
            w(f"\n   WARNING: No K satisfies <10% beta drift!")
    else:
        w(f"\n2. FROZEN-BETA: NOT FOUND")

    # ---- 3. Model validation backtest ----
    bt_path = os.path.join(base, "backtest_v2.json")
    bt = _load_json(bt_path)
    if bt:
        w(f"\n3. MODEL VALIDATION BACKTEST")
        w("-" * 40)
        for horizon_key in sorted(bt.keys()):
            if not isinstance(bt[horizon_key], dict):
                continue
            s = bt[horizon_key].get("summary", bt[horizon_key])
            if not isinstance(s, dict):
                continue
            mc = s.get("mean_coverage")
            nc = s.get("normal_coverage")
            vr = s.get("mean_variance_ratio")
            crps = s.get("mean_crps")
            n_eval = s.get("n_eval_windows", "?")
            n_blow = s.get("n_blowup_rho", 0)
            pit_p = s.get("pooled_pit_ks_pvalue")

            w(f"   {horizon_key}:")
            w(f"     Windows: {n_eval} (blowups: {n_blow})")
            if mc is not None:
                w(f"     Coverage (all):    {mc:.3f}  {'OK' if 0.80 < mc < 0.97 else 'CHECK'}")
            if nc is not None:
                w(f"     Coverage (normal): {nc:.3f}  {'OK' if 0.85 < nc < 0.97 else 'CHECK'}")
            if vr is not None:
                w(f"     Variance ratio:   {vr:.3f}  {'OK' if 0.5 < vr < 2.0 else 'CHECK'}")
            if crps is not None:
                w(f"     CRPS:             {crps:.4f}")
            if pit_p is not None:
                w(f"     PIT KS p-value:   {pit_p:.4f}  {'OK' if pit_p > 0.01 else 'REJECT'}")
    else:
        w(f"\n3. MODEL VALIDATION: NOT FOUND")

    # ---- 4. Grid ----
    grid_path = os.path.join(base, "param_grid.json")
    grid = _load_json(grid_path)
    if grid:
        w(f"\n4. PARAMETER GRID")
        w("-" * 40)
        n = grid.get("n_grid_points", 0)
        d = grid.get("d_effective", "?")
        ev = grid.get("explained_variance", 0)
        ff = grid.get("n_feller_fix", 0)
        w(f"   Points: {n}, PCA dims: {d}, explained var: {ev:.4f}, Feller fixes: {ff}")
        eigs = grid.get("eigenvalues", [])
        if eigs:
            w(f"   Eigenvalues: {[round(e, 4) for e in eigs[:5]]}")
    else:
        w(f"\n4. GRID: NOT FOUND")

    # ---- 5. Q-MAX ----
    qmax_path = os.path.join(base, "qmax_result.json")
    if not os.path.exists(qmax_path):
        qmax_path = os.path.join(results_dir, pair_name, "qmax_result.json")
    qmax = _load_json(qmax_path)
    if qmax:
        w(f"\n5. Q-MAX")
        w("-" * 40)
        w(f"   Q_max: {qmax.get('q_max', '?')}")
        w(f"   Q_max (raw): {_fmt(qmax.get('q_max_raw'))}")
        w(f"   Sigma daily: {_fmt(qmax.get('sigma_daily'), 6)}")
        w(f"   k_sigma (VaR): {_fmt(qmax.get('k_sigma'))}")
    else:
        w(f"\n5. Q-MAX: NOT FOUND")

    # ---- 6. CIR bias correction ----
    cir_path = os.path.join(base, "cir_fixes")
    if os.path.isdir(cir_path):
        w(f"\n6. CIR BIAS CORRECTION")
        w("-" * 40)
        corr_cal = os.path.join(cir_path, "corrected_calibrations.json")
        if os.path.exists(corr_cal):
            w(f"   Corrected calibrations: YES")
            bt_corr = os.path.join(cir_path, "backtest_v2_corrected.json")
            if os.path.exists(bt_corr):
                w(f"   Re-backtest: YES")
            else:
                w(f"   Re-backtest: NOT RUN")
        else:
            w(f"   Corrected calibrations: NOT FOUND")
    else:
        w(f"\n6. CIR BIAS CORRECTION: NOT RUN")

    # ---- 7. Roughness ----
    rough_path = os.path.join(base, "roughness")
    if not os.path.isdir(rough_path):
        rough_path = os.path.join(results_dir, pair_name, "roughness")
    if os.path.isdir(rough_path):
        w(f"\n7. ROUGHNESS DIAGNOSTICS")
        w("-" * 40)
        for fn in sorted(os.listdir(rough_path)):
            if fn.endswith(".json"):
                w(f"   {fn}")
    else:
        w(f"\n7. ROUGHNESS: NOT RUN")

    # ---- Decision checklist ----
    w(f"\n{sep}")
    w(f"  DECISION CHECKLIST")
    w(sep)
    w(f"  [ ] 2D Kalman alpha present in calibrations?")
    w(f"  [ ] Frozen-beta: recommended K found with <10% drift?")
    w(f"  [ ] Backtest: normal coverage ~90%?")
    w(f"  [ ] Backtest: variance ratio ~1.0?")
    w(f"  [ ] Grid: 50 points built successfully?")
    w(f"  [ ] Q-MAX: reasonable value derived?")
    w(f"  [ ] H estimators: do 4 classical agree? (std < 0.1)")
    w(f"  [ ] Blowup rate < 15%?")
    w(f"\n  If all checked -> proceed to training pipeline.")
    w(f"  If any failed -> investigate before training.")
    w("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate pretraining summary report")
    parser.add_argument("--asset-class", required=True,
                        choices=["petroleum", "equities", "crypto"])
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--pair-name", required=True)
    parser.add_argument("--freq", default=None)
    parser.add_argument("--output", default=None,
                        help="Output path (default: <results_dir>/<pair>/pretraining_report.txt)")
    args = parser.parse_args()

    report = generate_report(
        args.asset_class, args.results_dir, args.pair_name, args.freq,
    )

    # Print to stdout
    print(report)

    # Save to file
    if args.output:
        out_path = args.output
    else:
        base = os.path.join(args.results_dir, args.pair_name)
        if args.freq:
            base = os.path.join(base, args.freq)
        out_path = os.path.join(base, "pretraining_report.txt")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
