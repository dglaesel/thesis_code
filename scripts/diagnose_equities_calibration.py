#!/usr/bin/env python3
"""Diagnose whether the equities (V/MA) calibration suffers from the same
CIR-parameter instability that destroyed the petroleum carry-forward eval.

Background
==========
The petroleum 1104 carry-forward eval lost $204K in dollar terms because
the IS-built grid had no coverage of the 2020/2022 high-vol regimes. The
root cause turned out to be the CIR moment-of-moments / log-OU fit
(`calibrate_cir_log_ou`) producing wildly unstable parameter trajectories
during regime changes — specifically, theta_cir jumped 5x and xi_cir jumped
2x between consecutive 252-day quarterly updates in 2022.

`scripts/equities_calibrate.py` uses the *exact same* broken pipeline
(verified by grep). Before we let the equities training array (3909713)
burn 6-12 hours of HPC, this diagnostic asks the empirical question
directly: do the equities CIR parameters also show the regime instability?

What it checks
==============
1. Where is the equities calibrations.json (we try several common paths)?
2. Are the 4 classical H estimators populated? (equities_calibrate.py
   *should* compute them, unlike the old petroleum version.)
3. CIR parameter swings — for each unique structural update, compute the
   ratio of theta_cir to the previous value. Report:
     - max single-update theta ratio (should be < 2 for a stable estimator)
     - max single-update xi ratio
     - count of "big" jumps (theta ratio > 2)
4. 2020 (COVID) and 2022 (Fed hikes) structural-update trajectories
   printed as a table so the swings are visible at a glance.
5. Verdict — clean, partially broken, or fully broken — with a concrete
   recommendation.

How to run
==========
On the HPC login node from the project root:

    python scripts/diagnose_equities_calibration.py

Optional explicit path:

    python scripts/diagnose_equities_calibration.py --path results/equities/V_MA/15min/calibrations.json

Read-only. Never modifies anything. Prints everything to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


# Common paths the equities calibrations.json could live at on HPC.
DEFAULT_CANDIDATES = [
    "results/equities/V_MA/calibrations.json",
    "results/equities/V_MA/15min/calibrations.json",
    "results/equities/V_MA/daily/calibrations.json",
    "results/historical/equities/V_MA/calibrations.json",
    "results/equities/V_MA/petroleum/calibrations.json",  # in case of weird layout
]


def find_calibrations_json(explicit: str | None = None) -> str:
    if explicit:
        if os.path.exists(explicit):
            return explicit
        print(f"ERROR: explicit path {explicit} does not exist", file=sys.stderr)
        sys.exit(1)
    for c in DEFAULT_CANDIDATES:
        if os.path.exists(c):
            return c
    print("ERROR: could not find equities calibrations.json. Searched:", file=sys.stderr)
    for c in DEFAULT_CANDIDATES:
        print(f"  {c}", file=sys.stderr)
    print("Pass --path explicitly.", file=sys.stderr)
    sys.exit(1)


def fmt_or_none(v, fmt: str = ".4f") -> str:
    if v is None:
        return "----"
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return "----"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", default=None,
                   help="explicit path to equities calibrations.json")
    args = p.parse_args()

    cal_path = find_calibrations_json(args.path)
    print(f"loading {cal_path}")
    with open(cal_path) as f:
        d = json.load(f)
    cs = d["calibrations"]
    n_cal = len(cs)
    print(f"  n_calibrations: {n_cal}")
    print(f"  date range:     {cs[0]['date']} -> {cs[-1]['date']}")
    md = d.get("calibration_metadata", {})
    print(f"  metadata:")
    print(f"    kappa0_method      = {md.get('kappa0_method', '???')}")
    print(f"    alpha_cir_method   = {md.get('alpha_cir_method', '???')}")
    print(f"    hedge_method       = {md.get('hedge_method', '???')}")
    print(f"    tier1_update_freq  = {md.get('tier1_update_freq', '???')}")
    print()

    # ------------------------------------------------------------------
    # 1) H estimator coverage
    # ------------------------------------------------------------------
    print("=" * 70)
    print("H ESTIMATOR COVERAGE")
    print("=" * 70)
    h_keys = ("H_dfa", "H_rs", "H_variogram", "H_gph",
              "H_whittle", "H_log_qv", "H_seg_sig")
    for k in h_keys:
        present = [c[k] for c in cs
                   if c.get(k) is not None and np.isfinite(c.get(k, float("nan")))]
        if present:
            arr = np.array(present)
            tag = ""
            if k == "H_whittle":
                tag = "  (DEGENERATE if always 0.99)" if abs(arr.max() - arr.min()) < 0.001 else ""
            print(f"  {k:12s}: {len(present):>5d}/{n_cal}  ({100*len(present)/n_cal:5.1f}%)  "
                  f"min={arr.min():+.3f}  med={np.median(arr):+.3f}  max={arr.max():+.3f}{tag}")
        else:
            print(f"  {k:12s}: {0:>5d}/{n_cal}  (  0.0%)  (none)")
    print()

    # Lookup-relevant: do we have at least 2 of the 4 classical estimators
    # for the median fallback to work?
    h_classical_ok = sum(
        1 for c in cs
        if sum(1 for k in ("H_dfa", "H_rs", "H_variogram", "H_gph")
               if c.get(k) is not None and np.isfinite(c.get(k, float("nan")))
               and 0.05 < c.get(k, 0.0) < 0.95) >= 2
    )
    print(f"  rows with >= 2 valid classical H estimators: {h_classical_ok}/{n_cal} "
          f"({100*h_classical_ok/n_cal:.1f}%)")
    if h_classical_ok < 0.95 * n_cal:
        print("  ⚠  many rows would fall back to H=0.5 in the lookup")
    print()

    # ------------------------------------------------------------------
    # 2) CIR structural parameter trajectory & swings
    # ------------------------------------------------------------------
    print("=" * 70)
    print("CIR STRUCTURAL PARAMETER STABILITY")
    print("=" * 70)
    print("  Looking for ALL unique quarterly structural updates and the")
    print("  parameter ratios between consecutive ones.")
    print()

    updates: list[tuple[str, float, float, float, float]] = []
    prev = None
    for c in cs:
        cur = (
            c.get("kappa0_structural"),
            c.get("alpha_cir_structural") or c.get("alpha_cir"),
            c.get("theta_cir"),
            c.get("xi_cir"),
        )
        if cur != prev and cur[0] is not None:
            updates.append((c["date"], *cur))
            prev = cur

    print(f"  Total unique structural updates: {len(updates)}")
    if not updates:
        print("  ⚠  no structural updates found at all — calibration may be empty")
        return 1

    # Compute ratios
    theta_ratios: list[float] = []
    xi_ratios: list[float] = []
    kappa_ratios: list[float] = []
    for i in range(1, len(updates)):
        _, k_prev, _, t_prev, x_prev = updates[i - 1]
        _, k_cur,  _, t_cur,  x_cur  = updates[i]
        if t_prev and t_cur and t_prev > 1e-9 and t_cur > 1e-9:
            theta_ratios.append(max(t_cur / t_prev, t_prev / t_cur))
        if x_prev and x_cur and x_prev > 1e-9 and x_cur > 1e-9:
            xi_ratios.append(max(x_cur / x_prev, x_prev / x_cur))
        if k_prev and k_cur and k_prev > 1e-9 and k_cur > 1e-9:
            kappa_ratios.append(max(k_cur / k_prev, k_prev / k_cur))

    def stat(label: str, arr: list[float]) -> None:
        if not arr:
            print(f"  {label}: no data")
            return
        a = np.array(arr)
        print(f"  {label}: max={a.max():.2f}x  P95={np.percentile(a, 95):.2f}x  "
              f"median={np.median(a):.2f}x  >2x: {int((a > 2).sum())}/{len(a)}  "
              f">5x: {int((a > 5).sum())}/{len(a)}")

    stat("theta_cir update ratio", theta_ratios)
    stat("xi_cir    update ratio", xi_ratios)
    stat("kappa0    update ratio", kappa_ratios)
    print()

    # ------------------------------------------------------------------
    # 3) Print 2020 + 2022 trajectories
    # ------------------------------------------------------------------
    for label, lo, hi in (("2020 (COVID)", "2020-01-01", "2020-12-31"),
                          ("2022 (Fed hikes / rate stress)", "2022-01-01", "2022-12-31")):
        print("=" * 70)
        print(f"{label} STRUCTURAL UPDATES")
        print("=" * 70)
        rows = [u for u in updates if lo <= u[0] <= hi]
        if not rows:
            print(f"  no updates in {label}")
            print()
            continue
        print(f"  {'date':<11}  {'kappa0':>10}  {'alpha_cir':>10}  "
              f"{'theta_cir':>10}  {'xi_cir':>10}")
        print("  " + "-" * 60)
        for date, k, a, t, x in rows:
            print(f"  {date:<11}  {fmt_or_none(k, '10.4f')}  {fmt_or_none(a, '10.4f')}  "
                  f"{fmt_or_none(t, '10.4f')}  {fmt_or_none(x, '10.4f')}")
        print()

    # ------------------------------------------------------------------
    # 4) Verdict
    # ------------------------------------------------------------------
    print("=" * 70)
    print("VERDICT")
    print("=" * 70)
    max_theta = max(theta_ratios) if theta_ratios else 1.0
    max_xi = max(xi_ratios) if xi_ratios else 1.0
    big_theta = sum(1 for r in theta_ratios if r > 2)
    big_xi = sum(1 for r in xi_ratios if r > 2)

    n_classical_present = sum(
        1 for c in cs
        if any(c.get(k) is not None for k in ("H_dfa", "H_rs", "H_variogram", "H_gph"))
    )
    h_ok = n_classical_present >= 0.95 * n_cal

    if max_theta < 2.0 and max_xi < 2.0:
        verdict = "CLEAN"
        action = ("The CIR parameters are stable across regime changes.\n"
                  "  → Resubmit the equities training array now.\n"
                  "  → No need to apply the MLE patch to equities_calibrate.py.")
    elif max_theta < 5.0 and max_xi < 3.0:
        verdict = "PARTIALLY BROKEN"
        action = (f"theta swings up to {max_theta:.2f}x, xi swings up to {max_xi:.2f}x.\n"
                  f"  Less catastrophic than petroleum (5x theta + 8x xi) but still concerning.\n"
                  f"  Recommendation: apply the MLE patch to equities_calibrate.py and re-run\n"
                  f"  calibration BEFORE the equities training. Cost: ~30 min calibration\n"
                  f"  re-run, no retraining needed yet (the grid is built from these calibrations).")
    else:
        verdict = "FULLY BROKEN"
        action = (f"theta swings up to {max_theta:.2f}x, xi swings up to {max_xi:.2f}x.\n"
                  f"  As bad as or worse than petroleum. Letting the training run on this grid\n"
                  f"  would produce a similarly unusable bank. MUST apply the MLE patch to\n"
                  f"  equities_calibrate.py, re-run equities calibration, rebuild the grid, AND\n"
                  f"  THEN train.")

    print(f"  H estimators (4 classical): {'OK' if h_ok else 'PARTIALLY OK'} "
          f"({n_classical_present}/{n_cal} rows)")
    print(f"  Max single-update theta_cir ratio: {max_theta:.2f}x  ({big_theta} jumps > 2x)")
    print(f"  Max single-update xi_cir    ratio: {max_xi:.2f}x  ({big_xi} jumps > 2x)")
    print()
    print(f"  VERDICT: {verdict}")
    print()
    print(f"  RECOMMENDED ACTION:")
    for line in action.splitlines():
        print(f"  {line}")
    print()
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
