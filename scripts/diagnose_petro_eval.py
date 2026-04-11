#!/usr/bin/env python3
"""Diagnose why SignaturePolicyStrategy returns all zeros in evaluator_v2.

The April petro eval (job 3906934) completed with all signature columns
== 0 across 640 episodes, while the four classical baselines all worked.
This script narrows down the cause through 6 independent checks:

  1. Inspect the saved JSON: signature columns, signature_extra (n_recals,
     last_gp), aggregate per-strategy stats.
  2. Re-load the SignaturePolicyBank from the same paths the evaluator
     uses, count loaded policies, inspect a sample entry, dump the policy
     forward output on dummy inputs.
  3. Calibration coverage: are calibrations.json dates aligned with the
     OOS bar dates? If not, find_most_recent_cal would return None and
     no recalibration would ever happen.
  4. Manual single-episode rollout: load the first OOS episode's spread,
     compute log-sig features via the same code path as the evaluator,
     assemble features with norm_stats, forward through a known-good
     policy (gp_017 = best val_J in the audit), print v_k for the first
     10 steps. If v_k is zero here, the bug is in features/policy. If
     v_k is non-zero, the bug is in the strategy wiring.
  5. SignaturePolicyStrategy direct rollout: instantiate the actual class
     used by the evaluator, build a real RolloutContext for episode 0,
     call .rollout() and dump the result. Compare to step 4.
  6. Diff between the K=70 features (current eval) and K_train=70
     features (training): both should be identical because the dynamics
     match. Sanity-check there's no silent K mismatch.

Output is verbose by design. Save it with `tee` if you want to send it to
me.

Usage (login node):
    python scripts/diagnose_petro_eval.py

Usage (HPC compute node):
    sbatch scripts/slurm/diagnose_petro_eval.sbatch

Read-only. Never modifies the eval JSON or any policy files.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ---------- helpers ----------
def hr(title: str) -> None:
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def kv(label: str, value) -> None:
    print(f"  {label}: {value}")


def safe_call(name: str, fn):
    try:
        return fn()
    except Exception as e:
        print(f"  EXCEPTION in {name}: {e}")
        traceback.print_exc()
        return None


# ----------------------------------------------------------------------------
# Configuration (edit if you're diagnosing a different run)
# ----------------------------------------------------------------------------
CONFIG_PATH = "config/historical_bank_qmax.yaml"
RUNS_ROOT = "results/phase2/runs_qmax"
FEATURES_ROOT = "results/phase2/features"
RUN_ID_PREFIX = "petro_qm_gp"
DATA_DIR = "data/historical"
RESULTS_DIR = "results/historical"
PAIR_NAME = "petroleum"
OOS_START = "2018-01-01"
EVAL_OUTPUT_DIR = "historicalstudy_petro/results/qmax_1104"


def main() -> int:
    print("=" * 78)
    print(" PETRO EVAL DIAGNOSTIC")
    print(" Investigating: why does SignaturePolicyStrategy return 0?")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. Saved JSON inspection
    # ------------------------------------------------------------------
    hr("1. SAVED JSON INSPECTION")
    cf_path = os.path.join(EVAL_OUTPUT_DIR, "carryforward_overlay_none.json")
    ep_path = os.path.join(EVAL_OUTPUT_DIR, "episodic_overlay_none.json")

    for label, path in [("carryforward", cf_path), ("episodic", ep_path)]:
        if not os.path.exists(path):
            print(f"  {label}: NOT FOUND at {path}")
            continue
        with open(path) as f:
            d = json.load(f)
        n_eps = len(d.get("results", []))
        print(f"  {label}: {n_eps} episodes")
        if n_eps == 0:
            continue
        ep0 = d["results"][0]
        print(f"  episode 0 signature keys:")
        sig_keys = sorted(k for k in ep0.keys() if "signature" in k)
        for k in sig_keys:
            print(f"    {k}: {ep0[k]}")
        # Aggregate
        agg = (d.get("aggregate") or {}).get("per_strategy", {})
        sig_agg = agg.get("signature", {})
        print(f"  signature aggregate (top-level numeric fields):")
        for k, v in sig_agg.items():
            if isinstance(v, (int, float)) or v is None:
                print(f"    {k}: {v}")

    # ------------------------------------------------------------------
    # Lazy imports — only after we've already inspected the JSON
    # so that import errors don't hide JSON output
    # ------------------------------------------------------------------
    try:
        from src.phase2_core import LOGSIG_DIMS, format_float_tag
        from src.risk_overlay import get_overlay
        from scripts.training.bank_loader import (
            load_all_bank_policies, find_best_seed_policy,
        )
        from scripts.training.config import AssetConfig
        from scripts.training.features import (
            assemble_features, compute_real_features,
        )
        from scripts.training.grid_matching import (
            build_grid_matrix, find_closest_grid_point,
            find_most_recent_cal, standardise_matrix,
        )
        from scripts.training.evaluator_v2 import (
            DynamicsConfig, SignaturePolicyBank, SignaturePolicyStrategy,
            RolloutContext,
        )
    except Exception as e:
        print(f"\nFATAL: import failure: {e}")
        traceback.print_exc()
        return 2

    asset = AssetConfig.petroleum()

    # ------------------------------------------------------------------
    # 2. Independent bank load
    # ------------------------------------------------------------------
    hr("2. INDEPENDENT BANK LOAD")
    grid_path = os.path.join(RESULTS_DIR, asset.cal_subdir, "param_grid.json")
    if not os.path.exists(grid_path):
        print(f"  FATAL: grid file not found at {grid_path}")
        return 3
    with open(grid_path) as f:
        grid_data = json.load(f)
    n_grid = grid_data["n_grid_points"]
    print(f"  Grid: {n_grid} points")
    print(f"  First gp: idx={grid_data['grid_points'][0]['idx']}, "
          f"H={grid_data['grid_points'][0]['H']}")

    bank = load_all_bank_policies(
        runs_root=RUNS_ROOT,
        features_root=FEATURES_ROOT,
        grid_points=grid_data["grid_points"],
        seeds=[0, 1, 2],
        N=4,
        arch="adnn",
        hidden=64,
        windows=[3, 7, 35],
        run_id_prefix=RUN_ID_PREFIX,
        feature_id_prefix=RUN_ID_PREFIX,
    )
    print(f"  load_all_bank_policies returned: {len(bank)}/{n_grid} policies")

    if len(bank) == 0:
        print()
        print("  ROOT CAUSE CANDIDATE: bank is empty.")
        print("  Trying first gp manually:")
        gp = grid_data["grid_points"][0]
        H_tag = format_float_tag(gp["H"])
        print(f"    gp_idx={gp['idx']}, H={gp['H']}, H_tag={H_tag}")
        run_dir = os.path.join(
            RUNS_ROOT, f"{RUN_ID_PREFIX}{gp['idx']:03d}",
            "tier_T2", "level_L1", f"H_{H_tag}",
            "seed_0", "integrator_exact", "N_4", "arch_adnn",
        )
        print(f"    expected run_dir: {run_dir}")
        print(f"    exists: {os.path.isdir(run_dir)}")
        if os.path.isdir(run_dir):
            print(f"    contents: {sorted(os.listdir(run_dir))}")
        # also test find_best_seed_policy
        result = find_best_seed_policy(
            RUNS_ROOT, gp["idx"], gp["H"], [0, 1, 2], 4, "adnn", 64,
            run_id_prefix=RUN_ID_PREFIX,
        )
        print(f"    find_best_seed_policy result: "
              f"{'(None)' if result is None else 'OK, returned tuple'}")
        return 4

    # We have a bank. Inspect a sample.
    sorted_keys = sorted(bank.keys())
    sample_idx = 17 if 17 in bank else sorted_keys[0]
    entry = bank[sample_idx]
    print(f"\n  Sample entry gp_{sample_idx}:")
    summary = entry["summary"]
    kv("  best_val_J", summary.get("best_val_J"))
    kv("  policy_input_dim", summary.get("policy_input_dim"))
    kv("  hidden", summary.get("hidden"))
    kv("  N", summary.get("N"))
    kv("  windows", summary.get("windows"))
    kv("  seed", entry["seed"])
    kv("  norm_stats present", entry["norm_stats"] is not None)
    if entry["norm_stats"] is not None:
        for i, (mu, sd) in enumerate(entry["norm_stats"]):
            print(f"      norm_stats[{i}]: mu shape={mu.shape}, sd shape={sd.shape}, "
                  f"mu range=[{mu.min():.4f}, {mu.max():.4f}], "
                  f"sd range=[{sd.min():.4f}, {sd.max():.4f}]")

    policy = entry["policy"]
    print(f"\n  Policy:")
    kv("  type", type(policy).__name__)
    n_params = sum(p.numel() for p in policy.parameters())
    kv("  n parameters", n_params)
    first_param = next(policy.parameters())
    kv("  dtype", first_param.dtype)
    kv("  device", first_param.device)
    # Check that weights aren't all zero (would mean checkpoint failed to load)
    nonzero = sum((p != 0).sum().item() for p in policy.parameters())
    kv("  nonzero params", f"{nonzero}/{n_params}")

    in_dim = summary.get("policy_input_dim", 0)
    if in_dim > 0:
        for label, x in [
            ("zeros", torch.zeros(1, in_dim, dtype=torch.float64)),
            ("ones",  torch.ones(1, in_dim, dtype=torch.float64) * 0.1),
            ("randn", torch.randn(1, in_dim, dtype=torch.float64) * 0.1),
        ]:
            with torch.no_grad():
                out = policy(x)
            print(f"    forward({label}) -> {out.item():.6e}")

    # ------------------------------------------------------------------
    # 3. Calibration coverage
    # ------------------------------------------------------------------
    hr("3. CALIBRATION DATE COVERAGE")
    cal_path = os.path.join(RESULTS_DIR, asset.cal_subdir, "calibrations.json")
    with open(cal_path) as f:
        cal_data = json.load(f)
    cals = cal_data if isinstance(cal_data, list) else cal_data.get("calibrations", cal_data)
    print(f"  calibrations: {len(cals)}")
    cal_dates = sorted({c["date"] for c in cals})
    print(f"  date range: {cal_dates[0]} -> {cal_dates[-1]}")
    n_oos_cals = sum(1 for d in cal_dates if d >= OOS_START)
    print(f"  OOS calibrations (>= {OOS_START}): {n_oos_cals}")
    print(f"  first 5 OOS cals:")
    for d in [d for d in cal_dates if d >= OOS_START][:5]:
        print(f"    {d}")

    # ------------------------------------------------------------------
    # Load data + spread (same logic as evaluator_v2)
    # ------------------------------------------------------------------
    hr("4. MANUAL FEATURE COMPUTATION")
    df = pd.read_csv(os.path.join(DATA_DIR, asset.bar_file))
    df[asset.time_col] = pd.to_datetime(df[asset.time_col], utc=True)
    df["local_time"] = df[asset.time_col].dt.tz_convert(asset.tz)
    df["date"] = df["local_time"].dt.date
    df["date_str"] = df["date"].astype(str)
    print(f"  loaded {len(df)} bars from {asset.bar_file}")

    lp_a = np.log(df[asset.close_a_col].values.astype(np.float64))
    lp_b = np.log(df[asset.close_b_col].values.astype(np.float64))
    cal_hedge_by_date = {c["date"]: c.get("hedge_ratio", 1.0) for c in cals}
    cal_alpha_by_date = {c["date"]: c.get("alpha_kalman", 0.0) for c in cals}
    cal_dates_sorted = sorted(cal_hedge_by_date.keys())
    date_strs = df["date_str"].values
    hedge_ratios = np.empty(len(df), dtype=np.float64)
    alpha_values = np.empty(len(df), dtype=np.float64)
    cal_idx = 0
    current_hr = cal_hedge_by_date[cal_dates_sorted[0]]
    current_al = cal_alpha_by_date[cal_dates_sorted[0]]
    for i in range(len(df)):
        d = date_strs[i]
        while cal_idx < len(cal_dates_sorted) - 1 and cal_dates_sorted[cal_idx + 1] <= d:
            cal_idx += 1
        if cal_dates_sorted[cal_idx] <= d:
            current_hr = cal_hedge_by_date[cal_dates_sorted[cal_idx]]
            current_al = cal_alpha_by_date[cal_dates_sorted[cal_idx]]
        hedge_ratios[i] = current_hr
        alpha_values[i] = current_al
    spread_full = (lp_a - alpha_values - hedge_ratios * lp_b).astype(np.float64)
    print(f"  spread_full: shape={spread_full.shape}, "
          f"range=[{spread_full.min():.4f}, {spread_full.max():.4f}]")

    K = 70
    oos_mask = date_strs >= OOS_START
    if not oos_mask.any():
        print(f"  FATAL: no bars >= {OOS_START}")
        return 5
    oos_start_bar = int(np.argmax(oos_mask))
    bar_start = oos_start_bar
    bar_end = bar_start + K + 1
    z_test = spread_full[bar_start:bar_end].reshape(1, -1)
    dates_window = date_strs[bar_start:bar_end]
    print(f"  episode 0: bars [{bar_start}, {bar_end})  K={K}")
    print(f"    z range: [{z_test.min():.4f}, {z_test.max():.4f}]")
    print(f"    z first 5: {z_test[0, :5].tolist()}")
    print(f"    date_window[0]={dates_window[0]}, date_window[-1]={dates_window[-1]}")

    # find_most_recent_cal sanity check
    cal_by_date = {c["date"]: c for c in cals}
    all_dates_sorted = sorted(set(date_strs))
    test_cal = find_most_recent_cal(cal_by_date, dates_window[0], all_dates_sorted)
    print(f"  find_most_recent_cal({dates_window[0]}) -> "
          f"{'None' if test_cal is None else 'OK ' + str(sorted(test_cal.keys())[:5])}")

    # compute_real_features
    z_torch = torch.from_numpy(z_test)
    print(f"\n  Calling compute_real_features(z, T=1.0, K={K}, N=4, windows=[3,7,35])...")
    try:
        prefix_raw, window_feats_raw = compute_real_features(
            z_torch, 1.0, K, 4, [3, 7, 35],
        )
    except Exception as e:
        print(f"  EXCEPTION: {e}")
        traceback.print_exc()
        return 6

    def _shape_summary(name, t):
        if hasattr(t, "shape"):
            print(f"    {name}: shape={tuple(t.shape)}, dtype={t.dtype}, "
                  f"range=[{t.min().item():.4e}, {t.max().item():.4e}], "
                  f"nan={torch.isnan(t).any().item()}, "
                  f"inf={torch.isinf(t).any().item()}")
        else:
            print(f"    {name}: type={type(t).__name__}")

    _shape_summary("prefix_raw", prefix_raw)
    print(f"    window_feats_raw: list of {len(window_feats_raw)}")
    for i, w in enumerate(window_feats_raw):
        _shape_summary(f"  window[{i}]", w)

    # ------------------------------------------------------------------
    # 5. assemble_features + policy forward
    # ------------------------------------------------------------------
    hr("5. assemble_features + POLICY FORWARD")
    norm_stats = entry["norm_stats"]
    if norm_stats is None:
        print(f"  norm_stats is None for gp_{sample_idx} — would force "
              "policy = None in the evaluator!")
        return 7
    dim_n = LOGSIG_DIMS[4]
    print(f"  dim_n (LOGSIG_DIMS[4]) = {dim_n}")

    try:
        features = assemble_features(prefix_raw, window_feats_raw, norm_stats, dim_n)
    except Exception as e:
        print(f"  EXCEPTION in assemble_features: {e}")
        traceback.print_exc()
        return 8

    print(f"  assembled features:")
    kv("  shape", tuple(features.shape))
    kv("  dtype", features.dtype)
    kv("  range", f"[{features.min().item():.4e}, {features.max().item():.4e}]")
    kv("  n nan", torch.isnan(features).sum().item())
    kv("  n inf", torch.isinf(features).sum().item())
    kv("  n zero", (features == 0).sum().item())

    # Policy forward step by step
    print(f"\n  Policy forward for first 10 steps:")
    n_v = features.shape[1] if features.ndim >= 2 else 1
    for k in range(min(10, n_v)):
        feat_k = features[:, k, :] if features.ndim >= 3 else features[k:k + 1]
        with torch.no_grad():
            v_k = policy(feat_k)
        v_val = v_k.item() if v_k.numel() == 1 else v_k.tolist()
        print(f"    k={k}: feat_k shape={tuple(feat_k.shape)} dtype={feat_k.dtype} "
              f"range=[{feat_k.min().item():.4e}, {feat_k.max().item():.4e}] "
              f"-> v_k={v_val}")

    # ------------------------------------------------------------------
    # 6. Direct SignaturePolicyStrategy rollout
    # ------------------------------------------------------------------
    hr("6. SignaturePolicyStrategy DIRECT ROLLOUT")

    sig_bank = SignaturePolicyBank(arch="adnn")
    sig_bank.load_all(
        runs_root=RUNS_ROOT,
        features_root=FEATURES_ROOT,
        grid_points=grid_data["grid_points"],
        seeds=[0, 1, 2],
        N=4,
        hidden=64,
        windows=[3, 7, 35],
        run_id_prefix=RUN_ID_PREFIX,
        feature_id_prefix=RUN_ID_PREFIX,
    )
    print(f"  SignaturePolicyBank.load_all -> {len(sig_bank)} policies")

    grid_matrix = build_grid_matrix(grid_data["grid_points"])
    grid_matrix_std, grid_means, grid_stds = standardise_matrix(grid_matrix)

    strategy = SignaturePolicyStrategy(
        bank=sig_bank,
        grid_points=grid_data["grid_points"],
        grid_matrix_std=grid_matrix_std,
        grid_means=grid_means,
        grid_stds=grid_stds,
        N=4,
        dim_n=dim_n,
        windows=[3, 7, 35],
    )

    overlay = get_overlay("none")
    dynamics = DynamicsConfig.from_yaml(CONFIG_PATH)
    print(f"  Dynamics: K={dynamics.K} T={dynamics.T} "
          f"alpha={dynamics.alpha} v_bar={dynamics.v_bar} q_max={dynamics.q_max}")

    ctx = RolloutContext(
        z_np=z_test,
        dates_window=dates_window,
        bar_start_global=int(bar_start),
        spread_full=spread_full,
        cal_by_date=cal_by_date,
        all_dates_sorted=all_dates_sorted,
        overlay=overlay,
        dynamics=dynamics,
        alpha_terminal=dynamics.alpha,
    )

    try:
        result = strategy.rollout(ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state={})
    except Exception as e:
        print(f"  EXCEPTION in rollout: {e}")
        traceback.print_exc()
        return 9

    print(f"\n  Strategy rollout result for episode 0:")
    kv("  W_T", result.W_T)
    kv("  Q_T", result.Q_T)
    kv("  J", result.J)
    kv("  trades", result.trades)
    kv("  extra", result.extra)

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    hr("VERDICT")
    if result.trades == 0 and result.W_T == 0 and result.Q_T == 0:
        print("  STATE: signature policy did NOT trade in episode 0.")
        if result.extra.get("n_recals", 0) == 0:
            print("  ROOT CAUSE: no recalibration happened (n_recals=0).")
            print("    -> find_most_recent_cal returned None for every day, OR")
            print("    -> the bank.get(gp_idx) returned None (gp not in bank), OR")
            print("    -> norm_stats was None (so features stayed None)")
        elif result.extra.get("last_gp", -1) < 0:
            print("  ROOT CAUSE: recalibration happened but no policy was loaded "
                  "(bank.get(gp_idx) returned None).")
        else:
            print("  ROOT CAUSE: recalibration + policy load OK, but features OR "
                  "the policy forward produced 0. See section 5 above for the "
                  "actual feature shapes and v_k values.")
    else:
        print(f"  STATE: signature policy DID trade ({result.trades} trades, "
              f"W_T={result.W_T:+.4e}). The bug is NOT in the rollout logic.")
        print("  The actual eval JSON shows W_T=0 — so the bug is in how the "
              "evaluator wires up SignaturePolicyStrategy or in how it dispatches "
              "to it. Look at EpisodicEvaluator._rollout_episode and "
              "WalkForwardEvaluator.run() — specifically the strategy iteration "
              "and the field-population step.")

    print()
    print("=" * 78)
    print(" END OF DIAGNOSTIC")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
