#!/usr/bin/env python3
"""
Carry-forward evaluation: Q and W persist across episode boundaries.

Wraps the existing historical_bank_evaluate.py with minimal changes:
  - Q_T of episode n becomes Q_0 of episode n+1
  - W_T of episode n becomes W_0 of episode n+1
  - Terminal penalty alpha*Q_T^2 only applied at the VERY LAST episode
  - Running penalty phi*int(Q^2)dt accumulates across all episodes
  - Baselines (OU, Z-score) also carry forward for fair comparison

This does NOT modify any code in src/. It imports the same policy bank,
features, and overlay logic from the original evaluation script.

Usage:
    python scripts/historical_bank_evaluate_carryforward.py \
        --data-dir data/historical \
        --results-dir results/historical \
        --config config/historical_bank.yaml \
        --overlay all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.phase2_core import (
    LOGSIG_DIMS,
    build_time_augmented_path,
    compute_logsig_pool,
    compute_windowed_logsig_pool,
    format_float_tag,
)
from src.policy import DNNPolicy, LinearPolicy
from src.risk_overlay import get_overlay, OVERLAYS

# Import shared helpers from the original evaluation script
from scripts.historical_bank_evaluate import (
    K_EVAL,
    T_EVAL,
    PCA_PARAM_NAMES,
    _build_grid_matrix,
    _standardise_matrix,
    find_closest_grid_point,
    _find_best_seed_policy,
    _load_norm_stats_from_feature_dir,
    _load_all_bank_policies,
    _compute_real_features,
    _assemble_features,
    _find_most_recent_cal,
    lo_corrected_sharpe,
    deflated_sharpe,
)


# ---------------------------------------------------------------------------
# Carry-forward rollout: signature policy
# ---------------------------------------------------------------------------

def _rollout_carryforward_signature(
    z_np: np.ndarray,
    prefix_raw: np.ndarray,
    window_feats_raw: list[np.ndarray],
    dates_window: np.ndarray,
    bar_start_global: int,
    spread_full: np.ndarray,
    bank: dict[int, dict],
    cal_by_date: dict[str, dict],
    all_dates_sorted: list[str],
    grid_matrix_std: np.ndarray,
    grid_means: np.ndarray,
    grid_stds: np.ndarray,
    grid_points: list[dict],
    overlay,
    config: dict,
    dim_n: int,
    Q_init: float = 0.0,
    W_init: float = 0.0,
    running_q2_init: float = 0.0,
    q_max: float | None = None,
) -> tuple[float, dict]:
    """Signature rollout with carry-forward state.

    Same as _rollout_daily_recal_signature but accepts initial Q, W, running_q2.
    Terminal penalty is NOT applied here — caller decides when to apply it.
    """
    K = z_np.shape[1] - 1
    dt = T_EVAL / K_EVAL
    phi = float(config["phi"])
    eta = float(config.get("eta", 0.0))
    c = float(config.get("c", 0.00015))
    v_bar_base = float(config["v_bar"])

    Q = Q_init
    W = W_init
    running_q2 = running_q2_init

    current_date = None
    policy = None
    features = None
    effective_v_bar = v_bar_base
    gp_idx = -1
    n_recals = 0
    day_log = []

    day_v_sum = 0.0
    day_v_abs_sum = 0.0
    day_v_count = 0
    day_pnl = 0.0
    day_cost = 0.0
    day_v_max = 0.0

    for k in range(K):
        bar_date = dates_window[k]

        if bar_date != current_date:
            if current_date is not None and day_log:
                day_log[-1]["Q_end"] = round(Q, 6)
                day_log[-1]["W_end"] = round(W, 6)
                day_log[-1]["day_pnl"] = round(day_pnl, 6)
                day_log[-1]["day_cost"] = round(day_cost, 6)
                day_log[-1]["day_v_mean"] = round(day_v_sum / max(day_v_count, 1), 6)
                day_log[-1]["day_v_abs_mean"] = round(day_v_abs_sum / max(day_v_count, 1), 6)
                day_log[-1]["day_v_max"] = round(day_v_max, 6)
                day_log[-1]["day_n_bars"] = day_v_count

            current_date = bar_date
            day_v_sum = 0.0
            day_v_abs_sum = 0.0
            day_v_count = 0
            day_pnl = 0.0
            day_cost = 0.0
            day_v_max = 0.0

            cal = _find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)
            if cal is not None:
                new_gp_idx, match_dist, match_oob = find_closest_grid_point(
                    cal, grid_matrix_std, grid_means, grid_stds,
                )
                global_bar = bar_start_global + k
                decision = overlay.evaluate(spread_full, global_bar)

                if not decision.trade:
                    effective_v_bar = 0.0
                else:
                    effective_v_bar = v_bar_base * decision.sizing

                if new_gp_idx in bank:
                    entry = bank[new_gp_idx]
                    policy = entry["policy"]
                    gp_idx = new_gp_idx

                    if entry["norm_stats"] is not None:
                        features = _assemble_features(
                            prefix_raw, window_feats_raw,
                            entry["norm_stats"], dim_n,
                        )
                    else:
                        features = None

                n_recals += 1
                day_log.append({
                    "date": bar_date, "step": k, "gp": gp_idx,
                    "trade": decision.trade,
                    "sizing": decision.sizing,
                    "Z_start": round(float(z_np[0, k]), 6),
                    "Q_start": round(Q, 6),
                    "match_dist": round(match_dist, 4),
                    "match_oob": match_oob,
                })

        # Policy action
        if policy is not None and features is not None and effective_v_bar > 0:
            feat_k = features[:, k, :]
            with torch.no_grad():
                raw_v = policy(feat_k)
            v_k = float(torch.clamp(raw_v, -effective_v_bar, effective_v_bar).item())
        else:
            v_k = 0.0

        # Hard Q clamp: constrain v so |Q + v*dt| <= q_max
        if q_max is not None and v_k != 0.0:
            v_lo = max((-q_max - Q) / dt, -effective_v_bar)
            v_hi = min((q_max - Q) / dt, effective_v_bar)
            v_k = max(v_lo, min(v_hi, v_k))

        dZ = z_np[0, k + 1] - z_np[0, k]
        pnl_bar = Q * dZ
        cost_bar = eta * v_k * v_k * dt + c * abs(v_k) * dt
        running_q2 += Q * Q * dt
        W += pnl_bar - cost_bar
        Q += v_k * dt

        day_v_sum += v_k
        day_v_abs_sum += abs(v_k)
        day_v_count += 1
        day_pnl += pnl_bar
        day_cost += cost_bar
        day_v_max = max(day_v_max, abs(v_k))

    # Flush last day
    if day_log:
        day_log[-1]["Q_end"] = round(Q, 6)
        day_log[-1]["W_end"] = round(W, 6)
        day_log[-1]["day_pnl"] = round(day_pnl, 6)
        day_log[-1]["day_cost"] = round(day_cost, 6)
        day_log[-1]["day_v_mean"] = round(day_v_sum / max(day_v_count, 1), 6)
        day_log[-1]["day_v_abs_mean"] = round(day_v_abs_sum / max(day_v_count, 1), 6)
        day_log[-1]["day_v_max"] = round(day_v_max, 6)
        day_log[-1]["day_n_bars"] = day_v_count

    # No terminal penalty here — caller applies it only on the last episode
    aux = {
        "Q_T": Q, "W_T": W, "running_q2": running_q2,
        "n_recals": n_recals, "day_log": day_log,
    }
    return W, aux


# ---------------------------------------------------------------------------
# Carry-forward rollout: baselines
# ---------------------------------------------------------------------------

def _rollout_carryforward_baseline(
    z_np: np.ndarray,
    dates_window: np.ndarray,
    bar_start_global: int,
    spread_full: np.ndarray,
    cal_by_date: dict[str, dict],
    all_dates_sorted: list[str],
    overlay,
    config: dict,
    rule_name: str,
    Q_init: float = 0.0,
    W_init: float = 0.0,
    running_q2_init: float = 0.0,
    z_mean_init: float = 0.0,
    z_std_init: float = 1e-3,
    mu_init: float = 0.0,
    q_max: float | None = None,
) -> dict:
    """Baseline rollout with carry-forward state."""
    K = z_np.shape[1] - 1
    dt = T_EVAL / K_EVAL
    phi = float(config["phi"])
    eta = float(config.get("eta", 0.0))
    c = float(config.get("c", 0.00015))
    v_bar_base = float(config["v_bar"])

    Q = Q_init
    W = W_init
    running_q2 = running_q2_init
    mu_est = mu_init
    z_mean = z_mean_init
    z_std = z_std_init

    current_date = None
    effective_v_bar = v_bar_base

    for k in range(K):
        bar_date = dates_window[k]

        if bar_date != current_date:
            current_date = bar_date
            cal = _find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)
            if cal is not None:
                mu_est = cal.get("mu", 0.0)

            global_bar = bar_start_global + k
            decision = overlay.evaluate(spread_full, global_bar)
            if not decision.trade:
                effective_v_bar = 0.0
            else:
                effective_v_bar = v_bar_base * decision.sizing

            past_spread = spread_full[:global_bar]
            if len(past_spread) > 10:
                z_mean = float(past_spread.mean())
                z_std = max(float(past_spread.std()), 1e-8)

        z_k = z_np[0, k]
        if rule_name == "no_trade" or effective_v_bar == 0.0:
            v_k = 0.0
        elif rule_name == "ou_linear":
            v_k = -1.0 * (z_k - mu_est) - 0.5 * Q
            v_k = max(-effective_v_bar, min(effective_v_bar, v_k))
        elif rule_name == "zscore":
            score = (z_k - z_mean) / z_std
            if abs(score) >= 1.5:
                target = -np.sign(score)
            elif abs(score) <= 0.5:
                target = 0.0
            else:
                target = Q
            v_k = (target - Q) / dt
            v_k = max(-effective_v_bar, min(effective_v_bar, v_k))
        else:
            v_k = 0.0

        # Hard Q clamp: constrain v so |Q + v*dt| <= q_max
        if q_max is not None and v_k != 0.0:
            v_lo = max((-q_max - Q) / dt, -effective_v_bar)
            v_hi = min((q_max - Q) / dt, effective_v_bar)
            v_k = max(v_lo, min(v_hi, v_k))

        dZ = z_np[0, k + 1] - z_np[0, k]
        running_q2 += Q * Q * dt
        W += Q * dZ - eta * v_k * v_k * dt - c * abs(v_k) * dt
        Q += v_k * dt

    return {
        "W_T": W, "Q_T": Q, "running_q2": running_q2,
        "mu_est": mu_est, "z_mean": z_mean, "z_std": z_std,
    }


# ---------------------------------------------------------------------------
# CLI — mirrors original but with carry-forward
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Carry-forward evaluation of pre-trained policy bank."
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--results-dir", default="results/historical")
    parser.add_argument("--config", default="config/historical_bank.yaml")
    parser.add_argument("--runs-root", default="results/phase2/runs")
    parser.add_argument("--liquidation-runs-root", default=None,
                        help="If set, use this policy bank for the FINAL episode "
                             "(e.g. conservative alpha=1.0 policy for orderly liquidation)")
    parser.add_argument("--features-root", default="results/phase2/features")
    parser.add_argument("--pair-name", default="petroleum")
    parser.add_argument("--N", type=int, default=4)
    parser.add_argument("--arch", type=str, default="adnn", choices=["alin", "adnn"])
    parser.add_argument("--windows", type=str, default="5,20,50")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--overlay", type=str, default="all",
                        choices=list(OVERLAYS.keys()) + ["all"])
    parser.add_argument("--oos-start", type=str, default="2021-01-01")
    parser.add_argument("--run-id-prefix", type=str, default="hist_bank_gp",
                        help="Run ID prefix for policy dirs.")
    parser.add_argument("--liquidation-run-id-prefix", type=str, default="hist_bank_gp",
                        help="Run ID prefix for liquidation policy dirs.")
    parser.add_argument("--q-max", type=float, default=None,
                        help="Hard position limit |Q| <= q_max. Applied to all strategies.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="If set, write output JSONs here instead of results-dir/pair-name.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pair_name = args.pair_name
    ms_windows = sorted(int(w) for w in args.windows.split(","))
    seeds = sorted(int(s) for s in args.seeds.split(","))
    dim_n = LOGSIG_DIMS[args.N]

    # --- Load data (same as original) ---
    print(f"[carryforward] Loading hourly data for {pair_name}...")
    hourly_path = os.path.join(args.data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    CT = "America/Chicago"
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["date_str"] = df["date"].astype(str)

    # --- Load calibrations & rolling hedge ratio ---
    cal_path = os.path.join(args.results_dir, pair_name, "calibrations.json")
    with open(cal_path) as f:
        cal_data = json.load(f)
    calibrations = cal_data["calibrations"]
    print(f"  calibrations: {len(calibrations)} total")

    lp1 = np.log(df["close_HO"].values.astype(np.float64))
    lp2 = np.log(df["close_RB"].values.astype(np.float64))

    cal_hedge_by_date = {}
    cal_alpha_by_date = {}
    for c_rec in calibrations:
        cal_hedge_by_date[c_rec["date"]] = c_rec.get("hedge_ratio", 1.0)
        cal_alpha_by_date[c_rec["date"]] = c_rec.get("alpha_kalman", 0.0)
    cal_dates_sorted = sorted(cal_hedge_by_date.keys())

    date_strs = df["date_str"].values
    hedge_ratios = np.empty(len(df), dtype=np.float64)
    alpha_values = np.empty(len(df), dtype=np.float64)
    current_hr = cal_hedge_by_date.get(cal_dates_sorted[0], 1.0)
    current_al = cal_alpha_by_date.get(cal_dates_sorted[0], 0.0)
    cal_idx = 0
    for i in range(len(df)):
        d = date_strs[i]
        while cal_idx < len(cal_dates_sorted) - 1 and cal_dates_sorted[cal_idx + 1] <= d:
            cal_idx += 1
        if cal_dates_sorted[cal_idx] <= d:
            current_hr = cal_hedge_by_date[cal_dates_sorted[cal_idx]]
            current_al = cal_alpha_by_date[cal_dates_sorted[cal_idx]]
        hedge_ratios[i] = current_hr
        alpha_values[i] = current_al

    df["spread"] = lp1 - alpha_values - hedge_ratios * lp2

    # --- Spread context ---
    CONTRACT_SIZE = 42_000
    oos_mask_data = df["date_str"] >= args.oos_start
    ho_oos_mean = float(df.loc[oos_mask_data, "close_HO"].mean())
    dollar_per_unit = ho_oos_mean * CONTRACT_SIZE

    # --- Load grid & bank ---
    grid_path = os.path.join(args.results_dir, pair_name, "param_grid.json")
    with open(grid_path) as f:
        grid_data = json.load(f)
    n_grid = grid_data["n_grid_points"]
    print(f"  grid: {n_grid} points")

    features_root = config.get("phase2", {}).get("features_root", args.features_root)
    print(f"[carryforward] Loading bank policies from {args.runs_root}...")
    bank = _load_all_bank_policies(
        args.runs_root, features_root, grid_data["grid_points"], seeds,
        N=args.N, arch=args.arch, hidden=args.hidden, windows=ms_windows,
        run_id_prefix=args.run_id_prefix,
    )
    n_with_stats = sum(1 for v in bank.values() if v["norm_stats"] is not None)
    print(f"  {len(bank)}/{n_grid} policies loaded, {n_with_stats} with norm_stats")

    if not bank:
        print("ERROR: No trained bank policies found. Exiting.")
        sys.exit(1)

    # Optional: load a separate policy bank for the final episode (liquidation)
    liquidation_bank = None
    if args.liquidation_runs_root:
        print(f"[carryforward] Loading LIQUIDATION bank from {args.liquidation_runs_root}...")
        liquidation_bank = _load_all_bank_policies(
            args.liquidation_runs_root, features_root,
            grid_data["grid_points"], seeds,
            N=args.N, arch=args.arch, hidden=args.hidden, windows=ms_windows,
            run_id_prefix=args.liquidation_run_id_prefix,
        )
        n_liq = sum(1 for v in liquidation_bank.values() if v["norm_stats"] is not None)
        print(f"  {len(liquidation_bank)}/{n_grid} liquidation policies loaded, {n_liq} with norm_stats")

    # --- Setup ---
    spread_full = df["spread"].values.astype(np.float64)
    dates_full = df["date_str"].values

    oos_mask = dates_full >= args.oos_start
    oos_start_bar = int(np.argmax(oos_mask))
    oos_n_bars = len(spread_full) - oos_start_bar
    n_windows = oos_n_bars // K_EVAL

    cal_by_date = {c_rec["date"]: c_rec for c_rec in calibrations}
    grid_points = grid_data["grid_points"]
    grid_matrix = _build_grid_matrix(grid_points)
    grid_matrix_std, grid_means, grid_stds = _standardise_matrix(grid_matrix)
    all_dates_sorted_list = sorted(set(dates_full))

    alpha = float(config["alpha"])
    phi = float(config["phi"])

    q_max = args.q_max
    if q_max is not None:
        print(f"[carryforward] Hard position limit: |Q| <= {q_max}")

    overlay_variants = list(OVERLAYS.keys()) if args.overlay == "all" else [args.overlay]
    out_dir = args.output_dir if args.output_dir else os.path.join(args.results_dir, pair_name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for ov_name in overlay_variants:
        print(f"\n{'='*60}")
        print(f"[carryforward] overlay={ov_name}, K={K_EVAL}, N={args.N}")
        print(f"{'='*60}")
        print(f"  OOS bars: {oos_n_bars} (from bar {oos_start_bar})")
        print(f"  Episodes: {n_windows} x K={K_EVAL}")

        overlay = get_overlay(ov_name)

        # Carry-forward state
        sig_Q, sig_W, sig_rq2 = 0.0, 0.0, 0.0
        ou_Q, ou_W, ou_rq2, ou_mu = 0.0, 0.0, 0.0, 0.0
        zs_Q, zs_W, zs_rq2, zs_zmean, zs_zstd = 0.0, 0.0, 0.0, 0.0, 1e-3
        nt_Q, nt_W, nt_rq2 = 0.0, 0.0, 0.0

        results_by_window = []
        gp_usage_count = {}

        for w_idx in range(n_windows):
            bar_start = oos_start_bar + w_idx * K_EVAL
            bar_end = bar_start + K_EVAL + 1
            z_test = spread_full[bar_start:bar_end]
            if len(z_test) < K_EVAL + 1:
                break

            z_np = z_test.reshape(1, -1)
            dates_window = dates_full[bar_start:bar_end]
            first_date = dates_window[0]
            last_date = dates_window[-1]

            is_last = (w_idx == n_windows - 1)

            # --- Baselines with carry-forward ---
            nt_res = _rollout_carryforward_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted_list, overlay, config,
                "no_trade", nt_Q, nt_W, nt_rq2, q_max=q_max,
            )
            nt_Q, nt_W, nt_rq2 = nt_res["Q_T"], nt_res["W_T"], nt_res["running_q2"]

            ou_res = _rollout_carryforward_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted_list, overlay, config,
                "ou_linear", ou_Q, ou_W, ou_rq2, mu_init=ou_mu, q_max=q_max,
            )
            ou_Q, ou_W, ou_rq2 = ou_res["Q_T"], ou_res["W_T"], ou_res["running_q2"]
            ou_mu = ou_res["mu_est"]

            zs_res = _rollout_carryforward_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted_list, overlay, config,
                "zscore", zs_Q, zs_W, zs_rq2,
                z_mean_init=zs_zmean, z_std_init=zs_zstd, q_max=q_max,
            )
            zs_Q, zs_W, zs_rq2 = zs_res["Q_T"], zs_res["W_T"], zs_res["running_q2"]
            zs_zmean, zs_zstd = zs_res["z_mean"], zs_res["z_std"]

            # Episode-local W for per-episode reporting
            ep_W_ou = ou_W - (ou_W - (ou_res["W_T"] - ou_W + ou_W))  # just use current
            # Simpler: track W_before
            # Actually let's just record cumulative values

            window_result = {
                "window": w_idx,
                "date_start": first_date,
                "date_end": last_date,
                "bar_start": int(bar_start),
                "bar_end": int(bar_end),
                "K": K_EVAL,
                "cumW_no_trade": round(nt_W, 6),
                "cumW_ou_linear": round(ou_W, 6),
                "cumW_zscore": round(zs_W, 6),
                "cumQ_ou_linear": round(ou_Q, 6),
                "cumQ_zscore": round(zs_Q, 6),
            }

            # --- Signature policy with carry-forward ---
            # Use liquidation bank for the final episode if available
            active_bank = bank
            if is_last and liquidation_bank is not None:
                active_bank = liquidation_bank
                print(f"  [FINAL EPISODE] Switching to liquidation policy bank")

            try:
                z_test_torch = torch.from_numpy(z_np)
                prefix_raw, window_feats_raw = _compute_real_features(
                    z_test_torch, T_EVAL, K_EVAL, args.N, ms_windows,
                )

                W_before_sig = sig_W
                _, sig_aux = _rollout_carryforward_signature(
                    z_np, prefix_raw, window_feats_raw,
                    dates_window, bar_start, spread_full,
                    active_bank, cal_by_date, all_dates_sorted_list,
                    grid_matrix_std, grid_means, grid_stds, grid_points,
                    overlay, config, dim_n,
                    Q_init=sig_Q, W_init=sig_W, running_q2_init=sig_rq2,
                    q_max=q_max,
                )
                sig_Q = sig_aux["Q_T"]
                sig_W = sig_aux["W_T"]
                sig_rq2 = sig_aux["running_q2"]

                window_result["cumW_signature"] = round(sig_W, 6)
                window_result["cumQ_signature"] = round(sig_Q, 6)
                window_result["ep_W_signature"] = round(sig_W - W_before_sig, 6)
                window_result["n_recalibrations"] = sig_aux["n_recals"]
                window_result["day_log"] = sig_aux["day_log"]

                # Track GP usage
                for d in sig_aux["day_log"]:
                    gp = d["gp"]
                    gp_usage_count[gp] = gp_usage_count.get(gp, 0) + 1

            except Exception as e:
                print(f"  window {w_idx} ({first_date}): signature eval failed: {e}")
                window_result["cumW_signature"] = None

            results_by_window.append(window_result)

            if w_idx % 10 == 0 or is_last:
                cw_sig = window_result.get("cumW_signature", "N/A")
                cw_sig_str = f"{cw_sig:.6f}" if isinstance(cw_sig, float) else "N/A"
                print(f"  window {w_idx}/{n_windows} ({first_date}-{last_date}): "
                      f"cumW_sig={cw_sig_str} Q_sig={sig_Q:.4f} "
                      f"cumW_ou={ou_W:.6f} cumW_zs={zs_W:.6f}")

        # --- Final aggregate ---
        # Terminal penalty only on the FINAL state
        final_penalty_sig = alpha * sig_Q * sig_Q
        final_penalty_ou = alpha * ou_Q * ou_Q
        final_penalty_zs = alpha * zs_Q * zs_Q

        J_final_sig = sig_W - final_penalty_sig - phi * sig_rq2
        J_final_ou = ou_W - final_penalty_ou - phi * ou_rq2
        J_final_zs = zs_W - final_penalty_zs - phi * zs_rq2

        aggregate = {
            "n_windows": n_windows,
            "mode": "carry_forward",
            # Signature
            "W_total_signature": round(sig_W, 6),
            "Q_final_signature": round(sig_Q, 6),
            "penalty_terminal_sig": round(final_penalty_sig, 6),
            "penalty_running_sig": round(phi * sig_rq2, 6),
            "J_final_signature": round(J_final_sig, 6),
            "dollar_pnl_signature": round(sig_W * dollar_per_unit, 0),
            # OU
            "W_total_ou": round(ou_W, 6),
            "Q_final_ou": round(ou_Q, 6),
            "penalty_terminal_ou": round(final_penalty_ou, 6),
            "penalty_running_ou": round(phi * ou_rq2, 6),
            "J_final_ou": round(J_final_ou, 6),
            # Z-score
            "W_total_zscore": round(zs_W, 6),
            "Q_final_zscore": round(zs_Q, 6),
            "penalty_terminal_zs": round(final_penalty_zs, 6),
            "penalty_running_zs": round(phi * zs_rq2, 6),
            "J_final_zscore": round(J_final_zs, 6),
            # No-trade
            "W_total_notrade": round(nt_W, 6),
            # Context
            "dollar_per_spread_unit": round(dollar_per_unit, 0),
        }

        # Per-episode W for Sharpe calculation
        ep_W_sigs = []
        for i, w in enumerate(results_by_window):
            if w.get("ep_W_signature") is not None:
                ep_W_sigs.append(w["ep_W_signature"])
        if ep_W_sigs:
            aggregate["lo_sharpe_W_signature"] = round(
                lo_corrected_sharpe(np.array(ep_W_sigs)), 4
            )

        print(f"\n  === Carry-Forward Aggregate ({ov_name}) ===")
        for k, v in aggregate.items():
            print(f"    {k}: {v}")

        output = {
            "oos_start": args.oos_start,
            "K_eval": K_EVAL,
            "T_eval": T_EVAL,
            "N": args.N,
            "windows": ms_windows,
            "overlay": ov_name,
            "mode": "carry_forward",
            "q_max": q_max,
            "n_bank_policies": len(bank),
            "liquidation_bank": args.liquidation_runs_root is not None,
            "results": results_by_window,
            "aggregate": aggregate,
            "grid_usage": {
                "unique_gp_count": len(gp_usage_count),
                "gp_histogram": {str(k): v for k, v in sorted(gp_usage_count.items())},
            },
        }

        out_path = os.path.join(
            out_dir, f"bank_eval_carryforward_overlay_{ov_name}.json"
        )
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"  Saved {out_path}")

    print(f"\n[carryforward] Done.")


if __name__ == "__main__":
    main()
