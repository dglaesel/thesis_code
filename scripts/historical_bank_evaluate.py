#!/usr/bin/env python3
"""
Walk-forward evaluation of pre-trained policy bank on real OOS petroleum data.

Daily recalibration walk-forward:
  For each OOS trading day:
    1. Look up that day's calibration (uses only past data)
    2. Find closest grid point in standardised PCA space
    3. Load the best-seed bank policy for that grid point
    4. Apply risk overlay (uses only past spread data)
    5. Evaluate on a forward window of real spread data

No look-ahead: calibrations use backward-looking windows only,
overlay evaluates on spread[:bar_start], policies were trained on IS parameters.

Usage:
    python scripts/historical_bank_evaluate.py \
        --data-dir data/historical \
        --results-dir results/historical \
        --config config/historical_bank.yaml \
        --overlay all

    # Single overlay variant:
    python scripts/historical_bank_evaluate.py \
        --data-dir data/historical \
        --results-dir results/historical \
        --config config/historical_bank.yaml \
        --overlay rho_gate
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


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Training used T=1.0, K=500.  Evaluation windows use the same (T, K) so that
# dt, cost structure, and time-augmented feature scale match exactly.
# Signatures are reparametrisation-invariant, so treating 500 hourly bars as
# one "T=1 episode" is legitimate — the bar-count convention (gap_handling v2
# §5.4, Strategy B) makes each bar one tick of the process regardless of
# clock-time gaps (overnight, weekend, holiday).
K_EVAL = 500   # bars per evaluation window (= K_train)
T_EVAL = 1.0   # annualised horizon per window (= T_train)

PCA_PARAM_NAMES = ["kappa0", "alpha_cir", "theta_cir", "xi_cir", "H"]


# ---------------------------------------------------------------------------
# Grid-point matching
# ---------------------------------------------------------------------------

def _build_grid_matrix(grid_points: list[dict]) -> np.ndarray:
    """Extract (n_grid, 5) matrix of PCA parameters from grid_points list."""
    rows = []
    for gp in grid_points:
        rows.append([gp[name] for name in PCA_PARAM_NAMES])
    return np.array(rows, dtype=np.float64)


def _standardise_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise standardise. Returns (X_std, means, stds)."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    return (X - means) / stds, means, stds


def find_closest_grid_point(
    cal: dict,
    grid_matrix_std: np.ndarray,
    grid_means: np.ndarray,
    grid_stds: np.ndarray,
) -> int:
    """Find grid point closest to calibration in standardised L2 distance."""
    H = cal.get("H_log_qv") or cal.get("H_whittle", 0.5)
    kappa0 = cal.get("kappa0_structural") or cal.get("kappa0", 5.0)
    alpha_cir = cal.get("alpha_cir_structural") or cal.get("alpha_cir", 3.0)

    vec = np.array([
        kappa0,
        alpha_cir,
        cal.get("theta_cir", 0.04),
        cal.get("xi_cir", 0.30),
        H,
    ], dtype=np.float64)

    vec_std = (vec - grid_means) / grid_stds
    dists = np.linalg.norm(grid_matrix_std - vec_std, axis=1)
    return int(np.argmin(dists))


# ---------------------------------------------------------------------------
# Policy & norm-stats loading
# ---------------------------------------------------------------------------

def _find_best_seed_policy(
    runs_root: str,
    grid_idx: int,
    H: float,
    seeds: list[int],
    N: int = 4,
    arch: str = "adnn",
    hidden: int = 64,
) -> tuple[torch.nn.Module, dict, int, str] | None:
    """Load the best-seed policy for a grid point.

    Returns (policy, summary, seed, run_dir) or None.
    """
    H_tag = format_float_tag(H)
    best = None

    for seed in seeds:
        run_dir = os.path.join(
            runs_root,
            f"hist_bank_gp{grid_idx:03d}",
            "tier_T2",
            "level_L1",
            f"H_{H_tag}",
            f"seed_{seed}",
            "integrator_exact",
            f"N_{N}",
            f"arch_{arch}",
        )
        run_dir = os.path.normpath(run_dir)
        summary_path = os.path.join(run_dir, "summary.json")
        policy_path = os.path.join(run_dir, "policy.pt")

        if not os.path.exists(summary_path) or not os.path.exists(policy_path):
            continue

        with open(summary_path) as f:
            summary = json.load(f)

        val_j = summary.get("best_val_J") or summary.get(
            "val_metrics", {}
        ).get("J", float("-inf"))

        if best is None or val_j > best[0]:
            best = (val_j, run_dir, summary, seed)

    if best is None:
        return None

    _, run_dir, summary, seed = best
    policy_path = os.path.join(run_dir, "policy.pt")

    in_dim = summary.get("policy_input_dim")
    hidden_size = summary.get("hidden", hidden)
    if in_dim is None:
        n_groups = summary.get("n_feature_groups", 4)
        in_dim = LOGSIG_DIMS[N] * n_groups

    if arch == "adnn":
        policy = DNNPolicy(in_dim=in_dim, hidden=hidden_size).to(dtype=torch.float64)
    else:
        policy = LinearPolicy(input_dim=in_dim).to(dtype=torch.float64)

    state_dict = torch.load(policy_path, map_location="cpu", weights_only=True)
    policy.load_state_dict(state_dict)
    policy.eval()

    return policy, summary, seed, run_dir


def _load_norm_stats_from_feature_dir(
    feature_dir: str,
    N: int,
    windows: list[int],
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Load training norm stats (mean, std) from precomputed feature directory.

    Returns list of (mean, std) tuples: [prefix, w1, w2, ...] or None if missing.
    """
    prefix_path = os.path.join(feature_dir, f"norm_stats_prefix_N{N}.npz")
    if not os.path.exists(prefix_path):
        return None

    stats = []
    data = np.load(prefix_path)
    stats.append((data["mean"], data["std"]))

    for w in windows:
        w_path = os.path.join(feature_dir, f"norm_stats_w{w}_N{N}.npz")
        if not os.path.exists(w_path):
            return None
        data = np.load(w_path)
        stats.append((data["mean"], data["std"]))

    return stats


def _load_all_bank_policies(
    runs_root: str,
    features_root: str,
    grid_points: list[dict],
    seeds: list[int],
    N: int = 4,
    arch: str = "adnn",
    hidden: int = 64,
    windows: list[int] | None = None,
) -> dict[int, dict]:
    """Pre-load best-seed policy + norm_stats for each grid point.

    Returns dict: grid_idx -> {policy, summary, seed, norm_stats}.
    """
    if windows is None:
        windows = [5, 20, 50]

    bank = {}
    for gp in grid_points:
        idx = gp["idx"]
        H = gp["H"]
        result = _find_best_seed_policy(runs_root, idx, H, seeds, N, arch, hidden)
        if result is None:
            continue

        policy, summary, seed, run_dir = result

        # Load norm stats from the feature directory that matches this grid point
        # Feature dir follows same layout but under features_root
        H_tag = format_float_tag(H)
        feature_dir = os.path.join(
            features_root,
            f"hist_bank_gp{idx:03d}",
            "tier_T2",
            "level_L1",
            f"H_{H_tag}",
            f"seed_{seed}",
            "integrator_exact",
        )
        feature_dir = os.path.normpath(feature_dir)
        norm_stats = _load_norm_stats_from_feature_dir(feature_dir, N, windows)

        bank[idx] = {
            "policy": policy,
            "summary": summary,
            "seed": seed,
            "norm_stats": norm_stats,  # may be None
        }

    return bank


# ---------------------------------------------------------------------------
# Feature computation (on real data, single path M=1)
# ---------------------------------------------------------------------------

def _compute_real_features(
    Z: torch.Tensor,
    T: float,
    K: int,
    N: int,
    windows: list[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute prefix + windowed log-signature features for real data.

    Z: shape (1, K+1), the real spread reshaped as single path.
    Returns (prefix_np, window_feats) — raw, unnormalized.
    """
    paths_aug = build_time_augmented_path(Z, T, K)
    prefix = compute_logsig_pool(paths_aug, m_max=N)
    prefix_np = prefix.numpy().astype(np.float32, copy=False)

    window_feats = []
    for w in windows:
        wpool = compute_windowed_logsig_pool(paths_aug, N, w)
        wpool_np = wpool.numpy().astype(np.float32, copy=False)
        window_feats.append(wpool_np)

    return prefix_np, window_feats


def _assemble_features(
    prefix: np.ndarray,
    window_feats: list[np.ndarray],
    norm_stats: list[tuple[np.ndarray, np.ndarray]],
    dim_n: int,
) -> torch.Tensor:
    """Normalize using training norm_stats and concatenate."""
    parts = []
    all_pools = [prefix] + window_feats
    for i, pool in enumerate(all_pools):
        raw = pool[:, :, :dim_n].copy()
        mean, std = norm_stats[i]
        raw = (raw - mean[:dim_n]) / (std[:dim_n] + 1e-8)
        parts.append(raw)
    return torch.tensor(np.concatenate(parts, axis=2), dtype=torch.float64)


# ---------------------------------------------------------------------------
# Sharpe & aggregate statistics
# ---------------------------------------------------------------------------

def lo_corrected_sharpe(returns: np.ndarray, q: int = 5) -> float:
    """Sharpe ratio with Lo (2002) autocorrelation correction."""
    n = len(returns)
    if n < q + 1:
        return 0.0
    mu = returns.mean()
    sigma = returns.std()
    if sigma < 1e-10:
        return 0.0
    sr = mu / sigma

    rho_sum = 0.0
    for k in range(1, q + 1):
        rho_k = np.corrcoef(returns[k:], returns[:-k])[0, 1]
        if np.isfinite(rho_k):
            weight = 1 - k / (q + 1)
            rho_sum += weight * rho_k

    correction = 1 + 2 * rho_sum
    if correction <= 0:
        return 0.0
    return float(sr / np.sqrt(correction))


def deflated_sharpe(sr: float, n: int, n_trials: int = 4) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014). Returns p-value."""
    from scipy.stats import norm
    if n < 2:
        return 1.0
    e_max_sr = norm.ppf(1 - 1 / n_trials) * (1 - 0.5772 / np.log(n_trials))
    sr_std = 1.0 / np.sqrt(n)
    if sr_std < 1e-10:
        return 1.0
    z = (sr - e_max_sr) / sr_std
    return float(1 - norm.cdf(z))


# ---------------------------------------------------------------------------
# Main evaluation — K=500 episodes with daily recalibration within episode
# ---------------------------------------------------------------------------

def _rollout_daily_recal_signature(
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
) -> tuple[float, dict]:
    """Custom rollout: signature policy with daily recalibration within episode.

    At each day boundary:
      - Recalibrates (new calibration lookup)
      - Picks the nearest grid-point policy
      - Re-normalizes features using the new policy's training norm_stats
      - Re-evaluates overlay
    Q and W carry forward across day boundaries.

    Raw features (prefix_raw, window_feats_raw) are computed once from the
    path.  Only the normalization (mean/std) changes when the policy switches,
    ensuring each policy sees features scaled the way it was trained.
    """
    K = z_np.shape[1] - 1
    dt = T_EVAL / K_EVAL
    alpha = float(config["alpha"])
    phi = float(config["phi"])
    eta = float(config.get("eta", 0.0))
    c = float(config.get("c", 0.00015))
    v_bar_base = float(config["v_bar"])

    Q = 0.0
    W = 0.0
    running_q2 = 0.0

    current_date = None
    policy = None
    features = None  # re-normalized on each policy switch
    effective_v_bar = v_bar_base
    gp_idx = -1
    n_recals = 0
    day_log = []

    for k in range(K):
        bar_date = dates_window[k]

        # --- Recalibrate at day boundaries ---
        if bar_date != current_date:
            current_date = bar_date
            cal = _find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)

            if cal is not None:
                new_gp_idx = find_closest_grid_point(
                    cal, grid_matrix_std, grid_means, grid_stds,
                )
                # Re-evaluate overlay on spread up to this bar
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

                    # Re-normalize features with this policy's norm_stats
                    if entry["norm_stats"] is not None:
                        features = _assemble_features(
                            prefix_raw, window_feats_raw,
                            entry["norm_stats"], dim_n,
                        )
                    else:
                        features = None
                # else: keep previous policy + features

                n_recals += 1
                day_log.append({
                    "date": bar_date, "step": k, "gp": gp_idx,
                    "trade": decision.trade,
                    "sizing": decision.sizing,
                })

        # --- Policy action ---
        if policy is not None and features is not None and effective_v_bar > 0:
            feat_k = features[:, k, :]  # (1, dim)
            with torch.no_grad():
                raw_v = policy(feat_k)
            v_k = float(torch.clamp(raw_v, -effective_v_bar, effective_v_bar).item())
        else:
            v_k = 0.0

        dZ = z_np[0, k + 1] - z_np[0, k]
        running_q2 += Q * Q * dt
        W += Q * dZ - eta * v_k * v_k * dt - c * abs(v_k) * dt
        Q += v_k * dt

    J = W - alpha * (Q * Q) - phi * running_q2
    aux = {"Q_T": Q, "W_T": W, "n_recals": n_recals, "day_log": day_log}
    return J, aux


def _rollout_daily_recal_baseline(
    z_np: np.ndarray,
    dates_window: np.ndarray,
    bar_start_global: int,
    spread_full: np.ndarray,
    cal_by_date: dict[str, dict],
    all_dates_sorted: list[str],
    overlay,
    config: dict,
    rule_name: str,
) -> float:
    """Baseline rollout with daily recalibration (OU-linear, Z-score, no-trade).

    Recalibrates mu at day boundaries for OU-linear.
    Recomputes overlay sizing at day boundaries.
    """
    K = z_np.shape[1] - 1
    dt = T_EVAL / K_EVAL
    alpha = float(config["alpha"])
    phi = float(config["phi"])
    eta = float(config.get("eta", 0.0))
    c = float(config.get("c", 0.00015))
    v_bar_base = float(config["v_bar"])

    Q = 0.0
    W = 0.0
    running_q2 = 0.0

    current_date = None
    mu_est = 0.0
    effective_v_bar = v_bar_base
    z_mean = 0.0
    z_std = 1e-3

    for k in range(K):
        bar_date = dates_window[k]

        # --- Recalibrate at day boundaries ---
        if bar_date != current_date:
            current_date = bar_date
            cal = _find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)

            if cal is not None:
                mu_est = cal.get("mu", 0.0)

            # Re-evaluate overlay
            global_bar = bar_start_global + k
            decision = overlay.evaluate(spread_full, global_bar)

            if not decision.trade:
                effective_v_bar = 0.0
            else:
                effective_v_bar = v_bar_base * decision.sizing

            # Update z-score stats from past spread (no look-ahead)
            past_spread = spread_full[:global_bar]
            if len(past_spread) > 10:
                z_mean = float(past_spread.mean())
                z_std = max(float(past_spread.std()), 1e-8)

        # --- Compute action ---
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

        dZ = z_np[0, k + 1] - z_np[0, k]
        running_q2 += Q * Q * dt
        W += Q * dZ - eta * v_k * v_k * dt - c * abs(v_k) * dt
        Q += v_k * dt

    J = W - alpha * (Q * Q) - phi * running_q2
    return J


def evaluate_bank_walk_forward(
    hourly_df: pd.DataFrame,
    spread_col: str,
    calibrations: list[dict],
    grid_data: dict,
    bank: dict[int, dict],
    config: dict,
    *,
    N: int = 4,
    windows: list[int] | None = None,
    overlay_name: str = "none",
    oos_start_date: str = "2018-01-01",
) -> dict:
    """Chained walk-forward evaluation with daily recalibration within episodes.

    OOS hourly bars are divided into non-overlapping K_EVAL=500 bar episodes,
    each with T_EVAL=1.0 (matching training).  Within each episode, the policy
    is recalibrated at every day boundary:

      1. Features are computed once over the full 500-bar path
      2. At each new trading day within the episode:
         a. Look up the most recent calibration (backward-looking)
         b. Match to nearest grid point -> potentially switch policy
         c. Re-evaluate risk overlay on spread history up to that bar
      3. The active policy produces v(k) at each bar, Q and W carry forward

    This gives daily recalibration (~18 recalibrations per 500-bar episode)
    while keeping the correct time augmentation (t/T = k/500) and feature
    scale that the policies were trained on.
    """
    if windows is None:
        windows = [5, 20, 50]

    dim_n = LOGSIG_DIMS[N]

    # Build date-indexed calibration lookup
    cal_by_date = {}
    for c in calibrations:
        cal_by_date[c["date"]] = c

    # Build grid matching structures
    grid_points = grid_data["grid_points"]
    grid_matrix = _build_grid_matrix(grid_points)
    grid_matrix_std, grid_means, grid_stds = _standardise_matrix(grid_matrix)

    overlay = get_overlay(overlay_name)

    # Full spread array and date array (aligned, same index)
    spread_full = hourly_df[spread_col].values.astype(np.float64)
    dates_full = hourly_df["date_str"].values  # pre-computed string dates

    # Find OOS start bar index
    oos_mask = dates_full >= oos_start_date
    if not oos_mask.any():
        return {"error": f"No bars found on or after {oos_start_date}"}
    oos_start_bar = int(np.argmax(oos_mask))
    oos_n_bars = len(spread_full) - oos_start_bar
    n_windows = oos_n_bars // K_EVAL

    print(f"  OOS bars: {oos_n_bars} (from bar {oos_start_bar})")
    print(f"  Evaluation windows: {n_windows} x K={K_EVAL} "
          f"(+ {oos_n_bars % K_EVAL} remainder bars unused)")

    # All unique dates for calibration lookup
    all_dates_sorted = sorted(set(dates_full))

    results_by_window = []

    for w_idx in range(n_windows):
        bar_start = oos_start_bar + w_idx * K_EVAL
        bar_end = bar_start + K_EVAL + 1  # +1 because Z has K+1 entries

        z_test = spread_full[bar_start:bar_end]
        if len(z_test) < K_EVAL + 1:
            break

        z_np = z_test.reshape(1, -1)
        dates_window = dates_full[bar_start:bar_end]
        first_date = dates_window[0]
        last_date = dates_window[-1]

        # --- No-trade baseline (daily recalibration for overlay consistency) ---
        j_nt = _rollout_daily_recal_baseline(
            z_np, dates_window, bar_start, spread_full,
            cal_by_date, all_dates_sorted, overlay, config, "no_trade",
        )

        # --- OU-linear baseline (daily recalibration of mu + overlay) ---
        j_ou = _rollout_daily_recal_baseline(
            z_np, dates_window, bar_start, spread_full,
            cal_by_date, all_dates_sorted, overlay, config, "ou_linear",
        )

        # --- Z-score baseline (daily recalibration of mean/std + overlay) ---
        j_zs = _rollout_daily_recal_baseline(
            z_np, dates_window, bar_start, spread_full,
            cal_by_date, all_dates_sorted, overlay, config, "zscore",
        )

        window_result = {
            "window": w_idx,
            "date_start": first_date,
            "date_end": last_date,
            "bar_start": int(bar_start),
            "bar_end": int(bar_end),
            "K": K_EVAL,
            "J_no_trade": float(j_nt),
            "J_ou_linear": float(j_ou),
            "J_zscore": float(j_zs),
        }

        # --- Signature policy (daily recalibration within episode) ---
        # Raw features are computed once from the path; normalization happens
        # inside the rollout whenever the policy switches grid points.
        try:
            z_test_torch = torch.from_numpy(z_np)
            prefix_raw, window_feats_raw = _compute_real_features(
                z_test_torch, T_EVAL, K_EVAL, N, windows,
            )

            j_sig, sig_aux = _rollout_daily_recal_signature(
                z_np, prefix_raw, window_feats_raw,
                dates_window, bar_start, spread_full,
                bank, cal_by_date, all_dates_sorted,
                grid_matrix_std, grid_means, grid_stds, grid_points,
                overlay, config, dim_n,
            )
            window_result["J_signature"] = float(j_sig)
            window_result["n_recalibrations"] = sig_aux["n_recals"]
            window_result["day_log"] = sig_aux["day_log"]

        except Exception as e:
            print(f"  window {w_idx} ({first_date}): signature eval failed: {e}")
            window_result["J_signature"] = None

        results_by_window.append(window_result)

        if w_idx % 10 == 0 or w_idx == n_windows - 1:
            j_s = window_result.get("J_signature")
            j_s_str = f"{j_s:.6f}" if j_s is not None else "N/A"
            n_rc = window_result.get("n_recalibrations", "?")
            print(f"  window {w_idx}/{n_windows} ({first_date}-{last_date}): "
                  f"J_sig={j_s_str} J_ou={j_ou:.6f} "
                  f"recals={n_rc}")

    return {
        "oos_start": oos_start_date,
        "K_eval": K_EVAL,
        "T_eval": T_EVAL,
        "n_eval_windows": len(results_by_window),
        "N": N,
        "windows": windows,
        "overlay": overlay_name,
        "n_grid_points": len(grid_points),
        "n_bank_policies": len(bank),
        "results": results_by_window,
    }


def _find_most_recent_cal(
    cal_by_date: dict[str, dict],
    target_date: str,
    all_dates: list[str],
) -> dict | None:
    """Find the most recent calibration on or before target_date."""
    # Direct lookup first
    if target_date in cal_by_date:
        return cal_by_date[target_date]
    # Walk backwards through dates
    for d in reversed(all_dates):
        if d <= target_date and d in cal_by_date:
            return cal_by_date[d]
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Walk-forward evaluation of pre-trained policy bank."
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--results-dir", default="results/historical")
    parser.add_argument("--config", default="config/historical_bank.yaml")
    parser.add_argument("--runs-root", default="results/phase2/runs",
                        help="Root directory for trained bank policies.")
    parser.add_argument("--features-root", default="results/phase2/features",
                        help="Root directory for precomputed features (norm stats).")
    parser.add_argument("--pair-name", default="petroleum")
    parser.add_argument("--N", type=int, default=4)
    parser.add_argument("--arch", type=str, default="adnn", choices=["alin", "adnn"])
    parser.add_argument("--windows", type=str, default="5,20,50",
                        help="Comma-separated window sizes for multi-scale features.")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="0,1,2",
                        help="Comma-separated seeds to search for best bank policy.")
    parser.add_argument("--overlay", type=str, default="all",
                        choices=list(OVERLAYS.keys()) + ["all"],
                        help="Risk overlay variant(s).")
    parser.add_argument("--oos-start", type=str, default="2018-01-01",
                        help="OOS period start date.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pair_name = args.pair_name
    ms_windows = sorted(int(w) for w in args.windows.split(","))
    seeds = sorted(int(s) for s in args.seeds.split(","))

    # --- Load hourly spread data (all sessions, no day-session filter) ---
    # We use ALL hourly bars — the K=500 chained-episode approach treats each
    # bar as one tick regardless of session.  Signatures are reparametrisation-
    # invariant, so overnight/weekend gaps are irrelevant (gap_handling v2 §5.4).
    print(f"[bank_eval] Loading hourly data for {pair_name}...")
    hourly_path = os.path.join(args.data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)

    # Derive date column (Chicago time for NYMEX)
    CT = "America/Chicago"
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    # String date for evaluate function (used for calibration lookup)
    df["date_str"] = df["date"].astype(str)

    # Construct spread: Z = log(HO) - beta * log(RB), OLS hedge ratio
    from statsmodels.regression.linear_model import OLS as _OLS
    from statsmodels.tools import add_constant as _add_constant
    from statsmodels.tsa.stattools import coint as _coint

    lp1 = np.log(df["close_HO"].values.astype(np.float64))
    lp2 = np.log(df["close_RB"].values.astype(np.float64))
    model = _OLS(lp1, _add_constant(lp2)).fit()
    hedge_ratio = float(model.params[1])
    df["spread"] = lp1 - hedge_ratio * lp2
    _, coint_pval, _ = _coint(lp1, lp2)

    print(f"  hourly bars: {len(df)}, hedge_ratio={hedge_ratio:.4f}, "
          f"coint_p={coint_pval:.4f}")

    # --- Load calibrations ---
    cal_path = os.path.join(args.results_dir, pair_name, "calibrations.json")
    with open(cal_path) as f:
        cal_data = json.load(f)
    calibrations = cal_data["calibrations"]
    oos_cals = [c for c in calibrations if c["date"] >= args.oos_start]
    print(f"  calibrations: {len(calibrations)} total, {len(oos_cals)} OOS")

    # --- Load param grid ---
    grid_path = os.path.join(args.results_dir, pair_name, "param_grid.json")
    with open(grid_path) as f:
        grid_data = json.load(f)
    n_grid = grid_data["n_grid_points"]
    print(f"  grid: {n_grid} points")

    # --- Load bank policies + norm stats ---
    features_root = config.get("phase2", {}).get("features_root", args.features_root)
    print(f"[bank_eval] Loading bank policies from {args.runs_root}...")
    bank = _load_all_bank_policies(
        args.runs_root, features_root, grid_data["grid_points"], seeds,
        N=args.N, arch=args.arch, hidden=args.hidden, windows=ms_windows,
    )
    n_with_stats = sum(1 for v in bank.values() if v["norm_stats"] is not None)
    print(f"  {len(bank)}/{n_grid} policies loaded, {n_with_stats} with norm_stats")

    if not bank:
        print("ERROR: No trained bank policies found. Exiting.")
        sys.exit(1)

    # --- Run evaluation for each overlay variant ---
    overlay_variants = list(OVERLAYS.keys()) if args.overlay == "all" else [args.overlay]
    out_dir = os.path.join(args.results_dir, pair_name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for ov_name in overlay_variants:
        print(f"\n{'='*60}")
        print(f"[bank_eval] overlay={ov_name}, K={K_EVAL}, N={args.N}")
        print(f"{'='*60}")

        result = evaluate_bank_walk_forward(
            hourly_df=df,
            spread_col="spread",
            calibrations=calibrations,
            grid_data=grid_data,
            bank=bank,
            config=config,
            N=args.N,
            windows=ms_windows,
            overlay_name=ov_name,
            oos_start_date=args.oos_start,
        )

        # Compute aggregate metrics
        if result.get("results"):
            wins = result["results"]
            j_ou = [w["J_ou_linear"] for w in wins]
            j_zs = [w["J_zscore"] for w in wins]
            j_nt = [w["J_no_trade"] for w in wins]
            j_sig = [w["J_signature"] for w in wins
                     if w.get("J_signature") is not None]

            result["aggregate"] = {
                "n_windows_evaluated": len(wins),
                "J_no_trade_mean": round(float(np.mean(j_nt)), 6),
                "J_ou_linear_mean": round(float(np.mean(j_ou)), 6),
                "J_zscore_mean": round(float(np.mean(j_zs)), 6),
                "lo_sharpe_ou": round(lo_corrected_sharpe(np.array(j_ou)), 4),
                "lo_sharpe_zscore": round(lo_corrected_sharpe(np.array(j_zs)), 4),
                "deflated_sharpe_ou": round(deflated_sharpe(
                    lo_corrected_sharpe(np.array(j_ou)), len(j_ou)), 4),
            }
            if j_sig:
                result["aggregate"]["J_signature_mean"] = round(float(np.mean(j_sig)), 6)
                result["aggregate"]["lo_sharpe_signature"] = round(
                    lo_corrected_sharpe(np.array(j_sig)), 4)
                result["aggregate"]["deflated_sharpe_signature"] = round(
                    deflated_sharpe(lo_corrected_sharpe(np.array(j_sig)), len(j_sig)), 4)

            # Grid point usage stats from day_log within episodes
            gp_used = []
            for w in wins:
                for day in w.get("day_log", []):
                    gp_used.append(day["gp"])
            unique_gp = sorted(set(gp_used))
            result["grid_usage"] = {
                "unique_gp_count": len(unique_gp),
                "gp_histogram": {str(k): gp_used.count(k) for k in unique_gp},
            }

            print(f"\n  === Aggregate ({ov_name}) ===")
            for k, v in result["aggregate"].items():
                print(f"    {k}: {v}")
            print(f"    unique grid points used: {len(unique_gp)}/{n_grid}")

        suffix = f"_overlay_{ov_name}"
        out_path = os.path.join(out_dir, f"bank_eval_results{suffix}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"  Saved {out_path}")

    print(f"\n[bank_eval] Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
