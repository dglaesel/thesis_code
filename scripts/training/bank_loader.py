"""Policy bank loading for walk-forward evaluation.

Extracted from historical_bank_evaluate.py.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from src.phase2_core import LOGSIG_DIMS, format_float_tag
from src.policy import DNNPolicy, LinearPolicy


def find_best_seed_policy(
    runs_root: str,
    grid_idx: int,
    H: float,
    seeds: list[int],
    N: int = 4,
    arch: str = "adnn",
    hidden: int = 64,
    run_id_prefix: str = "hist_bank_gp",
) -> tuple[torch.nn.Module, dict, int, str] | None:
    """Load the best-seed policy for a grid point.

    Returns (policy, summary, seed, run_dir) or None.
    """
    H_tag = format_float_tag(H)
    best = None

    for seed in seeds:
        run_dir = os.path.join(
            runs_root,
            f"{run_id_prefix}{grid_idx:03d}",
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


def load_norm_stats_from_feature_dir(
    feature_dir: str,
    N: int,
    windows: list[int],
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Load training norm stats (mean, std) from precomputed feature directory."""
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


def load_all_bank_policies(
    runs_root: str,
    features_root: str,
    grid_points: list[dict],
    seeds: list[int],
    N: int = 4,
    arch: str = "adnn",
    hidden: int = 64,
    windows: list[int] | None = None,
    run_id_prefix: str = "hist_bank_gp",
    feature_id_prefix: str = "hist_bank_gp",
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
        result = find_best_seed_policy(
            runs_root, idx, H, seeds, N, arch, hidden,
            run_id_prefix=run_id_prefix,
        )
        if result is None:
            continue

        policy, summary, seed, run_dir = result

        H_tag = format_float_tag(H)
        feature_dir = os.path.join(
            features_root,
            f"{feature_id_prefix}{idx:03d}",
            "tier_T2",
            "level_L1",
            f"H_{H_tag}",
            f"seed_{seed}",
            "integrator_exact",
        )
        feature_dir = os.path.normpath(feature_dir)
        norm_stats = load_norm_stats_from_feature_dir(feature_dir, N, windows)

        bank[idx] = {
            "policy": policy,
            "summary": summary,
            "seed": seed,
            "norm_stats": norm_stats,
        }

    return bank
