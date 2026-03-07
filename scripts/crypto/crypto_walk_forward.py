"""Walk-forward backtest with signature policies for crypto perpetual futures.

Two modes:
  1. Load precomputed features from crypto_precompute.py (default, HPC)
  2. Compute on-the-fly if precomputed not found (slower, local)

Risk overlay integration mirrors petroleum historical_data.py:
  - --overlay {none, rho_gate, streamlined, crypto_regime, all}
  - Blocked windows report J_no_trade for all strategies
  - Sized windows scale v_bar by overlay sizing factor

Usage:
    # After precompute:
    python scripts/crypto/crypto_walk_forward.py --config config/crypto.yaml \
        --N 2 --arch A_lin --overlay none
    # With risk overlay:
    python scripts/crypto/crypto_walk_forward.py --config config/crypto.yaml \
        --N 2 --arch A_dnn --overlay all
    # Single window (SLURM array):
    python scripts/crypto/crypto_walk_forward.py --config config/crypto.yaml \
        --N 2 --arch A_lin --window-idx $SLURM_ARRAY_TASK_ID
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd

from src.phase2_core import (
    LOGSIG_DIMS,
    Phase2Params,
    build_time_augmented_path,
    compute_logsig_pool,
    compute_windowed_logsig_pool,
    rollout_baseline_rule,
    rollout_objective,
)
from src.policy import DNNPolicy, LinearPolicy
from src.risk_overlay import OVERLAYS, OverlayDecision, get_overlay

# Register crypto regime detector
try:
    from scripts.crypto.crypto_regime_detector import CryptoRegimeDetector
except ImportError:
    pass

from src.three_halves_vol import ThreeHalvesParams, simulate_32_spread_paths


def build_walk_forward_windows(df, config: dict) -> list[dict]:
    """Build OOS walk-forward windows."""
    oos_start = config["dates"]["oos_start"]
    oos_block = config["walk_forward"]["oos_block_bars"]
    timestamps = df["timestamp"]
    oos_mask = timestamps >= oos_start
    oos_indices = df.index[oos_mask].tolist()
    if not oos_indices:
        raise ValueError(f"No OOS data after {oos_start}")
    windows = []
    start = oos_indices[0]
    while start + oos_block <= oos_indices[-1]:
        windows.append({
            "start_bar": int(start),
            "end_bar": int(start + oos_block),
            "start_ts": str(timestamps.iloc[start]),
            "end_ts": str(timestamps.iloc[start + oos_block - 1]),
        })
        start += oos_block
    return windows


def build_crypto_params(cal_record: dict, config: dict) -> Phase2Params:
    kappa0 = cal_record.get("kappa0", 5.0) or 5.0
    mu = cal_record.get("mu", 0.0)
    return Phase2Params(
        sigma_min=0.0, delta_sigma=0.0, beta=1.0,
        kappa0=kappa0, delta_kappa=0.0,
        gamma_k=float(config["calibration"]["gamma"]),
        mu=mu, T=float(config["T"]), K=int(config["K"]),
        alpha=float(config["alpha"]), phi=float(config["phi"]),
        eta=float(config["eta"]), c=float(config["c"]),
        v_bar=float(config["v_bar"]), Q0=float(config["Q_0"]),
    )


def build_vol_params(cal_record: dict) -> ThreeHalvesParams:
    return ThreeHalvesParams(
        alpha_32=cal_record.get("alpha_32", 1.0) or 1.0,
        beta_32=cal_record.get("beta_32", 10.0) or 10.0,
        xi_32=cal_record.get("xi_32", 0.10) or 0.10,
        V0=cal_record.get("V0_current", cal_record.get("V0_32", 0.01)) or 0.01,
    )


def normalize_features(
    prefix: torch.Tensor,
    windowed: list[torch.Tensor],
    norm_stats: dict,
    windows_bars: list[int],
) -> torch.Tensor:
    """Normalize and concatenate prefix + windowed features."""
    dev = prefix.device
    p_mean = torch.tensor(norm_stats["prefix_mean"], dtype=torch.float32, device=dev)
    p_std = torch.tensor(norm_stats["prefix_std"], dtype=torch.float32, device=dev)
    parts = [(prefix - p_mean) / p_std]
    for i, wb in enumerate(windows_bars):
        w_mean = torch.tensor(norm_stats[f"window_{wb}_mean"], dtype=torch.float32, device=dev)
        w_std = torch.tensor(norm_stats[f"window_{wb}_std"], dtype=torch.float32, device=dev)
        parts.append((windowed[i] - w_mean) / w_std)
    return torch.cat(parts, dim=-1)


def load_precomputed(precompute_dir: str, w_idx: int, N: int, windows_bars: list[int]):
    """Load precomputed features. Returns (Z_sim, prefix, windowed, norm_stats) or None."""
    wdir = os.path.join(precompute_dir, f"window_{w_idx:04d}")
    z_path = os.path.join(wdir, "Z_sim.npy")
    prefix_path = os.path.join(wdir, f"prefix_N{N}.npy")
    norm_path = os.path.join(wdir, f"norm_stats_N{N}.json")

    if not all(os.path.exists(p) for p in [z_path, prefix_path, norm_path]):
        return None

    Z_sim = torch.from_numpy(np.load(z_path))
    prefix = torch.from_numpy(np.load(prefix_path))
    with open(norm_path) as f:
        norm_stats = json.load(f)

    windowed = []
    for wb in windows_bars:
        wp = os.path.join(wdir, f"window_{wb}_N{N}.npy")
        if os.path.exists(wp):
            windowed.append(torch.from_numpy(np.load(wp)))
        else:
            return None

    return Z_sim, prefix, windowed, norm_stats


def compute_features_on_the_fly(
    cal_record: dict, config: dict, N: int, seed: int,
):
    """Simulate + compute features when precomputed not available."""
    params = build_crypto_params(cal_record, config)
    vol_params = build_vol_params(cal_record)
    H = cal_record.get("H", 0.5)
    M = config["training"]["M"]
    windows_bars = config.get("windows_bars", [36, 144, 576])

    B_H, Z_sim, V_sim = simulate_32_spread_paths(
        H=H, M=M, params=params, vol_params=vol_params, seed=seed,
    )
    aug = build_time_augmented_path(Z_sim, config["T"], config["K"])
    prefix = compute_logsig_pool(aug, N)
    windowed = [compute_windowed_logsig_pool(aug, N, wb) for wb in windows_bars]

    norm_stats = {
        "prefix_mean": prefix.mean(dim=(0, 1)).tolist(),
        "prefix_std": prefix.std(dim=(0, 1)).clamp(min=1e-8).tolist(),
    }
    for i, wb in enumerate(windows_bars):
        norm_stats[f"window_{wb}_mean"] = windowed[i].mean(dim=(0, 1)).tolist()
        norm_stats[f"window_{wb}_std"] = windowed[i].std(dim=(0, 1)).clamp(min=1e-8).tolist()

    return Z_sim, prefix, windowed, norm_stats


def train_policy(
    Z_sim: torch.Tensor,
    features: torch.Tensor,
    params: Phase2Params,
    arch: str,
    config: dict,
    seed: int,
) -> torch.nn.Module:
    """Train a signature policy with warm restarts for DNN."""
    tcfg = config["training"]
    M, K1, feat_dim = features.shape
    batch_size = tcfg["batch_size"]
    num_epochs = tcfg["num_epochs"]
    lr = tcfg["learning_rate"]
    grad_clip = tcfg["grad_clip"]
    eval_every = tcfg["eval_every"]
    lr_patience = tcfg["lr_patience"]
    lr_factor = tcfg["lr_factor"]
    lr_cooldown = tcfg["lr_cooldown"]
    lr_min = tcfg["lr_min"]
    warm_restarts = tcfg["warm_restarts"]
    epochs_per_audition = tcfg["epochs_per_audition"]

    rng = torch.Generator().manual_seed(seed + 999)
    n_train = int(0.8 * M)
    idx = torch.randperm(M, generator=rng)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    Z_train, feat_train = Z_sim[train_idx], features[train_idx]
    Z_val, feat_val = Z_sim[val_idx], features[val_idx]

    def _make():
        if arch.lower() in ("a_lin", "alin", "linear"):
            return LinearPolicy(feat_dim).to(dtype=torch.float64)
        return DNNPolicy(feat_dim, hidden=64).to(dtype=torch.float64)

    def _eval(policy):
        policy.eval()
        with torch.no_grad():
            J, _ = rollout_objective(
                Z=Z_val.to(torch.float64), features=feat_val.to(torch.float64),
                policy=policy, params=params,
            )
        return J.mean().item()

    def _train(policy, n_ep):
        opt = torch.optim.Adam(policy.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=lr_factor, patience=lr_patience,
            cooldown=lr_cooldown, min_lr=lr_min,
        )
        best_J, best_state = -float("inf"), None
        for epoch in range(n_ep):
            policy.train()
            perm = torch.randperm(n_train, generator=rng)
            for b in range(0, n_train, batch_size):
                bi = perm[b:b + batch_size]
                J, _ = rollout_objective(
                    Z=Z_train[bi].to(torch.float64),
                    features=feat_train[bi].to(torch.float64),
                    policy=policy, params=params,
                )
                (-J.mean()).backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
                opt.step()
                opt.zero_grad()
            if (epoch + 1) % eval_every == 0:
                vJ = _eval(policy)
                sched.step(vJ)
                if vJ > best_J:
                    best_J = vJ
                    best_state = {k: v.clone() for k, v in policy.state_dict().items()}
        if best_state:
            policy.load_state_dict(best_state)
        return policy, best_J

    is_dnn = arch.lower() not in ("a_lin", "alin", "linear")
    if is_dnn and warm_restarts > 1:
        best_p, best_J = None, -float("inf")
        for _ in range(warm_restarts):
            p, vJ = _train(_make(), epochs_per_audition)
            if vJ > best_J:
                best_J, best_p = vJ, p
        policy, _ = _train(best_p, num_epochs)
    else:
        policy, _ = _train(_make(), num_epochs)

    policy.eval()
    return policy


def evaluate_on_real(
    policy: torch.nn.Module,
    z_test: np.ndarray,
    norm_stats: dict,
    params: Phase2Params,
    N: int,
    config: dict,
) -> dict:
    """Evaluate policy on real OOS spread. Returns J metrics."""
    windows_bars = config.get("windows_bars", [36, 144, 576])
    K_test = len(z_test) - 1
    T_test = params.T * K_test / params.K

    test_params = Phase2Params(
        sigma_min=0.0, delta_sigma=0.0, beta=1.0,
        kappa0=params.kappa0, delta_kappa=0.0, gamma_k=params.gamma_k,
        mu=params.mu, T=T_test, K=K_test,
        alpha=params.alpha, phi=params.phi, eta=params.eta,
        c=params.c, v_bar=params.v_bar, Q0=params.Q0,
    )

    Z_t = torch.tensor(z_test, dtype=torch.float32).unsqueeze(0)
    aug = build_time_augmented_path(Z_t, T_test, K_test)
    prefix = compute_logsig_pool(aug, N)
    windowed = [compute_windowed_logsig_pool(aug, N, wb) for wb in windows_bars]
    features = normalize_features(prefix, windowed, norm_stats, windows_bars)

    policy.eval()
    with torch.no_grad():
        J_sig, aux = rollout_objective(
            Z=Z_t.to(torch.float64), features=features.to(torch.float64),
            policy=policy, params=test_params, save_paths=True,
        )

    z_np = z_test.reshape(1, -1)

    def ou_rule(k, z_k, Q, cz=1.0, cq=0.5):
        return -cz * (z_k - test_params.mu) - cq * Q

    J_ou, _ = rollout_baseline_rule(Z=z_np, params=test_params, control_rule=ou_rule)

    spread_std = max(float(np.std(z_test)), 1e-8)

    def zscore_rule(k, z_k, Q):
        score = (z_k - test_params.mu) / spread_std
        target = np.where(np.abs(score) >= 1.5, -np.sign(score),
                          np.where(np.abs(score) <= 0.5, 0.0, Q))
        return np.clip((target - Q) / (test_params.T / test_params.K),
                       -test_params.v_bar, test_params.v_bar)

    J_zs, _ = rollout_baseline_rule(Z=z_np, params=test_params, control_rule=zscore_rule)

    return {
        "J_signature": float(J_sig.mean().item()),
        "J_ou_linear": float(J_ou.mean()),
        "J_zscore": float(J_zs.mean()),
        "Q_T": float(aux["Q_T"].mean().item()),
        "turnover": float(aux["turnover"].mean().item()),
    }


def no_trade_J(z_test: np.ndarray, params: Phase2Params) -> float:
    """Compute J for no-trade baseline."""
    K_test = len(z_test) - 1
    T_test = params.T * K_test / params.K
    tp = Phase2Params(
        sigma_min=0.0, delta_sigma=0.0, beta=1.0,
        kappa0=params.kappa0, delta_kappa=0.0, gamma_k=params.gamma_k,
        mu=params.mu, T=T_test, K=K_test,
        alpha=params.alpha, phi=params.phi, eta=params.eta,
        c=params.c, v_bar=params.v_bar, Q0=params.Q0,
    )
    z_np = z_test.reshape(1, -1)
    J, _ = rollout_baseline_rule(
        Z=z_np, params=tp,
        control_rule=lambda k, z, q: np.zeros_like(q),
    )
    return float(J.mean())


def walk_forward_crypto(
    df, calibrations: list[dict], config: dict,
    N: int = 2, arch: str = "A_lin",
    overlay_name: str = "none",
    window_idx: int | None = None,
    base_seed: int = 0,
) -> dict:
    """Walk-forward backtest with risk overlay (mirrors petroleum)."""
    windows = build_walk_forward_windows(df, config)
    spread = df["spread"].values
    windows_bars = config.get("windows_bars", [36, 144, 576])
    results_dir = config["results"]["root"]
    precompute_dir = os.path.join(results_dir, "precompute")

    if window_idx is not None:
        if window_idx >= len(windows):
            return {"error": f"window_idx={window_idx} >= {len(windows)}"}
        selected = [(window_idx, windows[window_idx])]
    else:
        selected = list(enumerate(windows))

    # Overlay
    overlay = get_overlay(overlay_name)

    # Calibration lookup
    cal_by_bar = {c["bar_index"]: c for c in calibrations}
    cal_bars = sorted(cal_by_bar.keys())

    results = []
    for w_idx, window in selected:
        seed = base_seed + w_idx * 1000
        start = window["start_bar"]
        end = window["end_bar"]
        ts_start = window["start_ts"]

        print(f"  Window {w_idx}: [{start}, {end}), {ts_start}")
        t0 = time.time()

        # Find calibration
        eligible = [b for b in cal_bars if b <= start]
        if not eligible:
            results.append({"window_idx": w_idx, "skipped": True, "reason": "no_calibration"})
            continue
        cal = cal_by_bar[eligible[-1]]
        params = build_crypto_params(cal, config)

        # Get test data
        z_test = spread[start:end + 1] if end + 1 <= len(spread) else spread[start:]
        if len(z_test) < 10:
            results.append({"window_idx": w_idx, "skipped": True, "reason": "insufficient_oos"})
            continue

        # Compute J_no_trade (always, overlay-independent)
        j_nt = no_trade_J(z_test, params)

        # Risk overlay evaluation
        decision = overlay.evaluate(spread, start)

        window_result = {
            "window_idx": w_idx,
            "timestamp": ts_start,
            "J_no_trade": round(j_nt, 6),
            "overlay_trade": decision.trade,
            "overlay_sizing": decision.sizing,
            "overlay_info": decision.info,
            "H": cal.get("H"),
            "kappa0": cal.get("kappa0"),
        }

        # If overlay blocks, skip active strategies (report J_no_trade for all)
        if not decision.trade:
            window_result["J_signature"] = j_nt
            window_result["J_ou_linear"] = j_nt
            window_result["J_zscore"] = j_nt
            print(f"    BLOCKED by overlay ({overlay_name}, {decision.info})")
            results.append(window_result)
            continue

        # Apply sizing: scale v_bar
        effective_v_bar = params.v_bar * decision.sizing
        sized_params = Phase2Params(
            sigma_min=0.0, delta_sigma=0.0, beta=1.0,
            kappa0=params.kappa0, delta_kappa=0.0, gamma_k=params.gamma_k,
            mu=params.mu, T=params.T, K=params.K,
            alpha=params.alpha, phi=params.phi, eta=params.eta,
            c=params.c, v_bar=effective_v_bar, Q0=params.Q0,
        )

        # Load precomputed or compute on-the-fly
        precomputed = load_precomputed(precompute_dir, w_idx, N, windows_bars)
        if precomputed is not None:
            Z_sim, prefix, windowed, norm_stats = precomputed
            print(f"    Loaded precomputed features")
        else:
            print(f"    Computing features on-the-fly (M={config['training']['M']})...")
            Z_sim, prefix, windowed, norm_stats = compute_features_on_the_fly(
                cal, config, N, seed,
            )

        features = normalize_features(prefix, windowed, norm_stats, windows_bars)

        # Train policy (with overlay-sized v_bar)
        print(f"    Training {arch} policy...")
        policy = train_policy(Z_sim, features, sized_params, arch, config, seed)

        # Evaluate on real data
        print(f"    Evaluating on {len(z_test)} real bars...")
        eval_result = evaluate_on_real(policy, z_test, norm_stats, sized_params, N, config)
        window_result.update(eval_result)
        window_result["elapsed_s"] = round(time.time() - t0, 1)

        results.append(window_result)
        print(f"    J_sig={eval_result['J_signature']:.6f}, "
              f"J_ou={eval_result['J_ou_linear']:.6f}, "
              f"J_zs={eval_result['J_zscore']:.6f} "
              f"({window_result['elapsed_s']}s)")

    # Aggregate
    valid = [r for r in results if "J_signature" in r and not r.get("skipped")]
    active = [r for r in valid if r.get("overlay_trade", True)]
    blocked = [r for r in valid if not r.get("overlay_trade", True)]

    aggregate = {}
    if valid:
        J_sigs = [r["J_signature"] for r in valid]
        J_ous = [r["J_ou_linear"] for r in valid]
        J_zss = [r["J_zscore"] for r in valid]
        J_nts = [r["J_no_trade"] for r in valid]
        aggregate = {
            "n_windows": len(valid),
            "n_active": len(active),
            "n_blocked": len(blocked),
            "mean_J_signature": round(float(np.mean(J_sigs)), 6),
            "mean_J_ou_linear": round(float(np.mean(J_ous)), 6),
            "mean_J_zscore": round(float(np.mean(J_zss)), 6),
            "mean_J_no_trade": round(float(np.mean(J_nts)), 6),
            "std_J_signature": round(float(np.std(J_sigs)), 6),
            "sig_beats_ou": sum(1 for s, o in zip(J_sigs, J_ous) if s > o),
            "sig_beats_zscore": sum(1 for s, z in zip(J_sigs, J_zss) if s > z),
            "sig_beats_notrade": sum(1 for s, n in zip(J_sigs, J_nts) if s > n),
        }

    return {
        "N": N, "arch": arch, "overlay": overlay_name,
        "n_total_windows": len(results),
        "aggregate": aggregate,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Walk-forward backtest for crypto")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument("--N", type=int, default=2)
    parser.add_argument("--arch", default="A_lin")
    parser.add_argument("--overlay", default="none",
                        help="Risk overlay: none, rho_gate, streamlined, crypto_regime, or all")
    parser.add_argument("--window-idx", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    bars = pd.read_parquet(os.path.join(proc_dir, config["data"]["bars_file"]))
    with open(os.path.join(results_dir, config["results"]["calibrations"])) as f:
        calibrations = json.load(f)
    print(f"Loaded {len(bars)} bars, {len(calibrations)} calibrations")

    # Determine overlay variants
    if args.overlay == "all":
        overlay_variants = list(OVERLAYS.keys())
    else:
        overlay_variants = [args.overlay]

    for ov_name in overlay_variants:
        print(f"\n=== Walk-forward: N={args.N}, arch={args.arch}, overlay={ov_name} ===")
        result = walk_forward_crypto(
            bars, calibrations, config,
            N=args.N, arch=args.arch, overlay_name=ov_name,
            window_idx=args.window_idx, base_seed=args.seed,
        )

        if result.get("aggregate"):
            print(f"\n--- Aggregate ({ov_name}) ---")
            for k, v in result["aggregate"].items():
                print(f"  {k}: {v}")

        suffix = f"_N{args.N}_{args.arch}_{ov_name}"
        if args.window_idx is not None:
            suffix += f"_w{args.window_idx}"
        out_path = os.path.join(results_dir, f"walk_forward{suffix}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
