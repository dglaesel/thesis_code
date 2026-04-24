#!/usr/bin/env python3
"""Standalone LSTM benchmark training.

Reads precomputed spread paths (pool_Z_fp32.npy) from an existing sig-policy
precompute directory and trains an LSTMPolicy using rollout_recurrent.
Does NOT depend on TrainConfig, PolicyTrainer, or data_loader — fully self-contained.

Usage:
    python scripts/lstm_train.py \
        --feature-dir results/phase2/features/20260224_123331/level_L1/H_0p5/seed_0/integrator_exact \
        --run-dir results/phase2/runs/20260224_123331/level_L1/H_0p5/seed_0/integrator_exact/N_4/arch_alstm \
        --H 0.5 --seed 0 --K 500 --num-epochs 500
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.policy import LSTMPolicy
from src.phase2_core import Phase2Params, rollout_recurrent, format_float_tag
from scripts.training.rollout import rollout_qmax_recurrent


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM benchmark training (standalone).")
    p.add_argument("--feature-dir", required=True,
                    help="Directory with pool_Z_fp32.npy and train_idx.npy from sig precompute.")
    p.add_argument("--run-dir", required=True,
                    help="Output directory for policy, summary, training log.")
    p.add_argument("--H", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--K", type=int, default=500)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--phi", type=float, default=0.02)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--c", type=float, default=0.002)
    p.add_argument("--v-bar", type=float, default=None,
                    help="Max trading rate. If omitted, auto-computed from H "
                         "via v_bar_from_H (matching the signature policy).")
    p.add_argument("--Q0", type=float, default=0.0)
    p.add_argument("--q-max", type=float, default=None,
                    help="Hard position limit |Q| <= q_max. Uses differentiable "
                         "clamping via rollout_qmax_recurrent. Policy sees (z_k, Q_k).")
    p.add_argument("--random-q0", action="store_true",
                    help="Sample Q0 ~ Uniform[-q_max, q_max] each epoch (requires --q-max).")
    p.add_argument("--num-epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-patience", type=int, default=15)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--lr-cooldown", type=int, default=5)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--warm-restarts", type=int, default=3)
    p.add_argument("--epochs-per-audition", type=int, default=30)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _load_data(feature_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load spread paths and train/test indices."""
    z_path = os.path.join(feature_dir, "pool_Z_fp32.npy")
    train_path = os.path.join(feature_dir, "train_idx.npy")
    test_path = os.path.join(feature_dir, "test_idx.npy")
    for p in [z_path, train_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")
    Z = np.load(z_path, mmap_mode="r", allow_pickle=False)
    train_idx = np.load(train_path, allow_pickle=False).astype(np.int64)
    test_idx = np.load(test_path, allow_pickle=False).astype(np.int64)
    return Z, train_idx, test_idx


def _eval_on_indices(policy, Z_mm, indices, params, batch_size, device,
                     q_max=None):
    """Evaluate policy on a set of indices, return mean J."""
    total_j = 0.0
    total_w = 0.0
    n = 0
    policy.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            z_t = torch.tensor(
                np.ascontiguousarray(Z_mm[batch_idx, :]),
                dtype=torch.float64, device=device,
            )
            if q_max is not None:
                J, aux = rollout_qmax_recurrent(
                    Z=z_t, policy=policy, params=params, q_max=q_max)
            else:
                J, aux = rollout_recurrent(Z=z_t, policy=policy, params=params)
            total_j += J.sum().item()
            total_w += aux["W_T"].sum().item()
            n += len(batch_idx)
    return total_j / n, total_w / n


def main():
    args = _parse_args()
    t0 = time.time()

    # Auto-compute v_bar from H if not explicitly set (matches sig policy)
    if args.v_bar is None:
        from src.variance_matching import v_bar_from_H
        args.v_bar = v_bar_from_H(args.H, kappa0=5.0, sigma_min=0.2,
                                   eta=0.001, phi=args.phi)
        print(f"[lstm_train] v_bar auto-computed from H={args.H}: {args.v_bar:.2f}")
    else:
        print(f"[lstm_train] v_bar override: {args.v_bar:.2f}")

    # Params — only the fields rollout_recurrent actually uses
    params = Phase2Params(
        sigma_min=0.2, delta_sigma=0.0, beta=1.0,
        kappa0=5.0, delta_kappa=0.0, gamma_k=1.0,
        mu=0.0, T=args.T, K=args.K,
        alpha=args.alpha, phi=args.phi, eta=args.eta,
        c=args.c, v_bar=args.v_bar, Q0=args.Q0,
    )

    # Load data
    Z_mm, train_idx, test_idx = _load_data(args.feature_dir)
    M_total = Z_mm.shape[0]
    print(f"[lstm_train] feature_dir={args.feature_dir}")
    print(f"[lstm_train] M={M_total}, K={args.K}, H={args.H}, seed={args.seed}")
    print(f"[lstm_train] train={len(train_idx)}, test={len(test_idx)}")

    # Validate
    assert Z_mm.shape[1] == args.K + 1, f"Z shape {Z_mm.shape} vs K={args.K}"

    # Train/val split
    val_rng = np.random.default_rng(args.seed + 999)
    perm = val_rng.permutation(len(train_idx))
    n_val = max(1, int(round(args.val_frac * len(train_idx))))
    val_idx = np.sort(train_idx[perm[:n_val]])
    train_sub_idx = np.sort(train_idx[perm[n_val:]])
    print(f"[lstm_train] train_sub={len(train_sub_idx)}, val={len(val_idx)}")

    # Output directory
    os.makedirs(args.run_dir, exist_ok=True)
    if not args.force and os.listdir(args.run_dir):
        raise FileExistsError(f"Run dir not empty: {args.run_dir}. Use --force.")

    device = torch.device("cpu")
    rng = np.random.default_rng(args.seed)

    # Warm restarts
    best_val_j = -float("inf")
    best_state = None
    log_rows = []
    import gc

    for restart in range(args.warm_restarts):
        # Clean up any leftover state from previous restart
        gc.collect()
        restart_seed = args.seed + restart * 1000
        torch.manual_seed(restart_seed)

        policy = LSTMPolicy(input_dim=2, hidden_dim=args.hidden).to(
            dtype=torch.float64, device=device
        )
        optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max",
            factor=args.lr_factor, patience=args.lr_patience,
            cooldown=args.lr_cooldown, min_lr=args.lr_min,
        )

        is_final = (restart == args.warm_restarts - 1)
        run_epochs = args.num_epochs if is_final else args.epochs_per_audition
        tag = "FINAL" if is_final else "audition"
        print(f"[lstm_train] restart {restart+1}/{args.warm_restarts} ({tag}, {run_epochs} epochs)")

        if is_final and best_state is not None:
            policy.load_state_dict(best_state)
            optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max",
                factor=args.lr_factor, patience=args.lr_patience,
                cooldown=args.lr_cooldown, min_lr=args.lr_min,
            )
            print(f"[lstm_train] loaded best restart (val_J={best_val_j:.6f})")

        for ep in range(1, run_epochs + 1):
            # Train step
            batch_idx = rng.choice(train_sub_idx, size=min(args.batch_size, len(train_sub_idx)), replace=False)
            z_t = torch.tensor(
                np.ascontiguousarray(Z_mm[batch_idx, :]),
                dtype=torch.float64, device=device,
            )
            # Optional random Q0 for Q-max training
            Q0_t = None
            if args.q_max is not None and args.random_q0:
                Q0_t = torch.empty(len(batch_idx), dtype=torch.float64, device=device)
                Q0_t.uniform_(-args.q_max, args.q_max)

            policy.train()
            optimizer.zero_grad()
            if args.q_max is not None:
                J, _ = rollout_qmax_recurrent(
                    Z=z_t, policy=policy, params=params,
                    q_max=args.q_max, Q0=Q0_t)
            else:
                J, _ = rollout_recurrent(Z=z_t, policy=policy, params=params)
            loss = -J.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()

            # Eval
            if ep % args.eval_every == 0 or ep == run_epochs:
                val_j, val_w = _eval_on_indices(
                    policy, Z_mm, val_idx, params, args.batch_size, device,
                    q_max=args.q_max)
                lr_now = optimizer.param_groups[0]["lr"]
                scheduler.step(val_j)
                log_rows.append({
                    "restart": restart, "epoch": ep, "train_J": -loss.item(),
                    "val_J": val_j, "val_W": val_w, "lr": lr_now,
                })
                if ep % (args.eval_every * 5) == 0 or ep == run_epochs:
                    print(f"  ep={ep:4d}  train_J={-loss.item():.4f}  val_J={val_j:.4f}  lr={lr_now:.1e}")

                if not is_final and val_j > best_val_j:
                    best_val_j = val_j
                    best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}

    # Final test evaluation
    test_j, test_w = _eval_on_indices(
        policy, Z_mm, test_idx, params, args.batch_size, device,
        q_max=args.q_max)
    print(f"\n[lstm_train] test_J={test_j:.6f}, test_W={test_w:.6f}")

    # Save
    torch.save(policy.state_dict(), os.path.join(args.run_dir, "policy_final.pt"))

    summary = {
        "arch": "alstm",
        "H": args.H,
        "seed": args.seed,
        "K": args.K,
        "hidden": args.hidden,
        "num_epochs": args.num_epochs,
        "warm_restarts": args.warm_restarts,
        "test_J": test_j,
        "test_W": test_w,
        "best_val_J": best_val_j,
        "alpha": args.alpha,
        "phi": args.phi,
        "eta": args.eta,
        "c": args.c,
        "v_bar": args.v_bar,
        "q_max": args.q_max,
        "random_q0": args.random_q0,
        "batch_size": args.batch_size,
        "feature_dir": args.feature_dir,
        "elapsed_s": time.time() - t0,
    }
    with open(os.path.join(args.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Training log
    import csv
    with open(os.path.join(args.run_dir, "training_log.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["restart", "epoch", "train_J", "val_J", "val_W", "lr"])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"[lstm_train] done in {time.time()-t0:.0f}s. Results in {args.run_dir}")


if __name__ == "__main__":
    main()
