"""Precompute training paths + log-signatures for crypto walk-forward windows.

Separates the expensive simulation/logsig computation from policy training,
mirroring the petroleum phase2_precompute.py / phase2_train.py split.

Usage:
    python scripts/crypto/crypto_precompute.py --config config/crypto.yaml --window-idx 0
    # Or all windows:
    python scripts/crypto/crypto_precompute.py --config config/crypto.yaml --all
"""

from __future__ import annotations

import argparse
import json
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
)
from src.three_halves_vol import ThreeHalvesParams, simulate_32_spread_paths


def build_crypto_params(cal_record: dict, config: dict) -> Phase2Params:
    """Build Phase2Params from calibration record + crypto config."""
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
    """Extract 3/2 vol params from calibration record."""
    return ThreeHalvesParams(
        alpha_32=cal_record.get("alpha_32", 1.0) or 1.0,
        beta_32=cal_record.get("beta_32", 10.0) or 10.0,
        xi_32=cal_record.get("xi_32", 0.10) or 0.10,
        V0=cal_record.get("V0_current", cal_record.get("V0_32", 0.01)) or 0.01,
    )


def build_walk_forward_windows(df, config: dict) -> list[dict]:
    """Build OOS walk-forward windows (576-bar blocks)."""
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


def precompute_window(
    window: dict,
    cal_record: dict,
    config: dict,
    N: int,
    out_dir: str,
    seed: int,
) -> dict:
    """Precompute simulation paths + log-signatures for one window.

    Saves to out_dir:
      - Z_sim.npy  [M, K+1]
      - B_H.npy    [M, K+1]
      - V_sim.npy  [M, K+1]
      - prefix_N{N}.npy  [M, K+1, dim]
      - window_{wb}_N{N}.npy for each window_bars
      - norm_stats_N{N}.json
      - meta.json
    """
    t0 = time.time()
    params = build_crypto_params(cal_record, config)
    vol_params = build_vol_params(cal_record)
    H = cal_record.get("H", 0.5)
    M = config["training"]["M"]
    K = config["K"]
    T = config["T"]
    windows_bars = config.get("windows_bars", [36, 144, 576])

    os.makedirs(out_dir, exist_ok=True)

    # 1. Simulate paths
    B_H, Z_sim, V_sim = simulate_32_spread_paths(
        H=H, M=M, params=params, vol_params=vol_params, seed=seed,
    )
    np.save(os.path.join(out_dir, "Z_sim.npy"), Z_sim.numpy())
    np.save(os.path.join(out_dir, "B_H.npy"), B_H.numpy())
    np.save(os.path.join(out_dir, "V_sim.npy"), V_sim.numpy())

    # 2. Time-augmented path
    aug = build_time_augmented_path(Z_sim, T, K)  # [M, K+1, 2]

    # 3. Prefix log-signatures
    prefix = compute_logsig_pool(aug, N)
    np.save(os.path.join(out_dir, f"prefix_N{N}.npy"), prefix.numpy())

    # 4. Windowed log-signatures
    for wb in windows_bars:
        wls = compute_windowed_logsig_pool(aug, N, wb)
        np.save(os.path.join(out_dir, f"window_{wb}_N{N}.npy"), wls.numpy())

    # 5. Norm stats
    norm_stats = {
        "prefix_mean": prefix.mean(dim=(0, 1)).tolist(),
        "prefix_std": prefix.std(dim=(0, 1)).clamp(min=1e-8).tolist(),
    }
    for i, wb in enumerate(windows_bars):
        wls = torch.from_numpy(np.load(os.path.join(out_dir, f"window_{wb}_N{N}.npy")))
        norm_stats[f"window_{wb}_mean"] = wls.mean(dim=(0, 1)).tolist()
        norm_stats[f"window_{wb}_std"] = wls.std(dim=(0, 1)).clamp(min=1e-8).tolist()

    with open(os.path.join(out_dir, f"norm_stats_N{N}.json"), "w") as f:
        json.dump(norm_stats, f, indent=2)

    # 6. Metadata
    meta = {
        "window": window,
        "cal_bar_index": cal_record["bar_index"],
        "H": H,
        "kappa0": cal_record.get("kappa0"),
        "mu": cal_record.get("mu"),
        "M": M,
        "K": K,
        "N": N,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return meta


def main():
    parser = argparse.ArgumentParser(description="Precompute crypto walk-forward features")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument("--N", type=int, default=2)
    parser.add_argument("--window-idx", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]
    precompute_dir = os.path.join(results_dir, "precompute")

    bars = pd.read_parquet(os.path.join(proc_dir, config["data"]["bars_file"]))
    windows = build_walk_forward_windows(bars, config)
    print(f"{len(windows)} walk-forward windows")

    with open(os.path.join(results_dir, config["results"]["calibrations"])) as f:
        calibrations = json.load(f)

    # Build calibration lookup
    cal_by_bar = {c["bar_index"]: c for c in calibrations}
    cal_bars = sorted(cal_by_bar.keys())

    if args.window_idx is not None:
        indices = [args.window_idx]
    elif args.all:
        indices = list(range(len(windows)))
    else:
        parser.error("Specify --window-idx or --all")
        return

    for w_idx in indices:
        if w_idx >= len(windows):
            print(f"Window {w_idx} out of range ({len(windows)} windows)")
            continue

        window = windows[w_idx]
        seed = args.seed + w_idx * 1000

        # Find closest calibration before window start
        eligible = [b for b in cal_bars if b <= window["start_bar"]]
        if not eligible:
            print(f"Window {w_idx}: no calibration before bar {window['start_bar']}, skipping")
            continue
        cal = cal_by_bar[eligible[-1]]

        out_dir = os.path.join(precompute_dir, f"window_{w_idx:04d}")
        meta_path = os.path.join(out_dir, "meta.json")
        if os.path.exists(meta_path):
            print(f"Window {w_idx}: already precomputed, skipping")
            continue

        print(f"Window {w_idx}/{len(windows)}: bars [{window['start_bar']}, {window['end_bar']})")
        meta = precompute_window(window, cal, config, args.N, out_dir, seed)
        print(f"  Done in {meta['elapsed_s']}s")

    print("Precompute complete.")


if __name__ == "__main__":
    main()
