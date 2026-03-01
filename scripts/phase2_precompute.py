"""Phase 2 precompute: fBm + spread simulation, log-signature extraction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

# Add project root to import path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.repro_manifest import (
    append_manifest_line,
    get_code_version_id,
    get_python_version,
    utc_now_iso,
)
from src.phase2_core import (
    LOGSIG_DIMS_3D,
    Phase2Params,
    build_cir_params,
    build_phase2_params,
    build_tier2_params,
    build_time_augmented_path,
    build_time_augmented_path_3d,
    compute_logsig_pool,
    compute_logsig_pool_nd,
    compute_windowed_logsig_pool,
    dtype_from_name,
    dtype_tag,
    ensure_no_overlap,
    make_feature_dir,
    make_train_test_indices,
    save_npy,
    sigma_bounds,
    sigma_state,
    simulate_spread_paths,
    simulate_tier2_spread_paths,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2 precompute pools.")
    p.add_argument("--config", type=str, default="config/default.yaml")
    p.add_argument("--level", type=str, required=True, choices=["L1", "L2", "L3"])
    p.add_argument("--H", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--integrator", type=str, default=None, choices=["euler", "milstein", "exact"])
    p.add_argument("--split-mode", type=str, default=None, choices=["index", "independent"])
    p.add_argument("--M", type=int, default=None, help="Override phase2.M for this run")
    p.add_argument("--K", type=int, default=None, help="Override top-level K for this run")
    p.add_argument("--run-id", type=str, default=None,
                    help="Run identifier for output directory (default: auto-generated timestamp).")
    p.add_argument("--windows", type=str, default=None,
                    help="Comma-separated window sizes for multi-scale features (e.g. '5,20,50')")
    p.add_argument("--tier", type=str, default=None, choices=["T1", "T2"],
                    help="T1 (default) or T2 (CIR stochastic vol + ESTAR).")
    p.add_argument("--oracle", action="store_true",
                    help="Build 3D oracle features (t, Z_t, V_t). Requires --tier T2.")
    p.add_argument("--force", action="store_true", help="Overwrite existing artifacts.")
    return p.parse_args()


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _default_integrator(p2: dict, level: str) -> str:
    """Return the default integrator for a given level from config."""
    if level == "L1":
        return str(p2.get("integrator_L1", "exact"))
    return str(p2.get("integrator_L2L3", "milstein"))


def _save_index_mode(
    feature_dir: str,
    logsigs_np: np.ndarray,
    Z_np: np.ndarray,
    *,
    split_seed: int,
    train_frac: float,
    force: bool,
    m_max: int,
    dtype_tag: str,
) -> None:
    pool_logsig_path = os.path.join(feature_dir, f"pool_logsig_N{m_max}_{dtype_tag}.npy")
    pool_z_path = os.path.join(feature_dir, "pool_Z_fp32.npy")
    train_idx_path = os.path.join(feature_dir, "train_idx.npy")
    test_idx_path = os.path.join(feature_dir, "test_idx.npy")

    if not force and any(os.path.exists(p) for p in [pool_logsig_path, pool_z_path, train_idx_path, test_idx_path]):
        raise FileExistsError(
            f"Artifacts already exist in {feature_dir}. Use --force to overwrite."
        )

    save_npy(pool_logsig_path, logsigs_np)
    save_npy(pool_z_path, Z_np.astype(np.float32, copy=False))

    train_idx, test_idx = make_train_test_indices(logsigs_np.shape[0], train_frac=train_frac, seed=split_seed)
    ensure_no_overlap(train_idx, test_idx)
    save_npy(train_idx_path, train_idx)
    save_npy(test_idx_path, test_idx)


def _save_independent_mode(
    feature_dir: str,
    *,
    logsigs_train: np.ndarray,
    Z_train: np.ndarray,
    logsigs_test: np.ndarray,
    Z_test: np.ndarray,
    force: bool,
    m_max: int,
    dtype_tag: str,
) -> None:
    paths = [
        os.path.join(feature_dir, f"train_pool_logsig_N{m_max}_{dtype_tag}.npy"),
        os.path.join(feature_dir, "train_pool_Z_fp32.npy"),
        os.path.join(feature_dir, f"test_pool_logsig_N{m_max}_{dtype_tag}.npy"),
        os.path.join(feature_dir, "test_pool_Z_fp32.npy"),
    ]
    if not force and any(os.path.exists(p) for p in paths):
        raise FileExistsError(f"Artifacts already exist in {feature_dir}. Use --force to overwrite.")

    save_npy(paths[0], logsigs_train)
    save_npy(paths[1], Z_train.astype(np.float32, copy=False))
    save_npy(paths[2], logsigs_test)
    save_npy(paths[3], Z_test.astype(np.float32, copy=False))


def _compute_tier2_dataset(
    *,
    config: dict,
    level: str,
    H: float,
    seed: int,
    M: int,
    m_max: int,
    iis_method: str,
    feature_dtype: np.dtype,
    oracle: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate Tier 2 paths and extract log-signatures.  Returns (logsigs, Z, V)."""
    params = build_tier2_params(config, level, H)
    cir_params = build_cir_params(config)
    seed_offset = int(config["tier2"].get("seed_cir_offset", 10000))

    B_H, Z, V = simulate_tier2_spread_paths(
        H=H, M=M, params=params, cir_params=cir_params,
        seed=seed, seed_cir_offset=seed_offset, fbm_method="davies-harte",
    )

    if oracle:
        paths_aug = build_time_augmented_path_3d(Z, V, params.T, params.K)
        logsigs = compute_logsig_pool_nd(paths_aug, m_max=m_max, method=iis_method)
    else:
        paths_aug = build_time_augmented_path(Z, params.T, params.K)
        logsigs = compute_logsig_pool(paths_aug, m_max=m_max, method=iis_method)

    logsigs_np = logsigs.numpy().astype(feature_dtype, copy=False)
    z_np = Z.numpy().astype(np.float32, copy=False)
    v_np = V.numpy().astype(np.float32, copy=False)
    if not np.isfinite(logsigs_np).all():
        raise FloatingPointError("Non-finite values in Tier 2 log-signatures.")
    if not np.isfinite(z_np).all():
        raise FloatingPointError("Non-finite values in Tier 2 spread paths.")
    if not np.isfinite(v_np).all():
        raise FloatingPointError("Non-finite values in CIR variance paths.")
    return logsigs_np, z_np, v_np


def _compute_dataset(
    *,
    config: dict,
    level: str,
    H: float,
    seed: int,
    integrator: str,
    M: int,
    m_max: int,
    iis_method: str,
    feature_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    params = build_phase2_params(config, level, H)
    B_H, Z = simulate_spread_paths(
        H=H,
        M=M,
        params=params,
        integrator=integrator,
        seed=seed,
        fbm_method="davies-harte",
    )
    lo, hi = sigma_bounds(params)
    sig_vals = sigma_state(Z.to(torch.float64), params)
    sig_min = float(sig_vals.min().item())
    sig_max = float(sig_vals.max().item())
    if sig_min < lo - 1e-8 or sig_max > hi + 1e-8:
        raise RuntimeError(
            f"sigma(z) bound check failed: [{sig_min:.6f},{sig_max:.6f}] outside [{lo:.6f},{hi:.6f}]"
        )

    # Features from (t, Z_t) — see Ch6 Definition def:ch6-policy-signal
    paths_aug = build_time_augmented_path(Z, params.T, params.K)
    logsigs = compute_logsig_pool(paths_aug, m_max=m_max, method=iis_method)
    logsigs_np = logsigs.numpy().astype(feature_dtype, copy=False)
    z_np = Z.numpy().astype(np.float32, copy=False)
    if not np.isfinite(logsigs_np).all():
        raise FloatingPointError("Non-finite values in precomputed log-signatures.")
    if not np.isfinite(z_np).all():
        raise FloatingPointError("Non-finite values in precomputed spread paths.")
    return logsigs_np, z_np


def main() -> None:
    args = _parse_args()
    config = _load_config(args.config)
    p2 = config["phase2"]

    # Apply CLI overrides
    if args.K is not None:
        config["K"] = args.K

    split_mode = args.split_mode or p2["split_mode"]
    if split_mode not in {"index", "independent"}:
        raise ValueError(f"Invalid split_mode '{split_mode}'")

    tier = (args.tier or "T1").upper()
    oracle = args.oracle
    if oracle and tier != "T2":
        raise ValueError("--oracle requires --tier T2")

    level = args.level
    H = float(args.H)
    seed = int(args.seed)
    integrator = args.integrator or _default_integrator(p2, level)

    M = int(args.M) if args.M is not None else int(p2["M"])
    m_max = int(p2["m_max"])
    iis_method = str(p2["iisignature_method"])
    feature_dtype = dtype_from_name(str(p2["feature_dtype"]))
    dtag = dtype_tag(feature_dtype)

    run_id = args.run_id
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    feature_root = str(p2["features_root"])

    # Build feature directory — Tier 2 gets tier_T2/ prefix, oracle gets _oracle suffix
    base_dir = make_feature_dir(
        feature_root,
        level=level,
        H=H,
        seed=seed,
        integrator=integrator,
        run_id=run_id,
    )
    if tier != "T1":
        tier_prefix = f"tier_{tier}"
        parts = base_dir.split(os.sep)
        run_id_pos = None
        for i, p in enumerate(parts):
            if p == run_id:
                run_id_pos = i
                break
        if run_id_pos is not None:
            parts.insert(run_id_pos + 1, tier_prefix)
        feature_dir = os.sep.join(parts)
    else:
        feature_dir = base_dir
    if oracle:
        feature_dir = feature_dir + "_oracle"
    Path(feature_dir).mkdir(parents=True, exist_ok=True)

    d_path = 3 if oracle else 2

    print(f"[phase2_precompute] run_id={run_id}, tier={tier}")
    print(f"[phase2_precompute] level={level}, H={H}, seed={seed}, split_mode={split_mode}")
    print(f"[phase2_precompute] integrator={integrator}, M={M}, m_max={m_max}, dtype={feature_dtype.name}")
    if oracle:
        print(f"[phase2_precompute] oracle mode: d={d_path}, logsig dims={LOGSIG_DIMS_3D}")

    if tier == "T2":
        # --- Tier 2: CIR stochastic vol + ESTAR mean-reversion ---
        if split_mode != "index":
            raise ValueError("Tier 2 only supports split_mode=index")

        logsigs_np, Z_np, V_np = _compute_tier2_dataset(
            config=config,
            level=level,
            H=H,
            seed=seed,
            M=M,
            m_max=m_max,
            iis_method=iis_method,
            feature_dtype=feature_dtype,
            oracle=oracle,
        )

        split_seed = int(seed + int(p2.get("split_seed_offset", 12345)))
        _save_index_mode(
            feature_dir,
            logsigs_np,
            Z_np,
            split_seed=split_seed,
            train_frac=float(p2["train_frac"]),
            force=args.force,
            m_max=m_max,
            dtype_tag=dtag,
        )
        v_path = os.path.join(feature_dir, "pool_V_fp32.npy")
        save_npy(v_path, V_np)
        print(f"[phase2_precompute] saved CIR variance paths: {v_path}")

        # --- Multi-scale windowed log-signatures for Tier 2 ---
        if args.windows:
            windows = sorted(int(w) for w in args.windows.split(","))
            print(f"[phase2_precompute] computing Tier 2 windowed logsig pools: windows={windows}")

            # Train indices (already saved)
            train_idx = np.load(
                os.path.join(feature_dir, "train_idx.npy"), allow_pickle=False,
            )

            # Prefix norm stats from training paths
            prefix_train = logsigs_np[train_idx]
            prefix_mean = prefix_train.mean(axis=(0, 1)).astype(np.float32)
            prefix_std = prefix_train.std(axis=(0, 1)).astype(np.float32)
            np.savez(
                os.path.join(feature_dir, f"norm_stats_prefix_N{m_max}.npz"),
                mean=prefix_mean, std=prefix_std,
            )
            del prefix_train
            print(f"[phase2_precompute] prefix norm stats saved "
                  f"(mean range [{prefix_mean.min():.4f}, {prefix_mean.max():.4f}])")

            # Free prefix pool to make room for windowed computation
            del logsigs_np

            # Build time-augmented paths for windowed computation
            K_val = int(config["K"])
            T_val = float(config["T"])
            Z_torch = torch.from_numpy(Z_np)
            if oracle:
                V_torch = torch.from_numpy(V_np)
                paths_aug = build_time_augmented_path_3d(Z_torch, V_torch, T_val, K_val)
            else:
                paths_aug = build_time_augmented_path(Z_torch, T_val, K_val)

            for w in windows:
                print(f"[phase2_precompute] computing window w={w}...")
                wpool = compute_windowed_logsig_pool(
                    paths_aug, m_max, w, method=iis_method,
                )
                wpool_np = wpool.numpy().astype(feature_dtype, copy=False)
                if not np.isfinite(wpool_np).all():
                    raise FloatingPointError(
                        f"Non-finite values in Tier 2 windowed logsig pool (w={w})."
                    )

                wpool_path = os.path.join(
                    feature_dir, f"pool_logsig_N{m_max}_w{w}_{dtag}.npy",
                )
                save_npy(wpool_path, wpool_np)

                # Norm stats from training paths
                w_train = wpool_np[train_idx]
                w_mean = w_train.mean(axis=(0, 1)).astype(np.float32)
                w_std = w_train.std(axis=(0, 1)).astype(np.float32)
                np.savez(
                    os.path.join(feature_dir, f"norm_stats_w{w}_N{m_max}.npz"),
                    mean=w_mean, std=w_std,
                )
                del wpool, wpool_np, w_train
                print(f"[phase2_precompute] window w={w} done")

            del paths_aug

            # Save metadata
            meta = {"windows": windows, "m_max": m_max, "d": d_path}
            meta_path = os.path.join(feature_dir, "windows_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            print(f"[phase2_precompute] windows metadata saved")

    elif split_mode == "index":
        logsigs_np, Z_np = _compute_dataset(
            config=config,
            level=level,
            H=H,
            seed=seed,
            integrator=integrator,
            M=M,
            m_max=m_max,
            iis_method=iis_method,
            feature_dtype=feature_dtype,
        )
        split_seed = int(seed + int(p2.get("split_seed_offset", 12345)))
        _save_index_mode(
            feature_dir,
            logsigs_np,
            Z_np,
            split_seed=split_seed,
            train_frac=float(p2["train_frac"]),
            force=args.force,
            m_max=m_max,
            dtype_tag=dtag,
        )

        # --- Multi-scale windowed log-signatures (when --windows specified) ---
        if args.windows:
            windows = sorted(int(w) for w in args.windows.split(","))
            print(f"[phase2_precompute] computing windowed logsig pools: windows={windows}")

            # Train indices (already saved)
            train_idx = np.load(
                os.path.join(feature_dir, "train_idx.npy"), allow_pickle=False,
            )

            # Prefix norm stats from training paths
            prefix_train = logsigs_np[train_idx]
            prefix_mean = prefix_train.mean(axis=(0, 1)).astype(np.float32)
            prefix_std = prefix_train.std(axis=(0, 1)).astype(np.float32)
            np.savez(
                os.path.join(feature_dir, f"norm_stats_prefix_N{m_max}.npz"),
                mean=prefix_mean, std=prefix_std,
            )
            del prefix_train
            print(f"[phase2_precompute] prefix norm stats saved "
                  f"(mean range [{prefix_mean.min():.4f}, {prefix_mean.max():.4f}])")

            # Free prefix pool to make room for windowed computation
            del logsigs_np

            # Build time-augmented paths from Z for windowed computation
            K_val = int(config["K"])
            T_val = float(config["T"])
            paths_aug = build_time_augmented_path(
                torch.from_numpy(Z_np), T_val, K_val,
            )

            for w in windows:
                print(f"[phase2_precompute] computing window w={w}...")
                wpool = compute_windowed_logsig_pool(
                    paths_aug, m_max, w, method=iis_method,
                )
                wpool_np = wpool.numpy().astype(feature_dtype, copy=False)
                if not np.isfinite(wpool_np).all():
                    raise FloatingPointError(
                        f"Non-finite values in windowed logsig pool (w={w})."
                    )

                wpool_path = os.path.join(
                    feature_dir, f"pool_logsig_N{m_max}_w{w}_{dtag}.npy",
                )
                save_npy(wpool_path, wpool_np)

                # Norm stats from training paths
                w_train = wpool_np[train_idx]
                w_mean = w_train.mean(axis=(0, 1)).astype(np.float32)
                w_std = w_train.std(axis=(0, 1)).astype(np.float32)
                np.savez(
                    os.path.join(feature_dir, f"norm_stats_w{w}_N{m_max}.npz"),
                    mean=w_mean, std=w_std,
                )
                del wpool, wpool_np, w_train
                print(f"[phase2_precompute] window w={w} done")

            del paths_aug

            # Save metadata
            meta = {"windows": windows, "m_max": m_max}
            meta_path = os.path.join(feature_dir, "windows_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            print(f"[phase2_precompute] windows metadata saved")

    else:
        if args.windows:
            print("[phase2_precompute] WARNING: --windows ignored with split_mode=independent")
        logsigs_train, Z_train = _compute_dataset(
            config=config,
            level=level,
            H=H,
            seed=seed,
            integrator=integrator,
            M=M,
            m_max=m_max,
            iis_method=iis_method,
            feature_dtype=feature_dtype,
        )
        test_seed = int(seed + int(p2.get("split_seed_offset", 12345)))
        logsigs_test, Z_test = _compute_dataset(
            config=config,
            level=level,
            H=H,
            seed=test_seed,
            integrator=integrator,
            M=M,
            m_max=m_max,
            iis_method=iis_method,
            feature_dtype=feature_dtype,
        )
        _save_independent_mode(
            feature_dir,
            logsigs_train=logsigs_train,
            Z_train=Z_train,
            logsigs_test=logsigs_test,
            Z_test=Z_test,
            force=args.force,
            m_max=m_max,
            dtype_tag=dtag,
        )

    manifest_path = str(p2["manifest_path"])
    append_manifest_line(
        manifest_path=manifest_path,
        created_at_utc=utc_now_iso(),
        phase=f"phase2_precompute{'_T2' if tier == 'T2' else ''}{'_oracle' if oracle else ''}",
        world=level,
        H=H,
        seed=seed,
        split_mode=split_mode,
        d=d_path,
        m_max=m_max,
        iisignature_method=iis_method,
        M=M,
        K=int(config["K"]),
        dtype=feature_dtype.name,
        python_version=get_python_version(),
        code_version_id=get_code_version_id(cwd=_project_root),
        config_path=args.config,
    )
    print(f"[phase2_precompute] done. Artifacts in: {feature_dir}")


if __name__ == "__main__":
    main()
