"""Data loading utilities for precomputed feature pools.

Extracted from phase2_train.py and historical_bank_train_qmax.py.
"""

from __future__ import annotations

import os

import numpy as np

from src.phase2_core import dtype_tag, feature_dim_from_level


def drop_page_cache(path: str) -> None:
    """Advise kernel to evict cached pages for a file (Linux only)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def load_memmap_checked(
    path: str,
    *,
    expected_ndim: int,
    expected_dtype: np.dtype,
    name: str,
    preload: bool = False,
) -> np.ndarray:
    """Load a numpy file, optionally as memmap, with shape/dtype validation."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {name} file: {path}")
    mm = None if preload else "r"
    arr = np.load(path, mmap_mode=mm, allow_pickle=False)
    if preload:
        drop_page_cache(path)
    if arr.ndim != expected_ndim:
        raise ValueError(f"{name} ndim mismatch: expected {expected_ndim}, got {arr.ndim} for {path}")
    if arr.dtype != expected_dtype:
        raise ValueError(f"{name} dtype mismatch: expected {expected_dtype}, got {arr.dtype} for {path}")
    return arr


def validate_feature_shape(
    feats: np.ndarray,
    *,
    K: int,
    m_max: int,
    expected_dim: int | None = None,
) -> None:
    if expected_dim is None:
        expected_dim = feature_dim_from_level(m_max)
    if feats.shape[1] != K + 1:
        raise ValueError(f"Feature time dimension mismatch: expected {K + 1}, got {feats.shape[1]}")
    if feats.shape[2] != expected_dim:
        raise ValueError(
            f"Feature dim mismatch for m_max={m_max}: expected {expected_dim}, got {feats.shape[2]}"
        )


def validate_z_shape(Z: np.ndarray, *, K: int) -> None:
    if Z.shape[1] != K + 1:
        raise ValueError(f"Spread path time dimension mismatch: expected {K + 1}, got {Z.shape[1]}")


def load_data_views(
    *,
    feature_dir: str,
    split_mode: str,
    m_max: int,
    feature_dtype: np.dtype,
    K: int,
    windows: list[int] | None = None,
    expected_feature_dim: int | None = None,
    preload: bool = False,
) -> dict:
    """Load precomputed feature pools with train/test splits.

    Returns a dict with keys: mode, pool_feats, pool_z, train_idx, test_idx,
    pool_window_feats, norm_stats.
    """
    tag = dtype_tag(feature_dtype)

    if split_mode == "index":
        feats_mm = load_memmap_checked(
            os.path.join(feature_dir, f"pool_logsig_N{m_max}_{tag}.npy"),
            expected_ndim=3, expected_dtype=feature_dtype,
            name="feature pool", preload=preload,
        )
        z_mm = load_memmap_checked(
            os.path.join(feature_dir, "pool_Z_fp32.npy"),
            expected_ndim=2, expected_dtype=np.dtype(np.float32),
            name="spread pool", preload=preload,
        )
        validate_feature_shape(feats_mm, K=K, m_max=m_max, expected_dim=expected_feature_dim)
        validate_z_shape(z_mm, K=K)

        train_idx_path = os.path.join(feature_dir, "train_idx.npy")
        test_idx_path = os.path.join(feature_dir, "test_idx.npy")
        if not os.path.exists(train_idx_path) or not os.path.exists(test_idx_path):
            raise FileNotFoundError(
                f"Missing train/test index files for split_mode=index in {feature_dir}"
            )
        train_idx = np.load(train_idx_path, allow_pickle=False).astype(np.int64, copy=False)
        test_idx = np.load(test_idx_path, allow_pickle=False).astype(np.int64, copy=False)
        if np.intersect1d(train_idx, test_idx).size:
            raise ValueError("train/test index overlap detected.")

        pool_window_feats: list[np.ndarray] = []
        norm_stats_list: list[tuple[np.ndarray, np.ndarray]] | None = None
        if windows:
            norm_stats_list = []
            ns_prefix_path = os.path.join(feature_dir, f"norm_stats_prefix_N{m_max}.npz")
            if not os.path.exists(ns_prefix_path):
                raise FileNotFoundError(
                    f"Missing prefix norm stats: {ns_prefix_path}. Re-run precompute with --windows."
                )
            ns_prefix = np.load(ns_prefix_path, allow_pickle=False)
            norm_stats_list.append((ns_prefix["mean"], ns_prefix["std"]))

            for w in windows:
                wpool = load_memmap_checked(
                    os.path.join(feature_dir, f"pool_logsig_N{m_max}_w{w}_{tag}.npy"),
                    expected_ndim=3, expected_dtype=feature_dtype,
                    name=f"window-{w} feature pool", preload=preload,
                )
                pool_window_feats.append(wpool)

                ns_path = os.path.join(feature_dir, f"norm_stats_w{w}_N{m_max}.npz")
                if not os.path.exists(ns_path):
                    raise FileNotFoundError(f"Missing window norm stats: {ns_path}")
                ns = np.load(ns_path, allow_pickle=False)
                norm_stats_list.append((ns["mean"], ns["std"]))

        return {
            "mode": "index",
            "pool_feats": feats_mm,
            "pool_z": z_mm,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "pool_window_feats": pool_window_feats,
            "norm_stats": norm_stats_list,
        }

    if split_mode == "independent":
        train_feats = load_memmap_checked(
            os.path.join(feature_dir, f"train_pool_logsig_N{m_max}_{tag}.npy"),
            expected_ndim=3, expected_dtype=feature_dtype, name="train feature pool",
        )
        train_z = load_memmap_checked(
            os.path.join(feature_dir, "train_pool_Z_fp32.npy"),
            expected_ndim=2, expected_dtype=np.dtype(np.float32), name="train spread pool",
        )
        test_feats = load_memmap_checked(
            os.path.join(feature_dir, f"test_pool_logsig_N{m_max}_{tag}.npy"),
            expected_ndim=3, expected_dtype=feature_dtype, name="test feature pool",
        )
        test_z = load_memmap_checked(
            os.path.join(feature_dir, "test_pool_Z_fp32.npy"),
            expected_ndim=2, expected_dtype=np.dtype(np.float32), name="test spread pool",
        )
        validate_feature_shape(train_feats, K=K, m_max=m_max, expected_dim=expected_feature_dim)
        validate_feature_shape(test_feats, K=K, m_max=m_max, expected_dim=expected_feature_dim)
        validate_z_shape(train_z, K=K)
        validate_z_shape(test_z, K=K)

        if windows:
            print("[data_loader] WARNING: windowed features not supported with "
                  "split_mode=independent, ignoring windows")

        return {
            "mode": "independent",
            "train_feats": train_feats,
            "train_z": train_z,
            "test_feats": test_feats,
            "test_z": test_z,
            "pool_window_feats": [],
            "norm_stats": None,
        }

    raise ValueError(f"Unknown split_mode '{split_mode}'")
