"""Log-signature feature extraction utilities.

Extracted from phase2_train.py and historical_bank_evaluate.py.
"""

from __future__ import annotations

import numpy as np
import torch

from src.phase2_core import (
    build_time_augmented_path,
    compute_logsig_pool,
    compute_windowed_logsig_pool,
)


def extract_multiscale_features(
    prefix_feats: np.ndarray,
    window_feats_list: list[np.ndarray],
    batch_idx,
    dim_n: int,
    norm_stats: list | None,
    dtype=torch.float64,
    device=None,
) -> torch.Tensor:
    """Extract and optionally normalize multi-scale log-signature features.

    Concatenates prefix and windowed features along the feature dimension,
    applying per-group standardization when norm_stats is provided.

    Args:
        prefix_feats: Prefix logsig pool, shape (M, K+1, logsig_dim).
        window_feats_list: List of windowed logsig pools.
        batch_idx: Index array or slice for batch selection.
        dim_n: Number of logsig components (level-N truncation).
        norm_stats: List of (mean, std) tuples or None.
        dtype: Output tensor dtype.
        device: Output tensor device.

    Returns:
        Tensor of shape (batch, K+1, dim_n * n_groups).
    """
    parts = []
    all_pools = [prefix_feats] + list(window_feats_list)
    for i, pool in enumerate(all_pools):
        raw = np.ascontiguousarray(pool[batch_idx, :, :dim_n])
        if norm_stats is not None:
            mean, std = norm_stats[i]
            raw = (raw - mean[:dim_n]) / (std[:dim_n] + 1e-8)
        parts.append(raw)
    return torch.tensor(np.concatenate(parts, axis=2), dtype=dtype, device=device)


def compute_real_features(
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


def assemble_features(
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
