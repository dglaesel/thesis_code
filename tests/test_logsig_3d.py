"""Tests for d=3 log-signature computation (oracle features)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import iisignature

from src.phase2_core import (
    LOGSIG_DIMS_3D,
    build_time_augmented_path_3d,
    compute_logsig_pool_nd,
)


class TestLogsigDims3D:
    """Verify LOGSIG_DIMS_3D matches iisignature."""

    @pytest.mark.parametrize("N", [1, 2, 3, 4])
    def test_dims_match_iisignature(self, N: int):
        expected = iisignature.logsiglength(3, N)
        assert LOGSIG_DIMS_3D[N] == expected


class TestBuildTimeAugmentedPath3D:
    """Tests for (t, Z_t, V_t) augmentation."""

    def test_shape(self):
        M, K = 16, 50
        Z = torch.randn(M, K + 1)
        V = torch.rand(M, K + 1)
        path = build_time_augmented_path_3d(Z, V, T=1.0, K=K)
        assert path.shape == (M, K + 1, 3)

    def test_time_channel(self):
        M, K = 4, 10
        Z = torch.randn(M, K + 1)
        V = torch.rand(M, K + 1)
        path = build_time_augmented_path_3d(Z, V, T=2.0, K=K)
        # First channel should be time from 0 to T
        times = path[0, :, 0]
        expected = torch.linspace(0, 2.0, K + 1)
        assert torch.allclose(times, expected)

    def test_z_channel(self):
        M, K = 4, 10
        Z = torch.randn(M, K + 1)
        V = torch.rand(M, K + 1)
        path = build_time_augmented_path_3d(Z, V, T=1.0, K=K)
        assert torch.allclose(path[:, :, 1], Z)

    def test_v_channel(self):
        M, K = 4, 10
        Z = torch.randn(M, K + 1)
        V = torch.rand(M, K + 1)
        path = build_time_augmented_path_3d(Z, V, T=1.0, K=K)
        assert torch.allclose(path[:, :, 2], V)


class TestComputeLogsigPoolND:
    """Tests for generalized n-dimensional log-signature computation."""

    def test_d3_output_shape(self):
        M, K = 8, 20
        paths = torch.randn(M, K + 1, 3)
        N = 2
        result = compute_logsig_pool_nd(paths, m_max=N)
        expected_dim = LOGSIG_DIMS_3D[N]
        assert result.shape == (M, K + 1, expected_dim)

    def test_d2_output_shape(self):
        """Should also work for d=2."""
        M, K = 8, 20
        paths = torch.randn(M, K + 1, 2)
        N = 2
        result = compute_logsig_pool_nd(paths, m_max=N)
        expected_dim = iisignature.logsiglength(2, N)
        assert result.shape == (M, K + 1, expected_dim)

    def test_zero_at_k0(self):
        """Log-signature at k=0 should be zero (single point, no path)."""
        M, K = 8, 20
        paths = torch.randn(M, K + 1, 3)
        result = compute_logsig_pool_nd(paths, m_max=2)
        assert torch.allclose(result[:, 0, :], torch.zeros_like(result[:, 0, :]))

    def test_float32_output(self):
        paths = torch.randn(8, 11, 3)
        result = compute_logsig_pool_nd(paths, m_max=2)
        assert result.dtype == torch.float32

    def test_rejects_d1(self):
        paths = torch.randn(8, 11, 1)
        with pytest.raises(ValueError, match="dimension must be >= 2"):
            compute_logsig_pool_nd(paths, m_max=2)

    @pytest.mark.parametrize("N", [1, 2, 3, 4])
    def test_all_truncation_levels(self, N: int):
        M, K = 4, 10
        paths = torch.randn(M, K + 1, 3)
        result = compute_logsig_pool_nd(paths, m_max=N)
        assert result.shape == (M, K + 1, LOGSIG_DIMS_3D[N])

    def test_finite_values(self):
        M, K = 16, 30
        paths = torch.randn(M, K + 1, 3) * 0.1  # small values to avoid overflow
        result = compute_logsig_pool_nd(paths, m_max=3)
        assert torch.isfinite(result).all()
