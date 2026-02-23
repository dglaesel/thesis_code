"""Tests for save_paths functionality in rollout_objective and rollout_baseline_rule."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.phase2_core import Phase2Params, rollout_baseline_rule, rollout_objective
from src.policy import LinearPolicy


def _make_params(**overrides) -> Phase2Params:
    defaults = dict(
        sigma_min=0.10, delta_sigma=0.0, beta=1.0,
        kappa0=10.0, delta_kappa=0.0, gamma_k=1.0,
        mu=0.0, T=1.0, K=20,
        alpha=1.0, phi=0.02, eta=0.001, c=0.002, v_bar=5.0, Q0=0.0,
    )
    defaults.update(overrides)
    return Phase2Params(**defaults)


def _make_test_data(M: int, K: int, dim: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    Z = torch.tensor(rng.standard_normal((M, K + 1)) * 0.1, dtype=torch.float64)
    feats = torch.tensor(rng.standard_normal((M, K + 1, dim)) * 0.01, dtype=torch.float64)
    return Z, feats


class TestRolloutObjectivePathwise:
    def test_save_paths_false_unchanged(self):
        """save_paths=False must produce identical output to the original behavior."""
        params = _make_params()
        Z, feats = _make_test_data(M=32, K=params.K, dim=2)
        policy = LinearPolicy(2).to(dtype=torch.float64)
        torch.manual_seed(0)

        policy.eval()
        with torch.no_grad():
            j1, aux1 = rollout_objective(Z=Z, features=feats, policy=policy, params=params, save_paths=False)
            j2, aux2 = rollout_objective(Z=Z, features=feats, policy=policy, params=params)

        assert torch.allclose(j1, j2, atol=0)
        assert torch.allclose(aux1["W_T"], aux2["W_T"], atol=0)
        assert torch.allclose(aux1["Q_T"], aux2["Q_T"], atol=0)
        assert "W_path" not in aux1
        assert "W_path" not in aux2

    def test_terminal_consistency(self):
        """W_path[:, -1] must equal W_T, Q_path[:, 0] must equal Q0."""
        params = _make_params(Q0=0.5)
        Z, feats = _make_test_data(M=16, K=params.K, dim=2)
        policy = LinearPolicy(2).to(dtype=torch.float64)

        policy.eval()
        with torch.no_grad():
            j, aux = rollout_objective(Z=Z, features=feats, policy=policy, params=params, save_paths=True)

        assert "W_path" in aux
        assert "Q_path" in aux
        assert aux["W_path"].shape == (16, params.K + 1)
        assert aux["Q_path"].shape == (16, params.K + 1)
        assert torch.allclose(aux["W_path"][:, -1], aux["W_T"], atol=1e-12)
        assert torch.allclose(aux["Q_path"][:, 0], torch.full((16,), params.Q0, dtype=torch.float64), atol=0)
        assert torch.allclose(aux["W_path"][:, 0], torch.zeros(16, dtype=torch.float64), atol=0)

    def test_j_identical_with_and_without_save(self):
        """J values must be bit-identical regardless of save_paths."""
        params = _make_params()
        Z, feats = _make_test_data(M=16, K=params.K, dim=2)
        policy = LinearPolicy(2).to(dtype=torch.float64)

        policy.eval()
        with torch.no_grad():
            j_no, aux_no = rollout_objective(Z=Z, features=feats, policy=policy, params=params, save_paths=False)
            j_yes, aux_yes = rollout_objective(Z=Z, features=feats, policy=policy, params=params, save_paths=True)

        assert torch.allclose(j_no, j_yes, atol=0)
        assert torch.allclose(aux_no["W_T"], aux_yes["W_T"], atol=0)
        assert torch.allclose(aux_no["Q_T"], aux_yes["Q_T"], atol=0)
        assert torch.allclose(aux_no["turnover"], aux_yes["turnover"], atol=0)


class TestRolloutBaselinePathwise:
    def test_save_paths_false_unchanged(self):
        """save_paths=False must produce identical output to the original behavior."""
        params = _make_params()
        rng = np.random.default_rng(7)
        Z = rng.standard_normal((32, params.K + 1)) * 0.1

        def rule(_k, z_k, q):
            return -2.0 * (z_k - params.mu) - 1.0 * q

        j1, aux1 = rollout_baseline_rule(Z=Z, params=params, control_rule=rule, save_paths=False)
        j2, aux2 = rollout_baseline_rule(Z=Z, params=params, control_rule=rule)

        np.testing.assert_array_equal(j1, j2)
        np.testing.assert_array_equal(aux1["W_T"], aux2["W_T"])
        assert "W_path" not in aux1
        assert "W_path" not in aux2

    def test_terminal_consistency(self):
        """W_path[:, -1] must equal W_T for baseline rollout."""
        params = _make_params(Q0=0.3)
        rng = np.random.default_rng(7)
        Z = rng.standard_normal((16, params.K + 1)) * 0.1

        def rule(_k, z_k, q):
            return -2.0 * (z_k - params.mu) - 1.0 * q

        j, aux = rollout_baseline_rule(Z=Z, params=params, control_rule=rule, save_paths=True)

        assert "W_path" in aux
        assert "Q_path" in aux
        assert aux["W_path"].shape == (16, params.K + 1)
        np.testing.assert_allclose(aux["W_path"][:, -1], aux["W_T"], atol=1e-12)
        np.testing.assert_allclose(aux["Q_path"][:, 0], np.full(16, params.Q0), atol=0)
        np.testing.assert_allclose(aux["W_path"][:, 0], np.zeros(16), atol=0)

    def test_j_identical_with_and_without_save(self):
        """J values must be bit-identical regardless of save_paths."""
        params = _make_params()
        rng = np.random.default_rng(7)
        Z = rng.standard_normal((16, params.K + 1)) * 0.1

        def rule(_k, z_k, q):
            return -2.0 * (z_k - params.mu) - 1.0 * q

        j_no, aux_no = rollout_baseline_rule(Z=Z, params=params, control_rule=rule, save_paths=False)
        j_yes, aux_yes = rollout_baseline_rule(Z=Z, params=params, control_rule=rule, save_paths=True)

        np.testing.assert_array_equal(j_no, j_yes)
        np.testing.assert_array_equal(aux_no["W_T"], aux_yes["W_T"])
        np.testing.assert_array_equal(aux_no["Q_T"], aux_yes["Q_T"])
        np.testing.assert_array_equal(aux_no["turnover"], aux_yes["turnover"])
