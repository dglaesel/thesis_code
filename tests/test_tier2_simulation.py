"""Tests for Tier 2 simulation: CIR variance process + ESTAR spread dynamics."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.phase2_core import (
    CIRParams,
    Phase2Params,
    build_cir_params,
    simulate_cir_exact,
    simulate_tier2_spread_paths,
)


def _default_cir_params(**overrides) -> CIRParams:
    defaults = dict(alpha_cir=3.0, theta=0.04, xi=0.30, V0=0.04)
    defaults.update(overrides)
    return CIRParams(**defaults)


def _default_phase2_params(**overrides) -> Phase2Params:
    defaults = dict(
        sigma_min=0.0, delta_sigma=0.0, beta=1.0,
        kappa0=5.0, delta_kappa=5.0, gamma_k=50.0,
        mu=0.0, T=1.0, K=100,
        alpha=1.0, phi=0.02, eta=0.0, c=0.0, v_bar=5.0, Q0=0.0,
    )
    defaults.update(overrides)
    return Phase2Params(**defaults)


class TestCIRExact:
    """Tests for exact CIR simulation via non-central chi-squared."""

    def test_feller_condition(self):
        """Default params satisfy Feller condition: 2*alpha*theta >= xi^2."""
        cp = _default_cir_params()
        assert 2 * cp.alpha_cir * cp.theta >= cp.xi * cp.xi

    def test_non_negativity(self):
        """CIR paths should remain non-negative when Feller condition holds."""
        cp = _default_cir_params()
        V = simulate_cir_exact(M=1000, K=200, T=1.0, cir_params=cp, seed=42)
        assert (V >= 0).all(), "CIR paths went negative"

    def test_shape(self):
        """Output shape should be [M, K+1]."""
        cp = _default_cir_params()
        V = simulate_cir_exact(M=64, K=100, T=1.0, cir_params=cp, seed=0)
        assert V.shape == (64, 101)

    def test_initial_condition(self):
        """V[:, 0] should equal V0."""
        cp = _default_cir_params(V0=0.05)
        V = simulate_cir_exact(M=32, K=50, T=1.0, cir_params=cp, seed=0)
        assert torch.allclose(V[:, 0], torch.full((32,), 0.05, dtype=torch.float64))

    def test_mean_convergence_to_theta(self):
        """E[V_T] should converge to theta for large T."""
        cp = _default_cir_params(alpha_cir=5.0, theta=0.04, V0=0.10)
        V = simulate_cir_exact(M=10000, K=500, T=5.0, cir_params=cp, seed=123)
        # After T=5.0 with alpha=5.0, V should be close to theta
        mean_V_T = V[:, -1].mean().item()
        assert abs(mean_V_T - cp.theta) < 0.005, f"E[V_T]={mean_V_T:.4f}, theta={cp.theta}"

    def test_deterministic_when_xi_zero(self):
        """When xi=0, V follows deterministic ODE: V(t) = theta + (V0-theta)*exp(-alpha*t)."""
        cp = _default_cir_params(xi=0.0, alpha_cir=2.0, theta=0.04, V0=0.10)
        V = simulate_cir_exact(M=4, K=100, T=1.0, cir_params=cp, seed=0)
        dt = 1.0 / 100
        for k in range(101):
            t = k * dt
            expected = cp.theta + (cp.V0 - cp.theta) * math.exp(-cp.alpha_cir * t)
            assert V[0, k].item() == pytest.approx(expected, rel=1e-10)

    def test_reproducibility(self):
        """Same seed should produce identical paths."""
        cp = _default_cir_params()
        V1 = simulate_cir_exact(M=32, K=50, T=1.0, cir_params=cp, seed=42)
        V2 = simulate_cir_exact(M=32, K=50, T=1.0, cir_params=cp, seed=42)
        assert torch.allclose(V1, V2)


class TestBuildCIRParams:
    """Tests for build_cir_params config parsing."""

    def test_parses_config(self):
        config = {
            "tier2": {
                "alpha_cir": 3.0, "theta": 0.04, "xi": 0.30, "V0": 0.04,
                "delta_kappa": 5.0, "gamma": 50.0, "kappa0": 5.0,
                "seed_cir_offset": 10000,
            }
        }
        cp = build_cir_params(config)
        assert cp.alpha_cir == 3.0
        assert cp.theta == 0.04
        assert cp.xi == 0.30
        assert cp.V0 == 0.04


class TestTier2SpreadPaths:
    """Tests for Tier 2 spread simulation with CIR vol + ESTAR mean-reversion."""

    def test_output_shapes(self):
        """Returns (B_H, Z, V) each of shape [M, K+1]."""
        params = _default_phase2_params(K=50)
        cp = _default_cir_params()
        B_H, Z, V = simulate_tier2_spread_paths(
            H=0.5, M=16, params=params, cir_params=cp, seed=0,
        )
        assert B_H.shape == (16, 51)
        assert Z.shape == (16, 51)
        assert V.shape == (16, 51)

    def test_float32_output(self):
        """All outputs should be float32."""
        params = _default_phase2_params(K=50)
        cp = _default_cir_params()
        B_H, Z, V = simulate_tier2_spread_paths(
            H=0.5, M=8, params=params, cir_params=cp, seed=0,
        )
        assert B_H.dtype == torch.float32
        assert Z.dtype == torch.float32
        assert V.dtype == torch.float32

    def test_finite_values(self):
        """All output values should be finite."""
        params = _default_phase2_params(K=100)
        cp = _default_cir_params()
        B_H, Z, V = simulate_tier2_spread_paths(
            H=0.5, M=64, params=params, cir_params=cp, seed=0,
        )
        assert torch.isfinite(B_H).all()
        assert torch.isfinite(Z).all()
        assert torch.isfinite(V).all()

    def test_xi_zero_recovers_tier1_shape(self):
        """With xi=0, CIR is deterministic at theta, so spread uses sqrt(theta) as constant vol.

        This should produce paths with similar statistics to Tier 1 with sigma=sqrt(theta).
        """
        params = _default_phase2_params(
            kappa0=5.0, delta_kappa=0.0, gamma_k=1.0, K=200,
        )
        cp = _default_cir_params(xi=0.0, theta=0.04, V0=0.04)
        B_H, Z, V = simulate_tier2_spread_paths(
            H=0.5, M=100, params=params, cir_params=cp, seed=42,
        )
        # V should be constant at theta=0.04 (=> sqrt(V) = 0.20)
        assert torch.allclose(V, torch.full_like(V, 0.04), atol=1e-5)
        # Z should start at mu=0
        assert torch.allclose(Z[:, 0], torch.zeros(100))

    def test_z_starts_at_mu(self):
        """Spread paths should start at mu."""
        params = _default_phase2_params(mu=0.5, K=50)
        cp = _default_cir_params()
        _, Z, _ = simulate_tier2_spread_paths(
            H=0.5, M=8, params=params, cir_params=cp, seed=0,
        )
        assert torch.allclose(Z[:, 0], torch.full((8,), 0.5))

    def test_different_H_values(self):
        """Should work for various Hurst exponents."""
        params = _default_phase2_params(K=50)
        cp = _default_cir_params()
        for H in [0.125, 0.25, 0.5, 0.75]:
            B_H, Z, V = simulate_tier2_spread_paths(
                H=H, M=8, params=params, cir_params=cp, seed=0,
            )
            assert torch.isfinite(Z).all(), f"Non-finite Z for H={H}"
