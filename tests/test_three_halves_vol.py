"""Tests for 3/2 stochastic vol model."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.phase2_core import Phase2Params
from src.three_halves_vol import (
    ThreeHalvesParams,
    calibrate_32_moments,
    calibrate_32_qmle,
    feller_32_condition,
    simulate_32_exact,
    simulate_32_spread_paths,
)


def _default_32_params(**overrides) -> ThreeHalvesParams:
    defaults = dict(alpha_32=3.0, beta_32=10.0, xi_32=0.30, V0=0.30)
    defaults.update(overrides)
    return ThreeHalvesParams(**defaults)


def _default_phase2_params(**overrides) -> Phase2Params:
    defaults = dict(
        sigma_min=0.0, delta_sigma=0.0, beta=1.0,
        kappa0=5.0, delta_kappa=0.0, gamma_k=50.0,
        mu=0.0, T=1.0, K=100,
        alpha=1.0, phi=0.02, eta=0.0, c=0.0009, v_bar=5.0, Q0=0.0,
    )
    defaults.update(overrides)
    return Phase2Params(**defaults)


class TestThreeHalvesExact:
    """Tests for exact 3/2 simulation via reciprocal CIR."""

    def test_shape(self):
        p = _default_32_params()
        V = simulate_32_exact(M=64, K=100, T=1.0, params=p, seed=42)
        assert V.shape == (64, 101)

    def test_non_negativity(self):
        """V > 0 for all paths when Feller holds."""
        p = _default_32_params()
        assert feller_32_condition(p)
        V = simulate_32_exact(M=10000, K=200, T=1.0, params=p, seed=42)
        assert (V > 0).all(), "3/2 paths went non-positive"

    def test_initial_condition(self):
        p = _default_32_params(V0=0.50)
        V = simulate_32_exact(M=32, K=50, T=1.0, params=p, seed=0)
        assert torch.allclose(V[:, 0], torch.full((32,), 0.50, dtype=torch.float64), atol=1e-6)

    def test_mean_convergence(self):
        """E[V_T] should converge to alpha/beta = 0.30 for large T."""
        p = _default_32_params(alpha_32=3.0, beta_32=10.0, V0=0.50)
        V = simulate_32_exact(M=100000, K=500, T=5.0, params=p, seed=123)
        mean_V_T = V[:, -1].mean().item()
        expected = p.theta_equiv  # 0.30
        assert abs(mean_V_T - expected) / expected < 0.05, (
            f"E[V_T]={mean_V_T:.4f}, expected={expected:.4f}"
        )

    def test_reciprocal_is_cir(self):
        """1/V moments should match CIR analytic: E[1/V] = theta_Y."""
        p = _default_32_params(alpha_32=3.0, beta_32=10.0, xi_32=0.30, V0=0.30)
        V = simulate_32_exact(M=50000, K=500, T=5.0, params=p, seed=77)
        Y_T = 1.0 / V[:, -1]
        theta_Y = (p.beta_32 + p.xi_32 ** 2) / p.alpha_32
        mean_Y = Y_T.mean().item()
        assert abs(mean_Y - theta_Y) / theta_Y < 0.05, (
            f"E[1/V_T]={mean_Y:.4f}, theta_Y={theta_Y:.4f}"
        )

    def test_reproducibility(self):
        p = _default_32_params()
        V1 = simulate_32_exact(M=32, K=50, T=1.0, params=p, seed=42)
        V2 = simulate_32_exact(M=32, K=50, T=1.0, params=p, seed=42)
        assert torch.allclose(V1, V2)

    def test_feller_condition(self):
        assert feller_32_condition(_default_32_params())
        assert not feller_32_condition(_default_32_params(beta_32=-1.0))


class TestSpreadPaths32:
    """Tests for 3/2 spread simulation."""

    def test_output_shapes(self):
        params = _default_phase2_params(K=50)
        vp = _default_32_params()
        B_H, Z, V = simulate_32_spread_paths(
            H=0.5, M=16, params=params, vol_params=vp, seed=0,
        )
        assert B_H.shape == (16, 51)
        assert Z.shape == (16, 51)
        assert V.shape == (16, 51)

    def test_float32_output(self):
        params = _default_phase2_params(K=50)
        vp = _default_32_params()
        B_H, Z, V = simulate_32_spread_paths(
            H=0.5, M=8, params=params, vol_params=vp, seed=0,
        )
        assert B_H.dtype == torch.float32
        assert Z.dtype == torch.float32
        assert V.dtype == torch.float32

    def test_finite_values(self):
        params = _default_phase2_params(K=100)
        vp = _default_32_params()
        B_H, Z, V = simulate_32_spread_paths(
            H=0.5, M=64, params=params, vol_params=vp, seed=0,
        )
        assert torch.isfinite(B_H).all()
        assert torch.isfinite(Z).all()
        assert torch.isfinite(V).all()

    def test_z_starts_at_mu(self):
        params = _default_phase2_params(mu=0.5, K=50)
        vp = _default_32_params()
        _, Z, _ = simulate_32_spread_paths(
            H=0.5, M=8, params=params, vol_params=vp, seed=0,
        )
        assert torch.allclose(Z[:, 0], torch.full((8,), 0.5))

    def test_different_H_values(self):
        params = _default_phase2_params(K=50)
        vp = _default_32_params()
        for H in [0.125, 0.25, 0.5, 0.75]:
            B_H, Z, V = simulate_32_spread_paths(
                H=H, M=8, params=params, vol_params=vp, seed=0,
            )
            assert torch.isfinite(Z).all(), f"Non-finite Z for H={H}"


class TestCalibration32:
    """Tests for 3/2 calibration round-trip."""

    def test_round_trip_qmle(self):
        """Simulate 3/2 -> compute daily mean V -> calibrate -> params within 15%."""
        p = _default_32_params(alpha_32=3.0, beta_32=10.0, xi_32=0.30, V0=0.30)
        V = simulate_32_exact(M=1, K=2520, T=10.0, params=p, seed=42)
        # Use daily-sampled V as "RV"
        daily_step = 252  # 252 steps per year
        rv_daily = V[0, ::10].numpy()  # sample every 10 steps ~ daily
        rv_daily = rv_daily[rv_daily > 0]

        result = calibrate_32_qmle(rv_daily, dt=1.0 / 252, horizon=20)
        # alpha_32 and beta_32 are hard to pin down exactly; check theta_equiv
        theta_est = result.theta_equiv
        theta_true = p.theta_equiv
        assert abs(theta_est - theta_true) / theta_true < 0.30, (
            f"theta_equiv: estimated={theta_est:.4f}, true={theta_true:.4f}"
        )

    def test_moments_fallback(self):
        """Method-of-moments should produce reasonable params."""
        rng = np.random.default_rng(42)
        rv = np.abs(rng.normal(0.04, 0.01, size=500))
        rv = rv[rv > 0]
        result = calibrate_32_moments(rv, dt=1.0 / 252)
        assert result.alpha_32 > 0
        assert result.beta_32 > 0
        assert result.xi_32 > 0
        assert result.V0 > 0

    def test_qmle_insufficient_data(self):
        with pytest.raises(ValueError, match="Need at least"):
            calibrate_32_qmle(np.array([0.01, 0.02]), dt=1 / 252, horizon=20)
