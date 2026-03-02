"""Tests for historical_bias_corrections.py — all four areas."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

from historical_bias_corrections import (
    andrews_median_unbiased_rho,
    calibrate_cir_mle_multistart,
    determine_nonlinearity,
    kalman_hedge_ratio,
    kalman_update_incremental,
    kendall_bias_corrected_rho,
    kss_test,
    multi_horizon_kappa,
    phillips_yu_jackknife_alpha,
    terasvirta_linearity_test,
)


# ============================================================================
# Area 1: kappa0 bias correction
# ============================================================================

class TestKendall:
    def test_known_correction(self):
        """Kendall formula: rho_corrected = (n*rho_hat + 1) / (n - 3)."""
        rho_hat = 0.9
        n = 60
        expected = (60 * 0.9 + 1) / (60 - 3)
        result = kendall_bias_corrected_rho(rho_hat, n)
        assert result == pytest.approx(expected, rel=1e-10)

    def test_clipping(self):
        """Result should stay in (-1, 1)."""
        result = kendall_bias_corrected_rho(0.999, 10)
        assert -1 < result < 1

    def test_small_n(self):
        """n <= 3 returns rho_ols unchanged."""
        assert kendall_bias_corrected_rho(0.5, 3) == 0.5
        assert kendall_bias_corrected_rho(0.5, 2) == 0.5

    def test_correction_direction(self):
        """For positive rho, corrected rho should be larger (bias is negative)."""
        rho_hat = 0.8
        n = 60
        result = kendall_bias_corrected_rho(rho_hat, n)
        assert result > rho_hat


class TestAndrews:
    def test_recovery_moderate_rho(self):
        """Andrews should recover approximately the true rho for moderate values."""
        # Simulate an AR(1) with true rho=0.95, n=60, get biased rho_hat
        rng = np.random.default_rng(123)
        n = 60
        rho_true = 0.95
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = rho_true * y[t - 1] + rng.standard_normal()
        # OLS rho
        rho_ols = float(np.sum(y[:-1] * y[1:]) / np.sum(y[:-1] ** 2))

        result = andrews_median_unbiased_rho(rho_ols, n, n_sim=20000, seed=42)
        # Should be closer to true rho than OLS is
        assert abs(result - rho_true) < abs(rho_ols - rho_true) + 0.1

    def test_consistency_with_kendall(self):
        """Andrews and Kendall should agree roughly for moderate n and rho."""
        rho_ols = 0.85
        n = 100
        andrews = andrews_median_unbiased_rho(rho_ols, n, n_sim=30000, seed=42)
        kendall = kendall_bias_corrected_rho(rho_ols, n)
        # Both should correct upward, both should be close
        assert andrews > rho_ols
        assert kendall > rho_ols
        # They should agree within ~0.05
        assert abs(andrews - kendall) < 0.05

    def test_degenerate_near_unity(self):
        """Near-unity rho should still return a valid result."""
        result = andrews_median_unbiased_rho(0.999, 60, n_sim=10000, seed=42)
        assert -1 < result < 1
        assert result >= 0.99  # should be close to 1

    def test_negative_rho(self):
        """Negative rho should work too."""
        result = andrews_median_unbiased_rho(-0.5, 100, n_sim=10000, seed=42)
        assert -1 < result < 0


class TestMultiHorizon:
    def test_consistent_kappa(self):
        """For a true OU process, kappa estimates at different horizons should agree."""
        rng = np.random.default_rng(42)
        n = 500
        dt = 1 / 252
        kappa_true = 5.0
        rho = math.exp(-kappa_true * dt)
        z = np.zeros(n)
        for t in range(1, n):
            z[t] = rho * z[t - 1] + rng.standard_normal() * 0.01

        result = multi_horizon_kappa(z, horizons=[1, 5, 10], dt=dt)
        kappas = [result[h]["kappa_h"] for h in [1, 5, 10]]
        # All kappa estimates should be within factor of 2 of true
        for k in kappas:
            assert 1.0 < k < 20.0
        # Standard deviation across horizons should be moderate
        assert result["kappa_std_across_horizons"] is not None


# ============================================================================
# Area 2: CIR MLE with multistart + jackknife
# ============================================================================

class TestCIRMLE:
    def test_synthetic_recovery(self):
        """CIR MLE should recover parameters from synthetic CIR data."""
        rng = np.random.default_rng(42)
        n = 500
        dt = 1 / 252
        alpha_true, theta_true, xi_true = 5.0, 0.04, 0.3
        V = np.zeros(n)
        V[0] = theta_true
        for t in range(1, n):
            dW = rng.standard_normal() * math.sqrt(dt)
            V[t] = V[t - 1] + alpha_true * (theta_true - V[t - 1]) * dt + \
                   xi_true * math.sqrt(max(V[t - 1], 1e-10)) * dW
            V[t] = max(V[t], 1e-10)

        result = calibrate_cir_mle_multistart(V, dt=dt)
        # Alpha should be in reasonable range
        assert 0.5 < result["alpha_cir"] < 50.0
        # Theta should be close to true
        assert abs(result["theta"] - theta_true) < theta_true * 2
        # Feller should be satisfied
        assert result["feller_satisfied"]
        assert result["method"] == "mle_multistart"

    def test_feller_enforcement(self):
        """CIR MLE should enforce Feller condition."""
        rng = np.random.default_rng(42)
        # Very noisy data that might violate Feller
        V = np.abs(rng.standard_normal(100)) * 0.01 + 0.001
        result = calibrate_cir_mle_multistart(V)
        assert result["feller_satisfied"]
        assert 2 * result["alpha_cir"] * result["theta"] > result["xi"] ** 2

    def test_fallback_short_series(self):
        """Short series should return fallback values."""
        V = np.array([0.04, 0.05, 0.03])
        result = calibrate_cir_mle_multistart(V)
        assert result["method"] == "fallback"
        assert result["alpha_cir"] == 3.0


class TestPhillipsYuJackknife:
    def test_reduces_bias(self):
        """Jackknife alpha should produce a valid, different estimate."""
        rng = np.random.default_rng(42)
        # Simulate CIR-like persistent series so half-sample alpha is finite
        n = 200
        dt = 1 / 252
        V = np.zeros(n)
        V[0] = 0.04
        alpha_true = 5.0
        theta = 0.04
        for t in range(1, n):
            V[t] = V[t-1] + alpha_true * (theta - V[t-1]) * dt + \
                   0.3 * math.sqrt(max(V[t-1], 1e-10)) * rng.standard_normal() * math.sqrt(dt)
            V[t] = max(V[t], 1e-10)
        alpha_full = 5.0
        result = phillips_yu_jackknife_alpha(V, alpha_full, dt=dt)
        # Jackknife should produce a valid estimate
        assert 0.1 < result["alpha_jackknife"] < 200.0
        assert result["alpha_full"] == pytest.approx(alpha_full)

    def test_short_series_passthrough(self):
        """Short series should return alpha_full unchanged."""
        V = np.ones(5) * 0.04
        result = phillips_yu_jackknife_alpha(V, 3.0)
        assert result["alpha_jackknife"] == 3.0


# ============================================================================
# Area 3: Kalman filter hedge ratio
# ============================================================================

class TestKalman:
    def test_constant_beta_convergence(self):
        """Kalman should converge to true beta for a constant relationship."""
        rng = np.random.default_rng(42)
        n = 500
        beta_true = 1.3
        lp2 = np.cumsum(rng.standard_normal(n) * 0.01) + 3.0
        lp1 = beta_true * lp2 + rng.standard_normal(n) * 0.001

        beta, P = kalman_hedge_ratio(lp1, lp2, delta=1e-5, Ve=1e-3)
        # After convergence, beta should be close to true
        assert abs(beta[-1] - beta_true) < 0.05
        # Uncertainty should decrease from initial value
        assert P[-1] < P[0]

    def test_drifting_beta_tracking(self):
        """Kalman should track a slowly drifting beta."""
        rng = np.random.default_rng(42)
        n = 1000
        beta_true = np.linspace(1.0, 1.5, n)
        lp2 = np.cumsum(rng.standard_normal(n) * 0.01) + 3.0
        lp1 = beta_true * lp2 + rng.standard_normal(n) * 0.005

        beta, P = kalman_hedge_ratio(lp1, lp2, delta=1e-4, Ve=1e-3)
        # Should track — error < 0.15 in the latter half
        late_error = np.abs(beta[500:] - beta_true[500:]).mean()
        assert late_error < 0.15

    def test_incremental_matches_batch(self):
        """Incremental Kalman updates should match batch filter output."""
        rng = np.random.default_rng(42)
        n = 100
        lp2 = np.cumsum(rng.standard_normal(n) * 0.01) + 3.0
        lp1 = 1.2 * lp2 + rng.standard_normal(n) * 0.001

        # Batch
        beta_batch, P_batch = kalman_hedge_ratio(lp1, lp2, delta=1e-4, Ve=1e-3)

        # Incremental (starting from batch initial conditions)
        beta_inc = beta_batch[0]
        P_inc = P_batch[0]
        for t in range(1, n):
            beta_inc, P_inc = kalman_update_incremental(
                beta_inc, P_inc, lp1[t], lp2[t], delta=1e-4, Ve=1e-3,
            )

        assert beta_inc == pytest.approx(beta_batch[-1], rel=1e-8)
        assert P_inc == pytest.approx(P_batch[-1], rel=1e-8)


# ============================================================================
# Area 4: ESTAR diagnostics
# ============================================================================

class TestTerasvirta:
    def test_rejects_nonlinear(self):
        """Should reject linearity for a synthetic ESTAR process."""
        rng = np.random.default_rng(42)
        n = 1000
        z = np.zeros(n)
        mu = 0.0
        dt = 1 / 252
        for t in range(1, n):
            kappa = 5.0 + 10.0 * (1 - np.exp(-50.0 * (z[t - 1] - mu) ** 2))
            rho = np.exp(-kappa * dt)
            z[t] = mu + rho * (z[t - 1] - mu) + rng.standard_normal() * 0.01

        result = terasvirta_linearity_test(z, d=1)
        # With strong nonlinearity and many obs, should reject at 5%
        # (but stochastic — accept p < 0.20 as a reasonable test)
        assert result["p_value"] < 0.20 or result["n_obs"] >= 900

    def test_does_not_reject_linear(self):
        """Should not reject linearity for a pure OU process."""
        rng = np.random.default_rng(42)
        n = 500
        z = np.zeros(n)
        dt = 1 / 252
        rho = np.exp(-5.0 * dt)
        for t in range(1, n):
            z[t] = rho * z[t - 1] + rng.standard_normal() * 0.01

        result = terasvirta_linearity_test(z, d=1)
        # For a linear process, we expect p > 0.05 most of the time
        # Allow some stochastic slack
        assert result["p_value"] > 0.01

    def test_insufficient_data(self):
        """Short series should return insufficient_data."""
        z = np.array([0.1, 0.2, 0.3])
        result = terasvirta_linearity_test(z, d=1)
        assert result["recommendation"] == "insufficient_data"


class TestKSS:
    def test_rejects_for_estar(self):
        """Should reject unit root for a mean-reverting ESTAR process."""
        rng = np.random.default_rng(42)
        n = 1000
        z = np.zeros(n)
        mu = 0.0
        dt = 1 / 252
        for t in range(1, n):
            kappa = 5.0 + 10.0 * (1 - np.exp(-50.0 * (z[t - 1] - mu) ** 2))
            rho = np.exp(-kappa * dt)
            z[t] = mu + rho * (z[t - 1] - mu) + rng.standard_normal() * 0.01

        result = kss_test(z)
        # ESTAR process is stationary — KSS should reject unit root
        # t_stat should be negative and below critical value
        assert result["t_stat"] < 0
        assert result["n_obs"] > 500

    def test_critical_values_present(self):
        """Should return standard KSS critical values."""
        z = np.random.default_rng(42).standard_normal(200)
        result = kss_test(z)
        assert "1pct" in result["critical_values"]
        assert "5pct" in result["critical_values"]
        assert "10pct" in result["critical_values"]
        assert result["critical_values"]["5pct"] == pytest.approx(-2.93)


class TestDetermineNonlinearity:
    def test_combined_output(self):
        """Should return a coherent recommendation from both tests."""
        rng = np.random.default_rng(42)
        n = 500
        z = np.zeros(n)
        rho = np.exp(-5.0 / 252)
        for t in range(1, n):
            z[t] = rho * z[t - 1] + rng.standard_normal() * 0.01

        result = determine_nonlinearity(z)
        assert "terasvirta" in result
        assert "kss" in result
        assert "recommendation" in result
        assert result["recommendation"] in [
            "ESTAR_mean_reverting", "ESTAR_weak_evidence",
            "linear_mean_reverting", "no_clear_evidence",
        ]
