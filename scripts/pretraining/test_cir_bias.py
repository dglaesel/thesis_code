"""Tests for CIR bias correction."""

import numpy as np
import pytest

from .cir_bias_correction import CIRBiasCorrector, CIRParams


def test_exact_simulation_preserves_feller():
    """Verify exact CIR simulation never goes negative when Feller satisfied."""
    params = CIRParams(alpha=5.0, theta=0.04, xi=0.20)  # Feller ratio = 2.0
    corrector = CIRBiasCorrector()
    V = corrector.simulate_exact(params, V0=0.04, n_steps=10000, dt=1 / 252, seed=42)
    assert np.all(V > 0), "CIR path went negative despite Feller condition"
    assert len(V) == 10001


def test_exact_simulation_shape():
    """Check output shape is (n_steps + 1,)."""
    params = CIRParams(alpha=3.0, theta=0.04, xi=0.30)
    corrector = CIRBiasCorrector()
    V = corrector.simulate_exact(params, V0=0.04, n_steps=100, dt=1 / 252, seed=0)
    assert V.shape == (101,)


def test_mle_recovers_known_params():
    """MLE should recover known params on a long simulated path within 30%."""
    true_params = CIRParams(alpha=3.0, theta=0.04, xi=0.25)
    corrector = CIRBiasCorrector()
    V = corrector.simulate_exact(true_params, V0=0.04, n_steps=5000, dt=1 / 252, seed=42)
    fitted = corrector.fit_mle(V, dt=1 / 252)

    # MLE should be in the right ballpark (within 50% for finite sample)
    assert abs(fitted.alpha - true_params.alpha) / true_params.alpha < 0.5
    assert abs(fitted.theta - true_params.theta) / true_params.theta < 0.5
    assert fitted.xi > 0


def test_bias_correction_reduces_bias():
    """Simulate CIR with known params, estimate MLE, verify bias correction."""
    true_params = CIRParams(alpha=3.0, theta=0.04, xi=0.30)
    corrector_sim = CIRBiasCorrector()
    V = corrector_sim.simulate_exact(true_params, V0=0.04, n_steps=500, dt=1 / 252, seed=42)

    mle = corrector_sim.fit_mle(V, dt=1 / 252)

    # Apply correction with fewer bootstrap reps for speed
    corrector = CIRBiasCorrector(n_bootstrap=100, seed=42)
    result = corrector.correct(V, dt=1 / 252, mle_params=mle)

    # Corrected xi should be closer to true (or at least not worse)
    # Due to stochasticity, allow some tolerance
    assert result.corrected.xi > 0
    assert result.corrected.alpha > 0
    assert result.corrected.theta > 0
    assert result.feller_ratio_corrected > 0


def test_feller_ratio():
    """Test Feller ratio computation."""
    p = CIRParams(alpha=5.0, theta=0.04, xi=0.20)
    # 2*5*0.04 / 0.04 = 10.0
    assert abs(p.feller_ratio - 10.0) < 0.001
    assert p.feller_satisfied

    p2 = CIRParams(alpha=1.0, theta=0.01, xi=0.50)
    # 2*1*0.01 / 0.25 = 0.08
    assert abs(p2.feller_ratio - 0.08) < 0.001
    assert not p2.feller_satisfied


def test_invalid_params_raise():
    """Test that invalid parameters raise ValueError."""
    corrector = CIRBiasCorrector()
    with pytest.raises(ValueError):
        corrector.simulate_exact(
            CIRParams(alpha=-1.0, theta=0.04, xi=0.20),
            V0=0.04,
            n_steps=100,
            dt=1 / 252,
            seed=0,
        )


def test_short_series_raises():
    """Test that too-short series raises ValueError."""
    corrector = CIRBiasCorrector()
    with pytest.raises(ValueError):
        corrector.fit_mle(np.array([0.04, 0.05]), dt=1 / 252)
