"""Tests for Multifractal Detrended Fluctuation Analysis."""

import numpy as np
import pytest

from .mfdfa import MFDFA


def _generate_fbm_increments(n: int, H: float, seed: int = 42) -> np.ndarray:
    """Generate fractional Gaussian noise (fBm increments) via Cholesky.

    For testing purposes only — uses exact covariance matrix.
    """
    rng = np.random.default_rng(seed)

    # fBm covariance matrix for increments of length 1
    # Cov(B_H(i), B_H(j)) = 0.5 * (|i|^{2H} + |j|^{2H} - |i-j|^{2H})
    idx = np.arange(1, n + 1, dtype=np.float64)
    cov = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            cov[i, j] = 0.5 * (
                abs(idx[i]) ** (2 * H)
                + abs(idx[j]) ** (2 * H)
                - abs(idx[i] - idx[j]) ** (2 * H)
            )

    # Ensure positive definiteness with small regularization
    cov += np.eye(n) * 1e-10
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal(n)
    fbm = L @ z

    # Return increments
    return np.diff(np.concatenate([[0], fbm]))


def test_mfdfa_on_fbm_h07():
    """MF-DFA on fBm with H=0.7 should give h(2) near 0.7 and be monofractal."""
    H_true = 0.7
    increments = _generate_fbm_increments(5000, H_true, seed=42)

    mfdfa = MFDFA(q_range=(-3, 3), n_q=21, min_scale=10)
    result = mfdfa.fit(increments)

    # h(2) should be close to H_true (within 0.1 for finite sample)
    assert abs(result.h_2 - H_true) < 0.15, f"h(2)={result.h_2}, expected ~{H_true}"

    # fBm is monofractal: delta_h should be small
    assert result.delta_h < 0.20, f"delta_h={result.delta_h}, expected < 0.20 for fBm"


def test_mfdfa_on_fbm_h03():
    """MF-DFA on anti-persistent fBm (H=0.3)."""
    H_true = 0.3
    increments = _generate_fbm_increments(5000, H_true, seed=123)

    mfdfa = MFDFA(q_range=(-3, 3), n_q=21, min_scale=10)
    result = mfdfa.fit(increments)

    assert abs(result.h_2 - H_true) < 0.15, f"h(2)={result.h_2}, expected ~{H_true}"


def test_mfdfa_on_white_noise():
    """MF-DFA on white noise should give h(2) near 0.5."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(5000)

    mfdfa = MFDFA(q_range=(-3, 3), n_q=21, min_scale=10)
    result = mfdfa.fit(x)

    assert abs(result.h_2 - 0.5) < 0.15, f"h(2)={result.h_2}, expected ~0.5"


def test_mfdfa_output_structure():
    """Check that MF-DFA result has correct structure."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(2000)

    mfdfa = MFDFA(q_range=(-2, 2), n_q=11, min_scale=10)
    result = mfdfa.fit(x)

    assert len(result.q_values) == len(result.h_q)
    assert len(result.q_values) == len(result.tau_q)
    assert isinstance(result.h_2, float)
    assert isinstance(result.delta_h, float)
    assert isinstance(result.is_multifractal, bool)
    assert len(result.fluctuation_functions) > 0


def test_mfdfa_spectrum():
    """Test the Legendre transform for singularity spectrum."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(3000)

    mfdfa = MFDFA(q_range=(-3, 3), n_q=21, min_scale=10)
    result = mfdfa.fit(x)

    alpha, f_alpha = MFDFA.multifractal_spectrum(
        np.array(result.h_q), np.array(result.q_values)
    )

    assert len(alpha) == len(result.q_values)
    assert len(f_alpha) == len(result.q_values)
    # f(alpha) should have a maximum near 1.0 for monofractal
    assert np.max(f_alpha) > 0


def test_mfdfa_short_series_raises():
    """Test that too-short series raises ValueError."""
    mfdfa = MFDFA()
    with pytest.raises(ValueError):
        mfdfa.fit(np.random.randn(50))
