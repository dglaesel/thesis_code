"""Variance-matching parameterization for fractional OU state-dependent coefficients.

Implements the H-dependent steepness scaling from Chapter 6:
    beta(H)  = beta_ref  * phi(H)
    gamma(H) = gamma_ref * phi(H)

where phi(H) = kappa0^{2H-1} / (2H * Gamma(2H)), normalised so phi(0.5) = 1.
"""

from __future__ import annotations

import math


def stationary_variance(H: float, sigma_min: float, kappa0: float) -> float:
    """Stationary variance of the fractional OU process.

    s(H)^2 = sigma_min^2 * H * Gamma(2H) / kappa0^{2H}
    """
    return sigma_min ** 2 * H * math.gamma(2.0 * H) / kappa0 ** (2.0 * H)


def phi_ratio(H: float, kappa0: float) -> float:
    """Variance-matching ratio phi(H) = kappa0^{2H-1} / (2H * Gamma(2H)).

    Satisfies phi(0.5) = 1 for any kappa0.
    """
    return kappa0 ** (2.0 * H - 1.0) / (2.0 * H * math.gamma(2.0 * H))


def beta_matched(H: float, beta_ref: float, kappa0: float) -> float:
    """H-dependent volatility steepness: beta(H) = beta_ref * phi(H)."""
    return beta_ref * phi_ratio(H, kappa0)


def gamma_matched(H: float, gamma_ref: float, kappa0: float) -> float:
    """H-dependent mean-reversion steepness: gamma(H) = gamma_ref * phi(H)."""
    return gamma_ref * phi_ratio(H, kappa0)


def beta_ref_from_k(k_sigma: float, sigma_min: float, kappa0: float) -> float:
    """Compute beta_ref so that sigma reaches half-activation at k_sigma s.d. from mu.

    beta_ref = arctanh(0.5) / (k_sigma^2 * s(0.5)^2)
    """
    s2_half = stationary_variance(0.5, sigma_min, kappa0)
    return math.atanh(0.5) / (k_sigma ** 2 * s2_half)


def gamma_ref_from_k(k_kappa: float, sigma_min: float, kappa0: float) -> float:
    """Compute gamma_ref so that kappa reaches half-activation at k_kappa s.d. from mu.

    gamma_ref = ln(2) / (k_kappa^2 * s(0.5)^2)
    """
    s2_half = stationary_variance(0.5, sigma_min, kappa0)
    return math.log(2.0) / (k_kappa ** 2 * s2_half)


def v_bar_from_H(
    H: float,
    kappa0: float = 5.0,
    sigma_min: float = 0.2,
    eta: float = 0.001,
    phi: float = 0.02,
    quantile_z: float = 2.576,
) -> float:
    """Riccati-calibrated clipping bound for Hurst parameter H.

    Computes v_bar from the 99th percentile of the stationary distribution
    of the unconstrained Riccati-optimal trading rate at H=0.5, scaled by
    the H-dependent fOU stationary-variance ratio.

    The formula:
        v_bar(H) = quantile_z * sigma_{v*}(0.5) * max(1, sqrt(Gamma(2H+1) * kappa0^{1-2H}))

    The floor at 1 ensures v_bar never drops below the Markovian baseline
    for H > 0.5.
    """
    # Steady-state Riccati coefficients at H=0.5
    b_ss = -math.sqrt(eta * phi)
    c_U_ss = kappa0 / (b_ss / eta - kappa0)

    # Feedback gains: v* = (c_U z + 2b q) / (2 eta)
    z_coeff = c_U_ss / (2.0 * eta)
    q_coeff = b_ss / eta

    # Stationary (Z, Q) covariance under optimal feedback (Lyapunov equation)
    var_z = sigma_min ** 2 / (2.0 * kappa0)
    cov_zq = z_coeff * var_z / (kappa0 - q_coeff)
    var_q = z_coeff * cov_zq / (-q_coeff)

    # Variance of v*
    var_v = (
        z_coeff ** 2 * var_z
        + q_coeff ** 2 * var_q
        + 2.0 * z_coeff * q_coeff * cov_zq
    )
    sigma_v = math.sqrt(var_v)

    # H-dependent scaling with floor
    scaling = math.sqrt(math.gamma(2.0 * H + 1.0) * kappa0 ** (1.0 - 2.0 * H))
    scaling = max(1.0, scaling)

    return quantile_z * sigma_v * scaling


def activation_halfwidth_sigma(beta: float) -> float:
    """Distance from mu where tanh(beta * d^2) = 0.5.

    d_sigma = sqrt(arctanh(0.5) / beta)
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    return math.sqrt(math.atanh(0.5) / beta)


def activation_halfwidth_kappa(gamma_val: float) -> float:
    """Distance from mu where 1 - exp(-gamma * d^2) = 0.5.

    d_kappa = sqrt(ln(2) / gamma)
    """
    if gamma_val <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma_val}")
    return math.sqrt(math.log(2.0) / gamma_val)
