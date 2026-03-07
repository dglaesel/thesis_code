"""3/2 stochastic volatility model for crypto perpetual futures.

Model:  dV = V(alpha_32 - beta_32 * V) dt + xi_32 * V^{3/2} dW

The reciprocal Y = 1/V follows a CIR process:
    dY = alpha_32 * ((beta_32 + xi_32^2) / alpha_32 - Y) dt - xi_32 * sqrt(Y) dW

This allows exact simulation via non-central chi-squared (reusing simulate_cir_exact).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from src.fbm import simulate_fbm
from src.phase2_core import CIRParams, Phase2Params, kappa_state, simulate_cir_exact


@dataclass(frozen=True)
class ThreeHalvesParams:
    """Parameters for the 3/2 stochastic vol model."""
    alpha_32: float    # drift (mean-reversion speed of V toward alpha/beta)
    beta_32: float     # mean-reversion strength
    xi_32: float       # vol-of-vol
    V0: float          # initial variance

    @property
    def theta_equiv(self) -> float:
        """Stationary mean E[V] = alpha_32 / beta_32."""
        if self.beta_32 == 0:
            return float("inf")
        return self.alpha_32 / self.beta_32


def feller_32_condition(p: ThreeHalvesParams) -> bool:
    """Check Feller condition for the reciprocal CIR process Y = 1/V.

    The CIR for Y has params: alpha_Y = alpha_32, theta_Y = (beta_32 + xi_32^2)/alpha_32,
    xi_Y = xi_32.  Feller: 2 * alpha_Y * theta_Y > xi_Y^2
    => 2 * (beta_32 + xi_32^2) > xi_32^2
    => 2 * beta_32 + xi_32^2 > 0
    which always holds when beta_32 > 0.
    """
    return p.beta_32 > 0


def _to_cir_params(p: ThreeHalvesParams) -> CIRParams:
    """Map 3/2 params to reciprocal CIR params for Y = 1/V."""
    theta_y = (p.beta_32 + p.xi_32 ** 2) / p.alpha_32
    return CIRParams(
        alpha_cir=p.alpha_32,
        theta=theta_y,
        xi=p.xi_32,
        V0=1.0 / p.V0,
    )


def simulate_32_exact(
    M: int,
    K: int,
    T: float,
    params: ThreeHalvesParams,
    seed: int,
) -> torch.Tensor:
    """Exact 3/2 simulation via reciprocal CIR. Returns float64 [M, K+1]."""
    cir_p = _to_cir_params(params)
    Y = simulate_cir_exact(M, K, T, cir_p, seed)  # [M, K+1] float64
    # V = 1/Y, clamp Y away from zero for numerical safety
    Y_safe = torch.clamp(Y, min=1e-12)
    V = 1.0 / Y_safe
    return V


def simulate_32_spread_paths(
    *,
    H: float,
    M: int,
    params: Phase2Params,
    vol_params: ThreeHalvesParams,
    seed: int,
    seed_vol_offset: int = 10000,
    fbm_method: str = "davies-harte",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate spread with 3/2 stochastic vol: dZ = -kappa(Z)(Z-mu)dt + sqrt(V)dB^H.

    Returns (B_H, Z, V) as float32 [M, K+1] — same interface as
    simulate_tier2_spread_paths().
    """
    B_H = simulate_fbm(
        H=H,
        T=params.T,
        K=params.K,
        M=M,
        device=torch.device("cpu"),
        seed=seed,
        method=fbm_method,
    )
    dB = (B_H[:, 1:] - B_H[:, :-1]).to(torch.float64)
    dt = params.T / params.K

    V = simulate_32_exact(M, params.K, params.T, vol_params, seed=seed + seed_vol_offset)

    Z = torch.zeros((M, params.K + 1), dtype=torch.float64)
    Z[:, 0] = params.mu

    for k in range(params.K):
        z_k = Z[:, k]
        v_k = V[:, k]
        kap_k = kappa_state(z_k, params)
        drift = -kap_k * (z_k - params.mu) * dt
        sqrt_v = torch.sqrt(torch.clamp(v_k, min=0.0))
        diff = sqrt_v * dB[:, k]
        Z[:, k + 1] = z_k + drift + diff

    B_H32 = B_H.to(torch.float32)
    Z32 = Z.to(torch.float32)
    V32 = V.to(torch.float32)
    if not torch.isfinite(B_H32).all():
        raise FloatingPointError("Non-finite values in B_H paths.")
    if not torch.isfinite(Z32).all():
        raise FloatingPointError("Non-finite values in 3/2 Z paths.")
    if not torch.isfinite(V32).all():
        raise FloatingPointError("Non-finite values in 3/2 V paths.")
    return B_H32, Z32, V32


def calibrate_32_qmle(
    rv_series: np.ndarray,
    dt: float,
    horizon: int = 20,
) -> ThreeHalvesParams:
    """QMLE calibration of 3/2 model from realized variance series.

    Strategy: Y = 1/RV follows approximate CIR. Estimate CIR params on Y
    via lag-`horizon` AR(1) on log(Y) with Kendall bias correction, then
    map back to 3/2 params.

    Args:
        rv_series: Realized variance time series (e.g., daily RV). Must be > 0.
        dt: Time step in years (e.g., 1/252 for daily).
        horizon: AR lag for debiasing (default 20).

    Returns:
        ThreeHalvesParams with calibrated parameters.
    """
    rv = np.asarray(rv_series, dtype=np.float64)
    rv = rv[rv > 0]
    if len(rv) < horizon + 5:
        raise ValueError(f"Need at least {horizon + 5} positive RV observations, got {len(rv)}")

    # Work in reciprocal space Y = 1/RV (approximate CIR)
    Y = 1.0 / rv
    log_Y = np.log(Y)

    # AR(horizon) on log(Y): log(Y_{t+h}) = c + rho_h * log(Y_t) + eps
    x = log_Y[:-horizon]
    y = log_Y[horizon:]
    n = len(x)
    x_dm = x - x.mean()
    y_dm = y - y.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-30:
        raise ValueError("Degenerate log(1/RV) series — zero variance")
    rho_h = float(x_dm @ y_dm / denom)

    # Kendall bias correction
    rho_h_corr = (n * rho_h + 1) / (n - 3)
    rho_h_corr = np.clip(rho_h_corr, -1 + 1e-10, 1 - 1e-10)

    # Map to CIR alpha for Y
    h_dt = horizon * dt
    if rho_h_corr <= 0:
        alpha_cir = -np.log(1e-10) / h_dt
    else:
        alpha_cir = -np.log(rho_h_corr) / h_dt

    # Moments of Y for theta_Y and xi_Y
    mean_Y = float(np.mean(Y))
    var_Y = float(np.var(Y, ddof=1)) if len(Y) > 1 else mean_Y * 0.1

    # CIR stationary: E[Y] = theta_Y, Var[Y] = theta_Y * xi^2 / (2 * alpha)
    theta_Y = mean_Y
    if theta_Y < 1e-12:
        theta_Y = 1e-6
    xi_sq = 2.0 * alpha_cir * var_Y / theta_Y
    xi_32 = math.sqrt(max(xi_sq, 1e-10))

    # Map back to 3/2 params: alpha_Y = alpha_32, theta_Y = (beta_32 + xi_32^2)/alpha_32
    alpha_32 = alpha_cir
    beta_32 = alpha_32 * theta_Y - xi_32 ** 2
    if beta_32 < 0.01:
        beta_32 = 0.01

    V0 = float(rv[-1]) if rv[-1] > 0 else float(np.mean(rv))

    return ThreeHalvesParams(
        alpha_32=alpha_32,
        beta_32=beta_32,
        xi_32=xi_32,
        V0=V0,
    )


def calibrate_32_moments(
    rv_series: np.ndarray,
    dt: float,
) -> ThreeHalvesParams:
    """Method-of-moments fallback for 3/2 model calibration.

    Uses E[V] = alpha/beta, Var[V] from stationary distribution,
    and AR(1) on V for alpha estimate.
    """
    rv = np.asarray(rv_series, dtype=np.float64)
    rv = rv[rv > 0]
    if len(rv) < 10:
        raise ValueError(f"Need at least 10 positive RV observations, got {len(rv)}")

    mean_V = float(np.mean(rv))
    var_V = float(np.var(rv, ddof=1))
    if mean_V < 1e-12:
        mean_V = 1e-6

    # AR(1) on V for alpha estimate
    x = rv[:-1]
    y = rv[1:]
    x_dm = x - x.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-30:
        rho1 = 0.99
    else:
        rho1 = float(x_dm @ (y - y.mean()) / denom)
    rho1 = np.clip(rho1, 1e-10, 1 - 1e-10)
    alpha_32 = -np.log(rho1) / dt

    # E[V] = alpha/beta => beta = alpha/E[V]
    beta_32 = alpha_32 / mean_V
    if beta_32 < 0.01:
        beta_32 = 0.01

    # Approximate xi from var_V (crude)
    # For 3/2 model, stationary variance is complex; use CIR-like approximation
    xi_sq = 2.0 * alpha_32 * var_V / (mean_V ** 2) if mean_V > 0 else 0.1
    xi_32 = math.sqrt(max(xi_sq, 1e-10))

    V0 = float(rv[-1]) if rv[-1] > 0 else mean_V

    return ThreeHalvesParams(
        alpha_32=alpha_32,
        beta_32=beta_32,
        xi_32=xi_32,
        V0=V0,
    )
