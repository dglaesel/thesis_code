"""Core utilities for Phase 2 (3D pairs-trading control)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable

import iisignature
import numpy as np
import torch

from src.fbm import simulate_fbm
from src.signatures import compute_logsignatures, time_augment

LOGSIG_DIMS = {1: 2, 2: 3, 3: 5, 4: 8, 5: 14}
LOGSIG_DIMS_3D = {1: 3, 2: 6, 3: 14, 4: 32}


@dataclass(frozen=True)
class CIRParams:
    """dV = alpha*(theta-V)dt + xi*sqrt(V)dW."""
    alpha_cir: float
    theta: float
    xi: float
    V0: float


@dataclass(frozen=True)
class Phase2Params:
    # Volatility: sigma(z) = sigma_min + delta_sigma * tanh(beta * (z-mu)^2)
    sigma_min: float       # > 0
    delta_sigma: float     # >= 0 (0 = constant coefficients)
    beta: float            # > 0
    # Mean-reversion: kappa(z) = kappa0 + delta_kappa * (1-exp(-gamma_k*(z-mu)^2))
    kappa0: float          # > 0
    delta_kappa: float     # >= 0 (0 = constant coefficients)
    gamma_k: float         # > 0
    # Common
    mu: float
    # Control/simulation
    T: float
    K: int
    alpha: float
    phi: float
    eta: float
    c: float               # proportional transaction cost (bid-ask half-spread)
    v_bar: float
    Q0: float


def format_float_tag(x: float) -> str:
    """Filesystem-safe float tag, e.g. 0.25 -> 0p25."""
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p")


# Legacy L2/L3 state-dependent functions — kept for completeness; Tier 2 uses CIR vol instead.
def sigma_state(z: torch.Tensor, p: Phase2Params) -> torch.Tensor:
    """State-dependent volatility: sigma(z) = sigma_min + delta_sigma * tanh(beta * (z-mu)^2)."""
    return p.sigma_min + p.delta_sigma * torch.tanh(p.beta * (z - p.mu) ** 2)


def sigma_state_prime(z: torch.Tensor, p: Phase2Params) -> torch.Tensor:
    """Derivative d/dz sigma(z) = delta_sigma * 2*beta*(z-mu) * sech^2(beta*(z-mu)^2)."""
    u = z - p.mu
    th = torch.tanh(p.beta * u * u)
    return p.delta_sigma * 2.0 * p.beta * u * (1.0 - th * th)


def kappa_state(z: torch.Tensor, p: Phase2Params) -> torch.Tensor:
    """State-dependent mean-reversion: kappa(z) = kappa0 + delta_kappa*(1-exp(-gamma_k*(z-mu)^2))."""
    return p.kappa0 + p.delta_kappa * (1.0 - torch.exp(-p.gamma_k * (z - p.mu) ** 2))


def kappa_state_prime(z: torch.Tensor, p: Phase2Params) -> torch.Tensor:
    """Derivative d/dz kappa(z) = delta_kappa * 2*gamma_k*(z-mu) * exp(-gamma_k*(z-mu)^2)."""
    u = z - p.mu
    return p.delta_kappa * 2.0 * p.gamma_k * u * torch.exp(-p.gamma_k * u * u)


def sigma_bounds(p: Phase2Params) -> tuple[float, float]:
    """Return uniform lower/upper bounds for sigma(z).

    tanh(beta*(z-mu)^2) in [0, 1], so sigma in [sigma_min, sigma_min + delta_sigma].
    """
    return p.sigma_min, p.sigma_min + p.delta_sigma


def build_phase2_params(config: dict, level: str, H: float) -> Phase2Params:
    """Build parameter object from config, comparison level, and Hurst exponent.

    Levels:
        L1: constant coefficients (delta_sigma=0, delta_kappa=0)
        L2: fixed steepness (beta_ref, gamma_ref from config)
        L3: variance-matched steepness (beta(H), gamma(H) via phi(H))
    """
    from src.variance_matching import beta_matched, beta_ref_from_k, gamma_matched, gamma_ref_from_k, v_bar_from_H

    p2 = config["phase2"]
    sp = p2["spread_params"]

    sigma_min = float(sp["sigma_min"])
    kappa0 = float(sp["kappa0"])
    mu = float(sp["mu"])
    delta_sigma_cfg = float(sp["delta_sigma"])
    delta_kappa_cfg = float(sp["delta_kappa"])
    k_sigma = float(sp["k_sigma"])
    k_kappa = float(sp["k_kappa"])

    level = level.strip().upper()
    if level not in {"L1", "L2", "L3"}:
        raise ValueError(f"Unknown level '{level}'. Must be L1, L2, or L3.")

    if level == "L1":
        # Constant coefficients — no state dependence
        beta_val = 1.0   # placeholder (unused when delta_sigma=0)
        gamma_val = 1.0   # placeholder (unused when delta_kappa=0)
        d_sigma = 0.0
        d_kappa = 0.0
    else:
        # Compute reference steepness from activation half-widths
        b_ref = beta_ref_from_k(k_sigma, sigma_min, kappa0)
        g_ref = gamma_ref_from_k(k_kappa, sigma_min, kappa0)

        if level == "L2":
            # Fixed steepness — same beta_ref, gamma_ref for all H
            beta_val = b_ref
            gamma_val = g_ref
        else:  # L3
            # Variance-matched: steepness scaled by phi(H)
            beta_val = beta_matched(H, b_ref, kappa0)
            gamma_val = gamma_matched(H, g_ref, kappa0)
        d_sigma = delta_sigma_cfg
        d_kappa = delta_kappa_cfg

    return Phase2Params(
        sigma_min=sigma_min,
        delta_sigma=d_sigma,
        beta=beta_val,
        kappa0=kappa0,
        delta_kappa=d_kappa,
        gamma_k=gamma_val,
        mu=mu,
        T=float(config["T"]),
        K=int(config["K"]),
        alpha=float(config["alpha"]),
        phi=float(config["phi"]),
        eta=float(config["eta"]),
        c=float(config.get("c", 0.0)),
        v_bar=v_bar_from_H(
            H, kappa0=kappa0, sigma_min=sigma_min,
            eta=float(config.get("v_bar_eta", 0.001)),
            phi=float(config["phi"]),
        ),
        Q0=float(config["Q_0"]),
    )


def build_tier2_params(config: dict, level: str, H: float) -> Phase2Params:
    """Build Phase2Params for Tier 2 (ESTAR kappa from tier2 config, CIR drives vol).

    v_bar is computed from H via v_bar_from_H, matching the Tier 1 behaviour
    in build_phase2_params. Previously this read the top-level config v_bar
    (= 5.0), which severely clamped the trading rate and inflated the
    apparent T2/T1 penalty in Chapter 8.
    """
    from src.variance_matching import v_bar_from_H

    t2 = config["tier2"]
    kappa0 = float(t2["kappa0"])
    delta_kappa = float(t2["delta_kappa"])
    gamma_k = float(t2["gamma"])
    mu = float(config["phase2"]["spread_params"]["mu"])
    sigma_min_cfg = float(config["phase2"]["spread_params"].get("sigma_min", 0.2))

    return Phase2Params(
        sigma_min=0.0,
        delta_sigma=0.0,
        beta=1.0,
        kappa0=kappa0,
        delta_kappa=delta_kappa,
        gamma_k=gamma_k,
        mu=mu,
        T=float(config["T"]),
        K=int(config["K"]),
        alpha=float(config["alpha"]),
        phi=float(config["phi"]),
        eta=float(config["eta"]),
        c=float(config.get("c", 0.0)),
        v_bar=v_bar_from_H(
            H, kappa0=kappa0, sigma_min=sigma_min_cfg,
            eta=float(config.get("v_bar_eta", 0.001)),
            phi=float(config["phi"]),
        ),
        Q0=float(config["Q_0"]),
    )


def dtype_from_name(name: str) -> np.dtype:
    """Convert dtype name string to numpy dtype."""
    if name.lower() == "float32":
        return np.dtype(np.float32)
    if name.lower() == "float64":
        return np.dtype(np.float64)
    raise ValueError(f"Unsupported feature_dtype '{name}'. Use float32 or float64.")


def dtype_tag(dtype: np.dtype) -> str:
    """Short tag for dtype in filenames."""
    return "fp32" if dtype == np.dtype(np.float32) else "fp64"


def simulate_spread_paths_exact(
    *,
    H: float,
    M: int,
    params: Phase2Params,
    seed: int,
    fbm_method: str = "davies-harte",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convolution recursion for constant-coefficient fOU. Returns (B_H, Z)."""
    if params.delta_sigma != 0.0 or params.delta_kappa != 0.0:
        raise ValueError(
            "Exact fOU requires constant coefficients (delta_sigma=0, delta_kappa=0). "
            f"Got delta_sigma={params.delta_sigma}, delta_kappa={params.delta_kappa}."
        )

    B_H = simulate_fbm(
        H=H,
        T=params.T,
        K=params.K,
        M=M,
        device=torch.device("cpu"),
        seed=seed,
        method=fbm_method,
    )
    dB = (B_H[:, 1:] - B_H[:, :-1]).to(torch.float64)  # [M, K]
    dt = params.T / params.K
    decay = math.exp(-params.kappa0 * dt)

    S = torch.zeros(M, dtype=torch.float64)
    Z = torch.zeros((M, params.K + 1), dtype=torch.float64)
    Z[:, 0] = params.mu

    for k in range(params.K):
        S = decay * S + dB[:, k]
        Z[:, k + 1] = params.mu + params.sigma_min * S

    B_H32 = B_H.to(torch.float32)
    Z32 = Z.to(torch.float32)
    if not torch.isfinite(B_H32).all():
        raise FloatingPointError("Non-finite values detected in simulated B_H paths.")
    if not torch.isfinite(Z32).all():
        raise FloatingPointError("Non-finite values detected in simulated Z paths.")
    return B_H32, Z32


def simulate_spread_paths(
    *,
    H: float,
    M: int,
    params: Phase2Params,
    integrator: str,
    seed: int,
    fbm_method: str = "davies-harte",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate (B^H, Z) via exact/euler/milstein. Returns float32 [M, K+1] each."""
    integrator = integrator.strip().lower()
    if integrator not in {"euler", "milstein", "exact"}:
        raise ValueError(f"integrator must be 'euler', 'milstein', or 'exact', got '{integrator}'")

    if integrator == "exact":
        return simulate_spread_paths_exact(
            H=H, M=M, params=params, seed=seed, fbm_method=fbm_method,
        )

    B_H = simulate_fbm(
        H=H,
        T=params.T,
        K=params.K,
        M=M,
        device=torch.device("cpu"),
        seed=seed,
        method=fbm_method,
    )
    dB = (B_H[:, 1:] - B_H[:, :-1]).to(torch.float64)  # [M, K]
    dt = params.T / params.K

    Z = torch.zeros((M, params.K + 1), dtype=torch.float64)
    Z[:, 0] = params.mu

    for k in range(params.K):
        z_k = Z[:, k]
        sig_k = sigma_state(z_k, params)
        kap_k = kappa_state(z_k, params)
        drift = -kap_k * (z_k - params.mu) * dt
        diff = sig_k * dB[:, k]
        if integrator == "milstein":
            b2 = 0.5 * (dB[:, k] * dB[:, k])
            sigp_k = sigma_state_prime(z_k, params)
            corr = sigp_k * sig_k * b2
        else:
            corr = 0.0
        Z[:, k + 1] = z_k + drift + diff + corr

    B_H32 = B_H.to(torch.float32)
    Z32 = Z.to(torch.float32)
    if not torch.isfinite(B_H32).all():
        raise FloatingPointError("Non-finite values detected in simulated B_H paths.")
    if not torch.isfinite(Z32).all():
        raise FloatingPointError("Non-finite values detected in simulated Z paths.")
    return B_H32, Z32


def compute_logsig_pool(
    paths_aug: torch.Tensor,
    m_max: int,
    method: str = "O",
) -> torch.Tensor:
    """Prefix log-signatures via incremental logsigjoin (O(K) per path)."""
    M, K_plus_1, d = paths_aug.shape
    if d != 2:
        raise ValueError(f"Expected path dimension d=2, got d={d}")
    if m_max not in LOGSIG_DIMS:
        raise ValueError(f"Unsupported m_max={m_max}. Supported: {sorted(LOGSIG_DIMS)}")

    if not hasattr(iisignature, "logsigjoin"):
        return compute_logsignatures(paths_aug, m_max).to(dtype=torch.float32, device=torch.device("cpu"))

    paths_np = paths_aug.detach().cpu().numpy().astype(np.float64, copy=False)
    prep_method = "O" if method == "logsigjoin" else method
    s = iisignature.prepare(d, m_max, prep_method)
    dim = iisignature.logsiglength(d, m_max)
    logsigs = np.zeros((M, K_plus_1, dim), dtype=np.float64)
    ZZ = np.zeros((M, dim), dtype=np.float64)

    for k in range(K_plus_1 - 1):
        dX = paths_np[:, k + 1, :] - paths_np[:, k, :]
        ZZ = iisignature.logsigjoin(ZZ, dX, s).astype(np.float64, copy=False)
        logsigs[:, k + 1, :] = ZZ

    return torch.from_numpy(logsigs.astype(np.float32, copy=False))


def compute_windowed_logsig_pool(
    paths_aug: torch.Tensor,
    m_max: int,
    window_steps: int,
    method: str = "O",
) -> torch.Tensor:
    """Windowed log-signatures: LogSig(path)_{max(0,k-w),k} for each step k.

    Unlike prefix log-signatures (which grow from t=0), windowed log-signatures
    use a sliding window of *window_steps* steps, providing local temporal
    information at a specific time scale.

    For k < window_steps the window shrinks to [0, k] (identical to prefix).
    At k=0 the log-signature is zero (single-point path).

    Args:
        paths_aug: Time-augmented paths, shape (M, K+1, d) with d >= 2.
        m_max: Log-signature truncation level.
        window_steps: Window width in discrete steps.
        method: iisignature preparation method.

    Returns:
        Float32 tensor of shape (M, K+1, logsig_dim).
    """
    M, K_plus_1, d = paths_aug.shape
    K = K_plus_1 - 1
    if d < 2:
        raise ValueError(f"Expected path dimension d >= 2, got d={d}")
    if window_steps <= 0:
        raise ValueError(f"window_steps must be positive, got {window_steps}")
    if window_steps > K:
        print(f"[WARNING] window_steps={window_steps} > K={K}; all windows will be prefix-style")

    paths_np = paths_aug.detach().cpu().numpy().astype(np.float64, copy=False)
    prep_method = "O" if method == "logsigjoin" else method
    s = iisignature.prepare(d, m_max, prep_method)
    dim = iisignature.logsiglength(d, m_max)
    logsigs = np.zeros((M, K_plus_1, dim), dtype=np.float64)

    w = window_steps
    # Phase 1: k=1..min(w-1, K) — growing window from t=0
    for k in range(1, min(w, K_plus_1)):
        logsigs[:, k, :] = iisignature.logsig(paths_np[:, 0:k + 1, :], s)
    # Phase 2: k=w..K — sliding window of fixed width w
    for k in range(w, K_plus_1):
        logsigs[:, k, :] = iisignature.logsig(paths_np[:, k - w:k + 1, :], s)

    return torch.from_numpy(logsigs.astype(np.float32, copy=False))


def make_train_test_indices(M: int, train_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic train/test split indices."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0,1), got {train_frac}")
    rng = np.random.default_rng(seed)
    idx = np.arange(M, dtype=np.int64)
    rng.shuffle(idx)
    n_train = int(math.floor(train_frac * M))
    train_idx = np.sort(idx[:n_train])
    test_idx = np.sort(idx[n_train:])
    return train_idx, test_idx


def ensure_no_overlap(train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Raise ValueError if train/test indices overlap."""
    overlap = np.intersect1d(train_idx, test_idx)
    if overlap.size > 0:
        raise ValueError(f"train/test split overlap detected ({overlap.size} indices)")


def feature_dim_from_level(N: int) -> int:
    """Return expected logsig dimension for d=2."""
    if N not in LOGSIG_DIMS:
        raise ValueError(f"Unsupported N={N}. Supported: {sorted(LOGSIG_DIMS)}")
    return LOGSIG_DIMS[N]


def make_feature_dir(
    root: str,
    *,
    level: str,
    H: float,
    seed: int,
    integrator: str,
    run_id: str | None = None,
) -> str:
    """Build canonical directory path for precomputed features.

    If *run_id* is given the layout becomes:
        <root>/<run_id>/level_L1/H_0p5/seed_0/integrator_exact/
    Otherwise the legacy flat layout is used:
        <root>/level_L1/H_0p5/seed_0/integrator_exact/
    """
    parts = [root]
    if run_id:
        parts.append(run_id)
    parts += [
        f"level_{level}",
        f"H_{format_float_tag(H)}",
        f"seed_{seed}",
        f"integrator_{integrator}",
    ]
    return os.path.join(*parts)


def rollout_objective(
    *,
    Z: torch.Tensor,
    features: torch.Tensor,
    policy: torch.nn.Module,
    params: Phase2Params,
    save_paths: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Roll out dynamics and return per-path J = W_T - alpha*Q_T^2 - phi*int(Q^2)."""
    M, K_plus_1 = Z.shape

    dt = params.T / params.K
    Q = torch.full((M,), fill_value=params.Q0, dtype=torch.float64, device=Z.device)
    W = torch.zeros(M, dtype=torch.float64, device=Z.device)
    running_q2 = torch.zeros(M, dtype=torch.float64, device=Z.device)
    turnover = torch.zeros(M, dtype=torch.float64, device=Z.device)

    if save_paths:
        W_path = torch.zeros((M, K_plus_1), dtype=torch.float64, device=Z.device)
        Q_path = torch.zeros((M, K_plus_1), dtype=torch.float64, device=Z.device)
        Q_path[:, 0] = params.Q0

    for k in range(params.K):
        feat_k = features[:, k, :]
        raw_v = policy(feat_k)
        v_k = torch.clamp(raw_v, -params.v_bar, params.v_bar)
        dZ_k = Z[:, k + 1] - Z[:, k]

        running_q2 = running_q2 + Q * Q * dt
        turnover = turnover + torch.abs(v_k) * dt
        W = W + Q * dZ_k - params.eta * v_k * v_k * dt - params.c * torch.abs(v_k) * dt
        Q = Q + v_k * dt

        if save_paths:
            W_path[:, k + 1] = W
            Q_path[:, k + 1] = Q

    J_path = W - params.alpha * (Q * Q) - params.phi * running_q2
    if not torch.isfinite(J_path).all():
        raise FloatingPointError("Non-finite objective values detected during rollout.")
    aux = {"W_T": W, "Q_T": Q, "turnover": turnover}
    if save_paths:
        aux["W_path"] = W_path
        aux["Q_path"] = Q_path
    return J_path, aux


def rollout_recurrent(
    *,
    Z: torch.Tensor,
    policy: torch.nn.Module,
    params: Phase2Params,
    save_paths: bool = False,
    Q0: torch.Tensor | None = None,
    checkpoint_every: int = 50,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Roll out dynamics for a recurrent policy (e.g. LSTM).

    The policy receives (z_k, t_k) at each step and maintains internal
    hidden state.  No precomputed features are needed.

    Same objective as rollout_objective:
        J = W_T - alpha * Q_T^2 - phi * integral(Q^2 dt)

    Gradient checkpointing: to reduce the O(K) autograd memory to
    O(K / checkpoint_every), we detach the LSTM hidden state every
    ``checkpoint_every`` steps and recompute the forward pass for
    those segments during backward.  This trades ~20% extra compute
    for ~10x memory reduction (e.g. 6 GB -> 0.6 GB at K=500,
    checkpoint_every=50).  Set checkpoint_every=0 to disable.
    """
    M, K_plus_1 = Z.shape
    dt = params.T / params.K

    if Q0 is not None:
        Q = Q0.clone().to(dtype=torch.float64, device=Z.device)
    else:
        Q = torch.full((M,), fill_value=params.Q0, dtype=torch.float64, device=Z.device)
    W = torch.zeros(M, dtype=torch.float64, device=Z.device)
    running_q2 = torch.zeros(M, dtype=torch.float64, device=Z.device)
    turnover = torch.zeros(M, dtype=torch.float64, device=Z.device)

    if save_paths:
        W_path = torch.zeros((M, K_plus_1), dtype=torch.float64, device=Z.device)
        Q_path = torch.zeros((M, K_plus_1), dtype=torch.float64, device=Z.device)
        Q_path[:, 0] = Q

    policy.reset(M, device=Z.device)
    use_checkpointing = checkpoint_every > 0 and not save_paths

    def _segment_forward(seg_start: int, seg_end: int, Q_in, W_in, rq2_in, to_in):
        """Forward pass for one segment of the rollout."""
        Q_s, W_s, rq2_s, to_s = Q_in, W_in, rq2_in, to_in
        for k in range(seg_start, seg_end):
            t_k = torch.full((M, 1), k * dt, dtype=torch.float64, device=Z.device)
            x_k = torch.cat([Z[:, k:k+1], t_k], dim=1)
            raw_v = policy(x_k)
            v_k = torch.clamp(raw_v, -params.v_bar, params.v_bar)
            dZ_k = Z[:, k + 1] - Z[:, k]
            rq2_s = rq2_s + Q_s * Q_s * dt
            to_s = to_s + torch.abs(v_k) * dt
            W_s = W_s + Q_s * dZ_k - params.eta * v_k * v_k * dt - params.c * torch.abs(v_k) * dt
            Q_s = Q_s + v_k * dt
        return Q_s, W_s, rq2_s, to_s

    if use_checkpointing:
        from torch.utils.checkpoint import checkpoint as torch_checkpoint
        for seg_start in range(0, params.K, checkpoint_every):
            seg_end = min(seg_start + checkpoint_every, params.K)
            # Detach hidden state at segment boundary to bound the graph
            if seg_start > 0:
                policy._h = policy._h.detach()
                policy._c = policy._c.detach()
            Q, W, running_q2, turnover = torch_checkpoint(
                _segment_forward, seg_start, seg_end,
                Q, W, running_q2, turnover,
                use_reentrant=False,
            )
    else:
        for k in range(params.K):
            t_k = torch.full((M, 1), k * dt, dtype=torch.float64, device=Z.device)
            x_k = torch.cat([Z[:, k:k+1], t_k], dim=1)
            raw_v = policy(x_k)
            v_k = torch.clamp(raw_v, -params.v_bar, params.v_bar)
            dZ_k = Z[:, k + 1] - Z[:, k]

            running_q2 = running_q2 + Q * Q * dt
            turnover = turnover + torch.abs(v_k) * dt
            W = W + Q * dZ_k - params.eta * v_k * v_k * dt - params.c * torch.abs(v_k) * dt
            Q = Q + v_k * dt

            if save_paths:
                W_path[:, k + 1] = W
                Q_path[:, k + 1] = Q

    J_path = W - params.alpha * (Q * Q) - params.phi * running_q2
    if not torch.isfinite(J_path).all():
        raise FloatingPointError("Non-finite objective values detected during recurrent rollout.")
    aux = {"W_T": W, "Q_T": Q, "turnover": turnover}
    if save_paths:
        aux["W_path"] = W_path
        aux["Q_path"] = Q_path
    return J_path, aux


def rollout_baseline_rule(
    *,
    Z: np.ndarray,
    params: Phase2Params,
    control_rule: Callable[[int, np.ndarray, np.ndarray], np.ndarray],
    save_paths: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Roll out baseline policy with rule v_k = f(k, Z_k, Q_k), vectorized over paths."""
    if Z.ndim != 2 or Z.shape[1] != params.K + 1:
        raise ValueError(f"Expected Z shape [M,{params.K + 1}], got {Z.shape}")

    M = Z.shape[0]
    dt = params.T / params.K
    Q = np.full(M, params.Q0, dtype=np.float64)
    W = np.zeros(M, dtype=np.float64)
    running_q2 = np.zeros(M, dtype=np.float64)
    turnover = np.zeros(M, dtype=np.float64)

    if save_paths:
        W_path = np.zeros((M, params.K + 1), dtype=np.float64)
        Q_path = np.zeros((M, params.K + 1), dtype=np.float64)
        Q_path[:, 0] = params.Q0

    for k in range(params.K):
        v_k = control_rule(k, Z[:, k], Q)
        v_k = np.clip(v_k, -params.v_bar, params.v_bar)
        dZ_k = Z[:, k + 1] - Z[:, k]
        running_q2 += Q * Q * dt
        turnover += np.abs(v_k) * dt
        W += Q * dZ_k - params.eta * v_k * v_k * dt - params.c * np.abs(v_k) * dt
        Q += v_k * dt

        if save_paths:
            W_path[:, k + 1] = W
            Q_path[:, k + 1] = Q

    J = W - params.alpha * (Q * Q) - params.phi * running_q2
    aux = {"W_T": W, "Q_T": Q, "turnover": turnover}
    if save_paths:
        aux["W_path"] = W_path
        aux["Q_path"] = Q_path
    return J, aux


def save_npy(path: str, arr: np.ndarray) -> None:
    """Save array to .npy ensuring parent directory exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


def build_time_augmented_path(paths: torch.Tensor, T: float, K: int) -> torch.Tensor:
    """Build (t, X_t) augmented path for logsignature computation."""
    return time_augment(paths, T, K)


# ---------------------------------------------------------------------------
# Tier 2: CIR stochastic volatility + ESTAR mean-reversion
# ---------------------------------------------------------------------------

def build_cir_params(config: dict) -> CIRParams:
    """Parse CIR parameters from the tier2 config section."""
    t2 = config["tier2"]
    return CIRParams(
        alpha_cir=float(t2["alpha_cir"]),
        theta=float(t2["theta"]),
        xi=float(t2["xi"]),
        V0=float(t2["V0"]),
    )


def simulate_cir_exact(
    M: int,
    K: int,
    T: float,
    cir_params: CIRParams,
    seed: int,
) -> torch.Tensor:
    """Exact CIR via non-central chi-squared.  Returns float64 [M, K+1]."""
    dt = T / K
    alpha = cir_params.alpha_cir
    theta = cir_params.theta
    xi = cir_params.xi
    V0 = cir_params.V0

    if xi > 0:
        feller_lhs = 2.0 * alpha * theta
        feller_rhs = xi * xi
        if feller_lhs <= feller_rhs:
            # Clamp xi to satisfy Feller rather than hard-failing.
            # This occurs at extreme grid points (very low theta from
            # calm-market IS calibrations + LHS margin overshoot).
            xi_max = np.sqrt(feller_lhs * 0.95)
            xi = max(xi_max, 1e-6)
            print(f"INFO: Feller condition violated, clamping xi: "
                  f"{cir_params.xi:.4f} -> {xi:.6f} "
                  f"(2at={feller_lhs:.6f}, xi2={xi*xi:.6f})")

    rng = np.random.default_rng(seed)
    V = np.zeros((M, K + 1), dtype=np.float64)
    V[:, 0] = V0

    exp_adt = math.exp(-alpha * dt)
    if xi > 0:
        c_bar = xi * xi * (1.0 - exp_adt) / (4.0 * alpha)
        d_free = 4.0 * alpha * theta / (xi * xi)
    else:
        c_bar = 0.0
        d_free = 0.0

    for k in range(K):
        v_k = V[:, k]
        if xi > 0:
            lam = v_k * exp_adt / c_bar
            V[:, k + 1] = c_bar * rng.noncentral_chisquare(d_free, lam)
        else:
            V[:, k + 1] = theta + (v_k - theta) * exp_adt

    return torch.from_numpy(V)


def simulate_tier2_spread_paths(
    *,
    H: float,
    M: int,
    params: Phase2Params,
    cir_params: CIRParams,
    seed: int,
    seed_cir_offset: int = 10000,
    fbm_method: str = "davies-harte",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tier 2: dZ = -kappa(Z)(Z-mu)dt + sqrt(V)dB^H.

    Returns (B_H, Z, V) as float32 [M, K+1].  Euler integrator
    (Milstein correction vanishes: dsigma/dz = 0).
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

    V = simulate_cir_exact(M, params.K, params.T, cir_params, seed=seed + seed_cir_offset)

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
        raise FloatingPointError("Non-finite values in Tier 2 Z paths.")
    if not torch.isfinite(V32).all():
        raise FloatingPointError("Non-finite values in CIR V paths.")
    return B_H32, Z32, V32


def build_time_augmented_path_3d(
    Z: torch.Tensor,
    V: torch.Tensor,
    T: float,
    K: int,
) -> torch.Tensor:
    """(t, Z_t, V_t) augmented path [M, K+1, 3] for oracle log-signatures."""
    M = Z.shape[0]
    device = Z.device
    times = torch.linspace(0, T, K + 1, device=device).unsqueeze(0).expand(M, -1)
    return torch.stack([times, Z, V], dim=-1)


def compute_logsig_pool_nd(
    paths_aug: torch.Tensor,
    m_max: int,
    method: str = "O",
) -> torch.Tensor:
    """Prefix log-signatures for d-dimensional paths (d >= 2) via logsigjoin."""
    M, K_plus_1, d = paths_aug.shape
    if d < 2:
        raise ValueError(f"Path dimension must be >= 2, got d={d}")

    if not hasattr(iisignature, "logsigjoin"):
        return compute_logsignatures(paths_aug, m_max).to(
            dtype=torch.float32, device=torch.device("cpu"),
        )

    paths_np = paths_aug.detach().cpu().numpy().astype(np.float64, copy=False)
    prep_method = "O" if method == "logsigjoin" else method
    s = iisignature.prepare(d, m_max, prep_method)
    dim = iisignature.logsiglength(d, m_max)
    logsigs = np.zeros((M, K_plus_1, dim), dtype=np.float64)
    ZZ = np.zeros((M, dim), dtype=np.float64)

    for k in range(K_plus_1 - 1):
        dX = paths_np[:, k + 1, :] - paths_np[:, k, :]
        ZZ = iisignature.logsigjoin(ZZ, dX, s).astype(np.float64, copy=False)
        logsigs[:, k + 1, :] = ZZ

    return torch.from_numpy(logsigs.astype(np.float32, copy=False))
