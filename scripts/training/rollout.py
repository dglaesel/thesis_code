"""Q-max constrained rollout functions.

Extracted from historical_bank_train_qmax.py.  The unconstrained
rollout_objective and rollout_recurrent live in src/phase2_core.py.
"""

from __future__ import annotations

import torch

from src.phase2_core import Phase2Params


def rollout_qmax(
    *,
    Z: torch.Tensor,
    features: torch.Tensor,
    policy: torch.nn.Module,
    params: Phase2Params,
    q_max: float,
    Q0: torch.Tensor | None = None,
    save_paths: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Roll out dynamics with hard position clamp at |Q| <= q_max.

    Instead of clamping Q after the update (which kills gradients at the
    boundary), we constrain v so that |Q + v*dt| <= q_max:
        v_lo = max(-v_bar, (-q_max - Q) / dt)
        v_hi = min( v_bar, ( q_max - Q) / dt)
    This keeps the clamp differentiable w.r.t. policy parameters.

    Args:
        Q0: Optional per-path initial inventory tensor of shape (M,).
            If None, uses params.Q0 for all paths.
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

    for k in range(params.K):
        feat_k = features[:, k, :]
        raw_v = policy(feat_k)

        # Hard Q clamp: constrain v so |Q + v*dt| <= q_max
        v_lo = (-q_max - Q) / dt
        v_hi = (q_max - Q) / dt
        v_lo = torch.clamp(v_lo, min=-params.v_bar)
        v_hi = torch.clamp(v_hi, max=params.v_bar)
        v_k = torch.clamp(raw_v, v_lo, v_hi)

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


def rollout_qmax_recurrent(
    *,
    Z: torch.Tensor,
    policy: torch.nn.Module,
    params: Phase2Params,
    q_max: float,
    Q0: torch.Tensor | None = None,
    save_paths: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Q-max constrained rollout for recurrent policies (e.g. LSTM).

    Same differentiable Q-clamp as :func:`rollout_qmax`, but the policy
    receives ``(z_k, Q_k)`` at each step instead of precomputed features.

    Args:
        Q0: Optional per-path initial inventory tensor of shape (M,).
            If None, uses params.Q0 for all paths.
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

    for k in range(params.K):
        x_k = torch.stack([Z[:, k], Q], dim=1)  # (M, 2)
        raw_v = policy(x_k)

        # Hard Q clamp: constrain v so |Q + v*dt| <= q_max
        v_lo = (-q_max - Q) / dt
        v_hi = (q_max - Q) / dt
        v_lo = torch.clamp(v_lo, min=-params.v_bar)
        v_hi = torch.clamp(v_hi, max=params.v_bar)
        v_k = torch.clamp(raw_v, v_lo, v_hi)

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
        raise FloatingPointError("Non-finite objective values during recurrent rollout.")
    aux = {"W_T": W, "Q_T": Q, "turnover": turnover}
    if save_paths:
        aux["W_path"] = W_path
        aux["Q_path"] = Q_path
    return J_path, aux
