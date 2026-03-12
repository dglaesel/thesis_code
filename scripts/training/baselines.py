"""Baseline strategy rollouts (no-trade, buy-hold, OU-linear, z-score).

Extracted from phase2_train.py / historical_bank_train_qmax.py.
Both files had identical copies of these functions.
"""

from __future__ import annotations

import numpy as np

from src.phase2_core import rollout_baseline_rule


def baseline_no_trade(Z: np.ndarray, params) -> dict[str, float]:
    def rule(_k, _z, q):
        return np.zeros_like(q)

    j, aux = rollout_baseline_rule(Z=Z, params=params, control_rule=rule)
    return {
        "J": float(np.mean(j)),
        "E_WT": float(np.mean(aux["W_T"])),
        "E_QT2": float(np.mean(aux["Q_T"] ** 2)),
        "turnover": float(np.mean(aux["turnover"])),
    }


def baseline_buyhold(Z: np.ndarray, params, q_target: float) -> dict[str, float]:
    dt = params.T / params.K

    def rule(_k, _z, q):
        return (q_target - q) / dt

    j, aux = rollout_baseline_rule(Z=Z, params=params, control_rule=rule)
    return {
        "J": float(np.mean(j)),
        "E_WT": float(np.mean(aux["W_T"])),
        "E_QT2": float(np.mean(aux["Q_T"] ** 2)),
        "turnover": float(np.mean(aux["turnover"])),
    }


def tune_ou_linear_baseline(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    params,
    cz_grid: list[float],
    cq_grid: list[float],
) -> dict:
    best = {"cz": None, "cq": None, "J_train": -np.inf}
    for cz in cz_grid:
        for cq in cq_grid:
            def rule(_k, z_k, q, _cz=cz, _cq=cq):
                return -_cz * (z_k - params.mu) - _cq * q

            j_train, _ = rollout_baseline_rule(Z=Z_train, params=params, control_rule=rule)
            val = float(np.mean(j_train))
            if val > best["J_train"]:
                best.update({"cz": float(cz), "cq": float(cq), "J_train": val})

    cz = best["cz"]
    cq = best["cq"]

    def best_rule(_k, z_k, q):
        return -cz * (z_k - params.mu) - cq * q

    j_test, aux = rollout_baseline_rule(Z=Z_test, params=params, control_rule=best_rule)
    best.update({
        "J_test": float(np.mean(j_test)),
        "E_WT": float(np.mean(aux["W_T"])),
        "E_QT2": float(np.mean(aux["Q_T"] ** 2)),
        "turnover": float(np.mean(aux["turnover"])),
    })
    return best


def zscore_rollout(
    Z: np.ndarray,
    params,
    *,
    z_mean: float,
    z_std: float,
    entry: float,
    exit_: float,
    q_target: float,
    save_paths: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if z_std <= 0:
        raise ValueError("z_std must be positive for z-score baseline.")
    M = Z.shape[0]
    K_plus_1 = params.K + 1
    dt = params.T / params.K
    Q = np.full(M, params.Q0, dtype=np.float64)
    W = np.zeros(M, dtype=np.float64)
    running_q2 = np.zeros(M, dtype=np.float64)
    turnover = np.zeros(M, dtype=np.float64)
    target = np.zeros(M, dtype=np.float64)

    if save_paths:
        W_path = np.zeros((M, K_plus_1), dtype=np.float64)
        Q_path = np.zeros((M, K_plus_1), dtype=np.float64)
        Q_path[:, 0] = params.Q0

    for k in range(params.K):
        z_k = Z[:, k]
        score = (z_k - z_mean) / z_std
        enter = np.abs(score) >= entry
        leave = np.abs(score) <= exit_

        target[leave] = 0.0
        target[enter] = -np.sign(score[enter]) * q_target

        v = np.clip((target - Q) / dt, -params.v_bar, params.v_bar)
        dZ = Z[:, k + 1] - Z[:, k]
        running_q2 += Q * Q * dt
        turnover += np.abs(v) * dt
        W += Q * dZ - params.eta * v * v * dt - params.c * np.abs(v) * dt
        Q += v * dt

        if save_paths:
            W_path[:, k + 1] = W
            Q_path[:, k + 1] = Q

    J = W - params.alpha * (Q * Q) - params.phi * running_q2
    aux = {"W_T": W, "Q_T": Q, "turnover": turnover}
    if save_paths:
        aux["W_path"] = W_path
        aux["Q_path"] = Q_path
    return J, aux


def tune_zscore_baseline(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    params,
    *,
    entry_grid: list[float],
    exit_grid: list[float],
    q_target: float,
) -> dict:
    z_mean = float(np.mean(Z_train))
    z_std = float(np.std(Z_train) + 1e-8)
    best = {"entry": None, "exit": None, "J_train": -np.inf}

    for entry in entry_grid:
        for exit_ in exit_grid:
            if exit_ >= entry:
                continue
            j_train, _ = zscore_rollout(
                Z_train, params,
                z_mean=z_mean, z_std=z_std,
                entry=float(entry), exit_=float(exit_),
                q_target=q_target,
            )
            val = float(np.mean(j_train))
            if val > best["J_train"]:
                best.update({"entry": float(entry), "exit": float(exit_), "J_train": val})

    if best["entry"] is None or best["exit"] is None:
        raise RuntimeError("No valid z-score baseline configuration found.")

    j_test, aux = zscore_rollout(
        Z_test, params,
        z_mean=z_mean, z_std=z_std,
        entry=best["entry"], exit_=best["exit"],
        q_target=q_target,
    )
    best.update({
        "J_test": float(np.mean(j_test)),
        "E_WT": float(np.mean(aux["W_T"])),
        "E_QT2": float(np.mean(aux["Q_T"] ** 2)),
        "turnover": float(np.mean(aux["turnover"])),
        "z_mean": z_mean,
        "z_std": z_std,
    })
    return best
