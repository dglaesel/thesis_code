"""Walk-forward evaluation v2 — asset-agnostic, K-from-config, episodic + carry-forward.

Rewrite of `evaluator.py` that fixes the K_EVAL=500 hardcode (now read from
the training config) and adds a proper Strategy/PolicyBank OOP split so that
LSTM and Visa/Mastercard equities can plug in without touching the rollout
core.

Key differences from `evaluator.py`:

* `K_EVAL` and `T_EVAL` are read from the YAML training config (`K`, `T`
  fields). With petroleum's April config (K=70, T=1.0), episodes are
  ~10 trading days instead of the stale ~71-day windows.
* Strategies are first-class objects (NoTradeStrategy, OULinearStrategy,
  ZScoreStrategy, BuyHoldStrategy, SignaturePolicyStrategy, LSTMPolicyStrategy).
  Adding a new baseline = adding a new Strategy subclass.
* PolicyBank is an ABC with SignaturePolicyBank (existing bank_loader) and
  LSTMPolicyBank (stub — raises NotImplementedError until LSTM petroleum
  training is implemented).
* EpisodicEvaluator applies the training alpha at the end of EVERY episode
  (matches training conditions exactly).
* CarryForwardEvaluator applies the training alpha ONLY at the final episode
  end (raw cumulative PnL in between).
* Both evaluators report W and J for every strategy, every episode.
* Both produce per-episode rows (carry-forward also gets episode statistics,
  not just aggregate totals).

This module does NOT modify anything in `src/` or in the existing
`evaluator.py`. It's a parallel implementation for the April training run
and onwards; old scripts continue to work unchanged.
"""

from __future__ import annotations

import abc
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.phase2_core import LOGSIG_DIMS
from src.risk_overlay import get_overlay

from scripts.training.bank_loader import load_all_bank_policies
from scripts.training.config import AssetConfig, EvalConfig
from scripts.training.features import assemble_features, compute_real_features
from scripts.training.grid_matching import (
    build_grid_matrix,
    find_closest_grid_point,
    find_most_recent_cal,
    standardise_matrix,
)
from scripts.training.metrics import lo_corrected_sharpe


# ---------------------------------------------------------------------------
# Dynamics (loaded from training YAML)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DynamicsConfig:
    """Dynamics + cost parameters read from the training YAML.

    These are the values the policy was TRAINED with. They drive the
    rollout step, the reward computation (J = W - alpha Q_T^2 - phi running_q2),
    and the baseline rollouts so all strategies use the same cost model.
    """
    T: float          # horizon (same units as training, usually 1.0)
    K: int            # bars per episode (petroleum: 70, equities: 260, ...)
    alpha: float      # terminal penalty coefficient
    phi: float        # running inventory cost
    eta: float        # quadratic execution cost
    c: float          # proportional execution cost
    v_bar: float      # max trading rate
    q_max: float | None  # hard position clamp, None = no clamp

    @classmethod
    def from_yaml(cls, config_path: str) -> "DynamicsConfig":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cls(
            T=float(cfg["T"]),
            K=int(cfg["K"]),
            alpha=float(cfg["alpha"]),
            phi=float(cfg["phi"]),
            eta=float(cfg.get("eta", 0.0)),
            c=float(cfg.get("c", 0.00015)),
            v_bar=float(cfg["v_bar"]),
            q_max=float(cfg["q_max"]) if "q_max" in cfg else None,
        )

    @property
    def dt(self) -> float:
        return self.T / self.K


# ---------------------------------------------------------------------------
# PolicyBank abstraction
# ---------------------------------------------------------------------------

class PolicyBank(abc.ABC):
    """Abstract policy bank. Subclasses load architecture-specific policies."""

    def __init__(self, name: str):
        self.name = name
        self._bank: dict[int, dict] = {}
        self._loaded = False

    @abc.abstractmethod
    def load_all(
        self,
        runs_root: str,
        features_root: str,
        grid_points: list[dict],
        seeds: list[int],
        N: int,
        hidden: int,
        windows: list[int],
        run_id_prefix: str,
        feature_id_prefix: str,
    ) -> None:
        """Populate self._bank keyed by gp_idx."""

    def get(self, gp_idx: int) -> dict | None:
        return self._bank.get(gp_idx)

    def __len__(self) -> int:
        return len(self._bank)

    def is_available(self) -> bool:
        return self._loaded and len(self._bank) > 0

    def grid_ids(self) -> list[int]:
        return sorted(self._bank.keys())


class SignaturePolicyBank(PolicyBank):
    """Signature policies trained per grid point (arch_adnn or arch_alin)."""

    def __init__(self, arch: str = "adnn"):
        super().__init__(name=f"signature_{arch}")
        self.arch = arch

    def load_all(
        self,
        runs_root: str,
        features_root: str,
        grid_points: list[dict],
        seeds: list[int],
        N: int,
        hidden: int,
        windows: list[int],
        run_id_prefix: str,
        feature_id_prefix: str,
    ) -> None:
        bank = load_all_bank_policies(
            runs_root, features_root, grid_points, seeds,
            N=N, arch=self.arch, hidden=hidden, windows=sorted(windows),
            run_id_prefix=run_id_prefix,
            feature_id_prefix=feature_id_prefix,
        )
        self._bank = bank
        self._loaded = True


class LSTMPolicyBank(PolicyBank):
    """LSTM policies trained per grid point (arch_alstm).

    STUB: LSTM per-grid-point training for petroleum historical data does
    not yet exist. When it does, this class will load `arch_alstm/policy.pt`
    files with the same directory structure as signature policies and
    wrap each in a `LSTMPolicy` instance.

    Until then, `load_all` raises NotImplementedError and callers should
    check `.is_available()` before attempting rollout.
    """

    def __init__(self):
        super().__init__(name="lstm")

    def load_all(
        self,
        runs_root: str,
        features_root: str,
        grid_points: list[dict],
        seeds: list[int],
        N: int,
        hidden: int,
        windows: list[int],
        run_id_prefix: str,
        feature_id_prefix: str,
    ) -> None:
        raise NotImplementedError(
            "LSTMPolicyBank not yet implemented. Train a petroleum-specific "
            "LSTM bank (150 tasks matching the signature bank layout) and then "
            "extend this method to load arch_alstm/policy.pt from each "
            "run dir. For now, set --lstm-bank=skip to run without LSTM."
        )


# ---------------------------------------------------------------------------
# Strategy abstraction
# ---------------------------------------------------------------------------

@dataclass
class RolloutResult:
    """Per-episode rollout output for one strategy."""
    W_T: float          # terminal wealth (after all trading costs)
    Q_T: float          # terminal inventory
    running_q2: float   # accumulator of int(Q^2) dt within this episode
    J: float            # W - alpha * Q_T^2 - phi * running_q2 (with eval's alpha)
    trades: int         # number of non-zero trading steps
    extra: dict         # strategy-specific diagnostics


@dataclass
class RolloutContext:
    """Per-episode immutable inputs passed to every strategy."""
    z_np: np.ndarray                    # (1, K+1) spread window
    dates_window: np.ndarray            # (K,) date strings per bar
    bar_start_global: int               # index into spread_full
    spread_full: np.ndarray             # full OOS spread vector
    cal_by_date: dict[str, dict]        # calibration lookup by date
    all_dates_sorted: list[str]         # for find_most_recent_cal
    overlay: Any                        # overlay instance
    dynamics: DynamicsConfig            # T, K, alpha, phi, eta, c, v_bar, q_max
    alpha_terminal: float               # OVERRIDE: alpha used for this rollout's J


class Strategy(abc.ABC):
    """Abstract strategy. Implements rollout(ctx, Q_init, W_init, running_q2_init)."""

    name: str

    @abc.abstractmethod
    def rollout(
        self,
        ctx: RolloutContext,
        Q_init: float = 0.0,
        W_init: float = 0.0,
        running_q2_init: float = 0.0,
        state: dict | None = None,
    ) -> RolloutResult:
        """Roll out one episode. `state` carries strategy-specific memory
        across episodes in carry-forward mode (e.g. z_mean/z_std for zscore).
        """

    # Utility — apply q_max clamp to a proposed action
    @staticmethod
    def _clamp_action(v_k: float, Q: float, effective_v_bar: float,
                      dt: float, q_max: float | None) -> float:
        v_k = max(-effective_v_bar, min(effective_v_bar, v_k))
        if q_max is not None and v_k != 0.0:
            v_lo = max((-q_max - Q) / dt, -effective_v_bar)
            v_hi = min((q_max - Q) / dt, effective_v_bar)
            v_k = max(v_lo, min(v_hi, v_k))
        return v_k

    @staticmethod
    def _step_wealth(W: float, Q: float, v_k: float, dZ: float,
                     eta: float, c: float, dt: float) -> tuple[float, float, float]:
        """Return (W_new, Q_new, pnl_bar_minus_cost)."""
        pnl_bar = Q * dZ
        cost_bar = eta * v_k * v_k * dt + c * abs(v_k) * dt
        W_new = W + pnl_bar - cost_bar
        Q_new = Q + v_k * dt
        return W_new, Q_new, pnl_bar - cost_bar

    @staticmethod
    def _compute_J(W: float, Q_T: float, running_q2: float,
                   alpha: float, phi: float) -> float:
        return W - alpha * (Q_T * Q_T) - phi * running_q2


# ---------------------------------------------------------------------------
# Classical baseline strategies
# ---------------------------------------------------------------------------

class NoTradeStrategy(Strategy):
    """Do nothing. v=0 every step. W accumulates Q * dZ only."""
    name = "no_trade"

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt
        Q, W, running_q2 = Q_init, W_init, running_q2_init
        for k in range(K):
            dZ = ctx.z_np[0, k + 1] - ctx.z_np[0, k]
            running_q2 += Q * Q * dt
            W, Q, _ = self._step_wealth(W, Q, 0.0, dZ, dyn.eta, dyn.c, dt)
        J = self._compute_J(W, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(W_T=W, Q_T=Q, running_q2=running_q2, J=J, trades=0, extra={})


class OULinearStrategy(Strategy):
    """Linear feedback: v = -(z - mu) - 0.5 * Q. mu from most recent calibration."""
    name = "ou_linear"

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt
        Q, W, running_q2 = Q_init, W_init, running_q2_init
        trades = 0
        mu_est = (state or {}).get("mu_est", 0.0)
        current_date = None
        effective_v_bar = dyn.v_bar

        for k in range(K):
            bar_date = ctx.dates_window[k]
            if bar_date != current_date:
                current_date = bar_date
                cal = find_most_recent_cal(ctx.cal_by_date, bar_date, ctx.all_dates_sorted)
                if cal is not None:
                    mu_est = cal.get("mu", mu_est)
                decision = ctx.overlay.evaluate(ctx.spread_full, ctx.bar_start_global + k)
                effective_v_bar = 0.0 if not decision.trade else dyn.v_bar * decision.sizing

            z_k = ctx.z_np[0, k]
            if effective_v_bar == 0.0:
                v_k = 0.0
            else:
                v_k = -1.0 * (z_k - mu_est) - 0.5 * Q
                v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)

            dZ = ctx.z_np[0, k + 1] - z_k
            running_q2 += Q * Q * dt
            W, Q, _ = self._step_wealth(W, Q, v_k, dZ, dyn.eta, dyn.c, dt)
            if v_k != 0.0:
                trades += 1

        if state is not None:
            state["mu_est"] = mu_est
        J = self._compute_J(W, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(W_T=W, Q_T=Q, running_q2=running_q2, J=J, trades=trades, extra={"mu_est": mu_est})


class ZScoreStrategy(Strategy):
    """Z-score band: target -sign(z-score) when |z-score|>=1.5, flat when <=0.5, hold otherwise.

    Uses rolling mean/std from all past spread observations.
    """
    name = "zscore"

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt
        Q, W, running_q2 = Q_init, W_init, running_q2_init
        trades = 0
        z_mean = (state or {}).get("z_mean", 0.0)
        z_std = (state or {}).get("z_std", 1e-3)
        current_date = None
        effective_v_bar = dyn.v_bar

        for k in range(K):
            bar_date = ctx.dates_window[k]
            if bar_date != current_date:
                current_date = bar_date
                global_bar = ctx.bar_start_global + k
                decision = ctx.overlay.evaluate(ctx.spread_full, global_bar)
                effective_v_bar = 0.0 if not decision.trade else dyn.v_bar * decision.sizing
                past_spread = ctx.spread_full[:global_bar]
                if len(past_spread) > 10:
                    z_mean = float(past_spread.mean())
                    z_std = max(float(past_spread.std()), 1e-8)

            z_k = ctx.z_np[0, k]
            if effective_v_bar == 0.0:
                v_k = 0.0
            else:
                score = (z_k - z_mean) / z_std
                if abs(score) >= 1.5:
                    target = -float(np.sign(score))
                elif abs(score) <= 0.5:
                    target = 0.0
                else:
                    target = Q
                v_k = (target - Q) / dt
                v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)

            dZ = ctx.z_np[0, k + 1] - z_k
            running_q2 += Q * Q * dt
            W, Q, _ = self._step_wealth(W, Q, v_k, dZ, dyn.eta, dyn.c, dt)
            if v_k != 0.0:
                trades += 1

        if state is not None:
            state["z_mean"] = z_mean
            state["z_std"] = z_std
        J = self._compute_J(W, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(W_T=W, Q_T=Q, running_q2=running_q2, J=J, trades=trades, extra={})


class BuyHoldStrategy(Strategy):
    """Long-only: rebalance to Q=+1 at the start of every day, then hold.

    In carry-forward mode this means one rebalance trade per day to maintain
    Q=1. In episodic mode same, starting from Q_init (usually 0).
    """
    name = "buy_hold"

    TARGET_Q = 1.0

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt
        Q, W, running_q2 = Q_init, W_init, running_q2_init
        trades = 0
        current_date = None
        effective_v_bar = dyn.v_bar

        for k in range(K):
            bar_date = ctx.dates_window[k]
            if bar_date != current_date:
                current_date = bar_date
                decision = ctx.overlay.evaluate(ctx.spread_full, ctx.bar_start_global + k)
                effective_v_bar = 0.0 if not decision.trade else dyn.v_bar * decision.sizing
                if effective_v_bar > 0 and Q != self.TARGET_Q:
                    v_k = (self.TARGET_Q - Q) / dt
                    v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)
                else:
                    v_k = 0.0
            else:
                v_k = 0.0

            dZ = ctx.z_np[0, k + 1] - ctx.z_np[0, k]
            running_q2 += Q * Q * dt
            W, Q, _ = self._step_wealth(W, Q, v_k, dZ, dyn.eta, dyn.c, dt)
            if v_k != 0.0:
                trades += 1

        J = self._compute_J(W, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(W_T=W, Q_T=Q, running_q2=running_q2, J=J, trades=trades, extra={})


# ---------------------------------------------------------------------------
# Signature policy strategy
# ---------------------------------------------------------------------------

class SignaturePolicyStrategy(Strategy):
    """Sig policy with daily recalibration + nearest-grid-point selection.

    Needs a preloaded SignaturePolicyBank and the windowed log-sig features
    computed from the episode's spread path.
    """
    name = "signature"

    def __init__(
        self,
        bank: SignaturePolicyBank,
        grid_points: list[dict],
        grid_matrix_std: np.ndarray,
        grid_means: np.ndarray,
        grid_stds: np.ndarray,
        N: int,
        dim_n: int,
        windows: list[int],
    ):
        self.bank = bank
        self.grid_points = grid_points
        self.grid_matrix_std = grid_matrix_std
        self.grid_means = grid_means
        self.grid_stds = grid_stds
        self.N = N
        self.dim_n = dim_n
        self.windows = sorted(windows)

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt

        # Compute log-sig features for this episode's spread path
        z_test_torch = torch.from_numpy(ctx.z_np)
        prefix_raw, window_feats_raw = compute_real_features(
            z_test_torch, dyn.T, K, self.N, self.windows,
        )

        Q, W, running_q2 = Q_init, W_init, running_q2_init
        trades = 0
        current_date = None
        policy = None
        features = None
        effective_v_bar = dyn.v_bar
        gp_idx = -1
        n_recals = 0

        for k in range(K):
            bar_date = ctx.dates_window[k]
            if bar_date != current_date:
                current_date = bar_date
                cal = find_most_recent_cal(ctx.cal_by_date, bar_date, ctx.all_dates_sorted)
                if cal is not None:
                    new_gp_idx, _, _ = find_closest_grid_point(
                        cal, self.grid_matrix_std, self.grid_means, self.grid_stds,
                    )
                    global_bar = ctx.bar_start_global + k
                    decision = ctx.overlay.evaluate(ctx.spread_full, global_bar)
                    effective_v_bar = 0.0 if not decision.trade else dyn.v_bar * decision.sizing
                    entry = self.bank.get(new_gp_idx)
                    if entry is not None:
                        policy = entry["policy"]
                        gp_idx = new_gp_idx
                        if entry["norm_stats"] is not None:
                            features = assemble_features(
                                prefix_raw, window_feats_raw, entry["norm_stats"], self.dim_n,
                            )
                        else:
                            features = None
                    n_recals += 1

            if policy is not None and features is not None and effective_v_bar > 0:
                feat_k = features[:, k, :]
                with torch.no_grad():
                    raw_v = policy(feat_k)
                v_k = float(torch.clamp(raw_v, -effective_v_bar, effective_v_bar).item())
                v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)
            else:
                v_k = 0.0

            dZ = ctx.z_np[0, k + 1] - ctx.z_np[0, k]
            running_q2 += Q * Q * dt
            W, Q, _ = self._step_wealth(W, Q, v_k, dZ, dyn.eta, dyn.c, dt)
            if v_k != 0.0:
                trades += 1

        J = self._compute_J(W, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(
            W_T=W, Q_T=Q, running_q2=running_q2, J=J, trades=trades,
            extra={"n_recals": n_recals, "last_gp": gp_idx},
        )


class LSTMPolicyStrategy(Strategy):
    """LSTM policy with daily recalibration. STUB until petroleum LSTM bank is trained."""
    name = "lstm"

    def __init__(self, bank: LSTMPolicyBank):
        self.bank = bank

    def rollout(self, ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=None):
        raise NotImplementedError(
            "LSTMPolicyStrategy rollout not implemented. Train a petroleum LSTM "
            "bank (150 tasks) and then implement this method to mirror "
            "SignaturePolicyStrategy.rollout but call bank.get(gp)['policy'] "
            "as a recurrent LSTMPolicy instance (reset() at episode start, "
            "forward((z, Q)) per step)."
        )


# ---------------------------------------------------------------------------
# WalkForwardEvaluator base class
# ---------------------------------------------------------------------------

class WalkForwardEvaluator:
    """Base walk-forward evaluator. Subclasses override `_rollout_episode`
    to control Q/W initialization and `_finalize` for aggregation.

    Orchestration (shared across both modes):
      1. Load data, spread, calibrations via AssetConfig.
      2. Slice OOS period into non-overlapping K-bar episodes.
      3. For each episode, call self._rollout_episode(strategies, ctx).
      4. Collect per-episode rows and call self._finalize(rows).
    """

    def __init__(
        self,
        eval_config: EvalConfig,
        dynamics: DynamicsConfig,
        strategies: list[Strategy],
        signature_bank: SignaturePolicyBank | None = None,
    ):
        self.eval_config = eval_config
        self.asset = eval_config.asset
        self.dynamics = dynamics
        self.strategies = strategies
        self.signature_bank = signature_bank

    # ----- subclass hooks -----
    mode_name: str = "base"

    def _episode_init_state(self) -> dict[str, dict]:
        """Initial per-strategy state dicts (used by ou/zscore for mu/z_mean)."""
        return {s.name: {} for s in self.strategies}

    def _rollout_episode(
        self,
        episode_idx: int,
        n_episodes: int,
        ctx: RolloutContext,
        carryover: dict[str, dict],
    ) -> dict:
        raise NotImplementedError

    def _finalize(self, rows: list[dict]) -> dict:
        raise NotImplementedError

    # ----- main driver -----
    def run(self) -> dict:
        df, spread_full, calibrations = self._load_data()
        grid_data, overlay_name_unused = self._load_grid_and_bank()
        dollar_per_unit = self._compute_dollar_per_unit(df)
        spread_context = self._build_spread_context(df, dollar_per_unit)

        dates_full = df["date_str"].values
        oos_mask = dates_full >= self.eval_config.oos_start
        if not oos_mask.any():
            raise RuntimeError(f"No bars found on or after {self.eval_config.oos_start}")
        oos_start_bar = int(np.argmax(oos_mask))
        oos_n_bars = len(spread_full) - oos_start_bar

        K = self.dynamics.K
        n_episodes = oos_n_bars // K

        print(f"[eval-v2] mode={self.mode_name}  K={K}  T={self.dynamics.T}")
        print(f"  OOS bars: {oos_n_bars}, non-overlapping episodes: {n_episodes}")
        print(f"  alpha_training={self.dynamics.alpha}  phi={self.dynamics.phi}  "
              f"c={self.dynamics.c}  q_max={self.dynamics.q_max}")

        cal_by_date = {c["date"]: c for c in calibrations}
        grid_points = grid_data["grid_points"]
        grid_matrix = build_grid_matrix(grid_points)
        grid_matrix_std, grid_means, grid_stds = standardise_matrix(grid_matrix)
        all_dates_sorted = sorted(set(dates_full))

        # Wire up SignaturePolicyStrategy if present
        dim_n = LOGSIG_DIMS[self.eval_config.N]
        for s in self.strategies:
            if isinstance(s, SignaturePolicyStrategy):
                s.grid_matrix_std = grid_matrix_std
                s.grid_means = grid_means
                s.grid_stds = grid_stds
                s.grid_points = grid_points
                s.dim_n = dim_n

        overlay = get_overlay("none")  # this evaluator runs overlay=none only

        carryover = self._episode_init_state()
        rows = []

        for w_idx in range(n_episodes):
            bar_start = oos_start_bar + w_idx * K
            bar_end = bar_start + K + 1
            z_test = spread_full[bar_start:bar_end]
            if len(z_test) < K + 1:
                break
            z_np = z_test.reshape(1, -1)
            dates_window = dates_full[bar_start:bar_end]
            first_date = dates_window[0]
            last_date = dates_window[K - 1]

            ctx = RolloutContext(
                z_np=z_np,
                dates_window=dates_window,
                bar_start_global=int(bar_start),
                spread_full=spread_full,
                cal_by_date=cal_by_date,
                all_dates_sorted=all_dates_sorted,
                overlay=overlay,
                dynamics=self.dynamics,
                alpha_terminal=0.0,  # subclass overrides in _rollout_episode
            )

            row = self._rollout_episode(w_idx, n_episodes, ctx, carryover)
            row["window"] = w_idx
            row["date_start"] = str(first_date)
            row["date_end"] = str(last_date)
            row["bar_start"] = int(bar_start)
            row["K"] = int(K)
            rows.append(row)

            if w_idx % 10 == 0 or w_idx == n_episodes - 1:
                pre = " | ".join(
                    f"{s.name}_W={row[f'{s.name}_W_T']:+.6f}"
                    for s in self.strategies if f"{s.name}_W_T" in row
                )
                print(f"  episode {w_idx:3d}/{n_episodes} ({first_date}-{last_date}): {pre}")

        result = self._finalize(rows)
        result["mode"] = self.mode_name
        result["K"] = K
        result["T"] = self.dynamics.T
        result["alpha_training"] = self.dynamics.alpha
        result["phi"] = self.dynamics.phi
        result["n_episodes"] = len(rows)
        result["oos_start"] = self.eval_config.oos_start
        result["oos_n_bars"] = int(oos_n_bars)
        result["dollar_per_unit"] = dollar_per_unit
        result["spread_context"] = spread_context
        result["asset_class"] = self.asset.asset_class
        result["pair_name"] = self.asset.pair_name
        result["strategies"] = [s.name for s in self.strategies]
        return result

    # ----- data loading helpers (same as old evaluator) -----
    def _load_data(self) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
        asset = self.asset
        cfg = self.eval_config
        bar_path = os.path.join(cfg.data_dir, asset.bar_file)
        df = pd.read_csv(bar_path)
        df[asset.time_col] = pd.to_datetime(df[asset.time_col], utc=True)
        df["local_time"] = df[asset.time_col].dt.tz_convert(asset.tz)
        df["date"] = df["local_time"].dt.date
        df["date_str"] = df["date"].astype(str)

        cal_path = os.path.join(cfg.results_dir, asset.cal_subdir, "calibrations.json")
        with open(cal_path) as f:
            cal_data = json.load(f)
        calibrations = cal_data if isinstance(cal_data, list) else cal_data.get("calibrations", cal_data)

        # Construct spread using rolling hedge ratio
        lp_a = np.log(df[asset.close_a_col].values.astype(np.float64))
        lp_b = np.log(df[asset.close_b_col].values.astype(np.float64))
        cal_hedge_by_date = {c["date"]: c.get("hedge_ratio", 1.0) for c in calibrations}
        cal_alpha_by_date = {c["date"]: c.get("alpha_kalman", 0.0) for c in calibrations}
        cal_dates_sorted = sorted(cal_hedge_by_date.keys())

        date_strs = df["date_str"].values
        hedge_ratios = np.empty(len(df), dtype=np.float64)
        alpha_values = np.empty(len(df), dtype=np.float64)
        current_hr = cal_hedge_by_date.get(cal_dates_sorted[0], 1.0)
        current_al = cal_alpha_by_date.get(cal_dates_sorted[0], 0.0)
        cal_idx = 0
        for i in range(len(df)):
            d = date_strs[i]
            while cal_idx < len(cal_dates_sorted) - 1 and cal_dates_sorted[cal_idx + 1] <= d:
                cal_idx += 1
            if cal_dates_sorted[cal_idx] <= d:
                current_hr = cal_hedge_by_date[cal_dates_sorted[cal_idx]]
                current_al = cal_alpha_by_date[cal_dates_sorted[cal_idx]]
            hedge_ratios[i] = current_hr
            alpha_values[i] = current_al

        df["spread"] = lp_a - alpha_values - hedge_ratios * lp_b
        df["hedge_ratio_used"] = hedge_ratios
        spread_full = df["spread"].values.astype(np.float64)
        return df, spread_full, calibrations

    def _load_grid_and_bank(self) -> tuple[dict, str]:
        cfg = self.eval_config
        asset = self.asset
        grid_path = os.path.join(cfg.results_dir, asset.cal_subdir, "param_grid.json")
        with open(grid_path) as f:
            grid_data = json.load(f)
        if self.signature_bank is not None and not self.signature_bank.is_available():
            self.signature_bank.load_all(
                runs_root=cfg.runs_root,
                features_root=cfg.features_root,
                grid_points=grid_data["grid_points"],
                seeds=sorted(cfg.seeds),
                N=cfg.N,
                hidden=cfg.hidden,
                windows=list(cfg.windows),
                run_id_prefix=cfg.run_id_prefix,
                feature_id_prefix=cfg.feature_id_prefix or cfg.run_id_prefix,
            )
            print(f"[eval-v2] SignaturePolicyBank loaded: "
                  f"{len(self.signature_bank)}/{grid_data['n_grid_points']} policies")
        return grid_data, "none"

    def _compute_dollar_per_unit(self, df: pd.DataFrame) -> float:
        asset = self.asset
        oos_mask = df["date_str"] >= self.eval_config.oos_start
        if asset.dollar_per_unit_override is not None:
            return float(asset.dollar_per_unit_override)
        if asset.asset_class == "petroleum":
            return float(df.loc[oos_mask, asset.close_a_col].mean()) * asset.contract_size
        else:
            return float(df.loc[oos_mask, asset.close_a_col].mean()) * asset.contract_size

    def _build_spread_context(self, df: pd.DataFrame, dollar_per_unit: float) -> dict:
        oos_mask = df["date_str"] >= self.eval_config.oos_start
        hr_oos = df.loc[oos_mask, "hedge_ratio_used"].values
        spread_vals = df["spread"].values
        oos_dZ_std = float(np.diff(spread_vals[oos_mask.values]).std())
        return {
            "asset_class": self.asset.asset_class,
            "pair_name": self.asset.pair_name,
            "hedge_ratio_method": "rolling_kalman",
            "hedge_ratio_oos_mean": round(float(hr_oos.mean()), 6),
            "hedge_ratio_oos_std": round(float(hr_oos.std()), 6),
            "contract_size": self.asset.contract_size,
            "hourly_dZ_std_oos": round(oos_dZ_std, 6),
            "dollar_per_spread_unit": round(dollar_per_unit, 0),
        }


# ---------------------------------------------------------------------------
# Episodic evaluator: Q/W reset per episode, alpha_training applied at every episode end
# ---------------------------------------------------------------------------

class EpisodicEvaluator(WalkForwardEvaluator):
    mode_name = "episodic"

    def _rollout_episode(self, episode_idx, n_episodes, ctx, carryover):
        # Apply training alpha at EVERY episode end (matches training conditions)
        ctx = RolloutContext(**{**ctx.__dict__, "alpha_terminal": self.dynamics.alpha})
        row = {}
        for s in self.strategies:
            state = carryover.get(s.name, {})
            # Episodic: reset Q, W, running_q2 to 0 every episode
            r = s.rollout(ctx, Q_init=0.0, W_init=0.0, running_q2_init=0.0, state=state)
            row[f"{s.name}_W_T"] = float(r.W_T)
            row[f"{s.name}_Q_T"] = float(r.Q_T)
            row[f"{s.name}_running_q2"] = float(r.running_q2)
            row[f"{s.name}_J"] = float(r.J)
            row[f"{s.name}_penalty_terminal"] = float(self.dynamics.alpha * r.Q_T * r.Q_T)
            row[f"{s.name}_penalty_running"] = float(self.dynamics.phi * r.running_q2)
            row[f"{s.name}_trades"] = int(r.trades)
            if r.extra:
                row[f"{s.name}_extra"] = r.extra
        return row

    def _finalize(self, rows: list[dict]) -> dict:
        from scripts.training.episodic_stats import compute_episodic_summary
        return compute_episodic_summary(rows, [s.name for s in self.strategies])


# ---------------------------------------------------------------------------
# Carry-forward evaluator: Q/W persist, alpha_training applied ONLY at final end
# ---------------------------------------------------------------------------

class CarryForwardEvaluator(WalkForwardEvaluator):
    mode_name = "carryforward"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-strategy carry state
        self._Q: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        self._W: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        self._rq2: dict[str, float] = {s.name: 0.0 for s in self.strategies}

    def _rollout_episode(self, episode_idx, n_episodes, ctx, carryover):
        is_final = (episode_idx == n_episodes - 1)
        # Alpha is 0 during all intermediate episodes, alpha_training at the final one.
        alpha_terminal = self.dynamics.alpha if is_final else 0.0
        ctx = RolloutContext(**{**ctx.__dict__, "alpha_terminal": alpha_terminal})

        row = {"is_final": is_final}
        for s in self.strategies:
            state = carryover.get(s.name, {})
            Q_in = self._Q[s.name]
            W_in = self._W[s.name]
            rq2_in = self._rq2[s.name]
            r = s.rollout(ctx, Q_init=Q_in, W_init=W_in, running_q2_init=rq2_in, state=state)
            # Update carry state for next episode
            self._Q[s.name] = r.Q_T
            self._W[s.name] = r.W_T
            self._rq2[s.name] = r.running_q2
            # Per-episode row: the DELTA of W over this episode (investor-meaningful)
            ep_W = r.W_T - W_in
            row[f"{s.name}_W_cumulative"] = float(r.W_T)
            row[f"{s.name}_W_episode"] = float(ep_W)
            row[f"{s.name}_Q_T"] = float(r.Q_T)
            row[f"{s.name}_J_episode_only"] = float(ep_W - self.dynamics.phi * (r.running_q2 - rq2_in))
            row[f"{s.name}_trades"] = int(r.trades)
            if is_final:
                # J_total: the final "grand J" with the terminal penalty applied
                row[f"{s.name}_J_final"] = float(r.J)
                row[f"{s.name}_penalty_terminal_final"] = float(self.dynamics.alpha * r.Q_T * r.Q_T)
                row[f"{s.name}_penalty_running_total"] = float(self.dynamics.phi * r.running_q2)
        return row

    def _finalize(self, rows: list[dict]) -> dict:
        from scripts.training.episodic_stats import compute_carryforward_summary
        return compute_carryforward_summary(rows, [s.name for s in self.strategies])
