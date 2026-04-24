"""Walk-forward evaluation v2 — asset-agnostic, K-from-config, episodic + carry-forward.

REWRITE (April 2026, post-PnL audit). Three structural changes from the
previous v2 to make the dollar PnL trustworthy as a real-trading-desk number:

1. **Frozen β/α per episode**. Earlier v2 built `spread_full` once for the
   whole OOS period using daily-rolling Kalman β and α. That meant every
   intra-episode day boundary was also a recalibration boundary, and dZ
   inside an episode contained definitional jump terms `-Δα - Δβ·log p_RB`
   that the policy collected as PnL even though no trade or price move
   happened. Empirical audit showed **15% of |dZ| variation came from
   these shocks**. Fix: at the start of each K-bar episode, look up the
   most-recent-as-of-episode-start calibration and **freeze β_ep, α_ep**
   for the duration of the episode. The new (β_{ep+1}, α_{ep+1}) only
   kicks in at the next episode start.

2. **Mark-to-market dollar PnL** is the primary metric. The previous
   `dollar_PnL = W_spread × dollar_per_unit` is a constant-multiplier
   approximation that uses the OOS-mean HO price as the dollar conversion
   for every bar. The audit showed this differs from a true price-weighted
   mark-to-market PnL by >100% on a passive Q=1 position. Fix: track W_T
   in **dollars** directly, computed bar-by-bar as
       d(W_dollar) = Q · CONTRACT · (dp_HO - β_ep · dp_RB) - cost_dollar
   The spread-unit `W_spread` is still tracked internally because the
   training objective J = W_spread - α·Q² - φ·ΣQ²dt is calibrated in
   spread units, but it's a diagnostic, not the headline.

3. **Rebalancing cost at episode boundaries** (carry-forward only). When
   β changes from β_old to β_new, a Q-spread-unit position has to actually
   trade `Q·|Δβ|` RB contracts to keep the hedge intact. We charge the
   **full** training-time cost coefficient on this trade — `c × |Q·Δβ| ×
   p_HO_at_boundary × CONTRACT`. The c constant was estimated from
   real-market all-in HO/RB costs (commission + bid-ask + slippage) so
   using full c (not c/2) matches the market cost the trader would face.

4. **Time-varying dollar cost coefficient**. The training-time cost is
   `c × |v| × dt` in spread units. To convert to dollars at eval time we
   use the actual price at that bar:
       c_dollar_t = c × p_HO_t × CONTRACT
       cost_dollar_bar = c_dollar_t × |v| × dt
   This is dimension-perfect: a 1-unit change in Z corresponds to a 100%
   log price move on the HO leg, whose dollar value is p_HO × CONTRACT
   per spread contract held. So scaling the spread-unit c by the same
   factor gives the right dollar cost at the bar's actual price level.

Plus one more change to make the analysis tractable:

5. **Per-episode `day_log`** with one entry per trading day inside the
   episode. Each entry has (date, step, gp, Q_start, Q_end, Z_start, Z_end,
   p_HO_start, p_RB_start, p_HO_end, p_RB_end, day_pnl_dollar,
   day_cost_dollar, day_pnl_spread, day_v_mean, day_v_abs_mean, day_v_max,
   day_n_bars, n_recals_today). This restores the granularity the March
   analysis had and lets us audit any episode bar-by-bar after the fact.

The old `dollar_per_unit` field is still emitted (as a context value, not
as a multiplier) so downstream tools can convert spread units to dollars
when they need the legacy view.

External API is unchanged: same class names, same constructor signatures.
The output JSON has new fields (`W_dollar_*`, `day_log`) and reuses the
existing field names (`*_W_T`, `*_W_cumulative`) which now refer to the
**dollar** values, not spread units.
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
    T: float
    K: int
    alpha: float
    phi: float
    eta: float
    c: float
    v_bar: float
    q_max: float | None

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
# PolicyBank abstraction (unchanged)
# ---------------------------------------------------------------------------

class PolicyBank(abc.ABC):
    def __init__(self, name: str):
        self.name = name
        self._bank: dict[int, dict] = {}
        self._loaded = False

    @abc.abstractmethod
    def load_all(self, runs_root, features_root, grid_points, seeds,
                 N, hidden, windows, run_id_prefix, feature_id_prefix) -> None:
        ...

    def get(self, gp_idx: int) -> dict | None:
        return self._bank.get(gp_idx)

    def __len__(self) -> int:
        return len(self._bank)

    def is_available(self) -> bool:
        return self._loaded and len(self._bank) > 0

    def grid_ids(self) -> list[int]:
        return sorted(self._bank.keys())


class SignaturePolicyBank(PolicyBank):
    def __init__(self, arch: str = "adnn"):
        super().__init__(name=f"signature_{arch}")
        self.arch = arch

    def load_all(self, runs_root, features_root, grid_points, seeds,
                 N, hidden, windows, run_id_prefix, feature_id_prefix) -> None:
        bank = load_all_bank_policies(
            runs_root, features_root, grid_points, seeds,
            N=N, arch=self.arch, hidden=hidden, windows=sorted(windows),
            run_id_prefix=run_id_prefix,
            feature_id_prefix=feature_id_prefix,
        )
        self._bank = bank
        self._loaded = True


class LSTMPolicyBank(PolicyBank):
    def __init__(self):
        super().__init__(name="lstm")

    def load_all(self, runs_root, features_root, grid_points, seeds,
                 N, hidden, windows, run_id_prefix, feature_id_prefix) -> None:
        """Load best-seed LSTM policy per grid point."""
        from src.policy import LSTMPolicy
        import json as _json

        for idx, gp in enumerate(grid_points):
            H = gp.get("H", 0.5)
            h_tag = f"{H:.6f}".rstrip("0").rstrip(".").replace(".", "p")

            best_val_j = -float("inf")
            best_entry = None

            for seed in seeds:
                run_dir = os.path.join(
                    runs_root, f"{run_id_prefix}{idx:03d}",
                    "tier_T2", "level_L1", f"H_{h_tag}",
                    f"seed_{seed}", "integrator_exact", "N_4", "arch_alstm",
                )
                summary_path = os.path.join(run_dir, "summary.json")
                policy_path = os.path.join(run_dir, "policy_final.pt")

                if not os.path.exists(summary_path):
                    continue

                with open(summary_path) as f:
                    summary = _json.load(f)
                val_j = summary.get("best_val_J", summary.get("test_J", -1e9))

                if val_j > best_val_j:
                    best_val_j = val_j
                    policy = LSTMPolicy(input_dim=2, hidden_dim=hidden)
                    policy.load_state_dict(
                        torch.load(policy_path, map_location="cpu", weights_only=True)
                    )
                    policy.eval()
                    policy = policy.to(dtype=torch.float64)
                    best_entry = {
                        "policy": policy, "summary": summary,
                        "seed": seed, "run_dir": run_dir,
                    }

            if best_entry is not None:
                self._bank[idx] = best_entry

        self._loaded = True
        print(f"  [LSTMPolicyBank] loaded {len(self._bank)}/{len(grid_points)} policies")


# ---------------------------------------------------------------------------
# Rollout result and context
# ---------------------------------------------------------------------------

@dataclass
class RolloutResult:
    """Per-episode rollout output for one strategy.

    Two W trackers:
      W_T_dollar     — primary, mark-to-market $ PnL using actual prices
      W_T_spread     — diagnostic, ∫Q·dZ in spread units (training objective)
    """
    W_T_dollar: float
    W_T_spread: float
    Q_T: float
    running_q2: float
    J: float                # spread-unit J = W_T_spread - α Q² - φ Σ Q² dt
    trades: int
    extra: dict
    day_log: list[dict] = field(default_factory=list)


@dataclass
class RolloutContext:
    """Per-episode immutable inputs passed to every strategy.

    Frozen-β/α design (April 2026): each context has ONE β_ep and ONE α_ep
    held constant for the duration of the episode. The Z series in z_np was
    built with these frozen values, so dZ inside the episode is purely
    price-driven. The raw price arrays p_HO_ep and p_RB_ep are also held
    so strategies can compute the dollar PnL bar-by-bar.
    """
    z_np: np.ndarray                    # (1, K+1) spread window, frozen β/α
    p_HO_ep: np.ndarray                 # (K+1,) raw HO close prices
    p_RB_ep: np.ndarray                 # (K+1,) raw RB close prices
    beta_ep: float                      # frozen hedge ratio for this episode
    alpha_ep: float                     # frozen alpha intercept
    contract_size: float                # 42_000 for HO/RB
    c_fraction: float                   # fractional cost coefficient (c from training)
                                        # c_dollar_t = c_fraction * p_HO_t * contract_size
    dates_window: np.ndarray            # (K+1,) date strings per bar
    bar_start_global: int               # index into raw price arrays
    cal_by_date: dict[str, dict]        # calibration lookup by date
    all_dates_sorted: list[str]
    overlay: Any
    dynamics: DynamicsConfig
    alpha_terminal: float               # 0 mid-stream / dyn.alpha at final
    v_bar_scale: float = 1.0            # carry-forward momentum filter scaling


class Strategy(abc.ABC):
    name: str

    @abc.abstractmethod
    def rollout(self, ctx: RolloutContext, Q_init: float = 0.0,
                W_init_dollar: float = 0.0, W_init_spread: float = 0.0,
                running_q2_init: float = 0.0,
                state: dict | None = None) -> RolloutResult:
        ...

    # -- helpers --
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
    def _step_wealth_dual(
        W_dollar: float, W_spread: float, Q: float, v_k: float,
        dZ: float, p_HO_t: float, dp_HO: float, dp_RB: float,
        beta_ep: float, contract: float,
        eta: float, c: float, dt: float,
    ) -> tuple[float, float, float, float, float]:
        """Advance one bar in BOTH unit systems.

        Returns (W_dollar_new, W_spread_new, Q_new, pnl_dollar_bar, cost_dollar_bar).

        Spread accounting (training objective):
            pnl_spread_bar  = Q · dZ
            cost_spread_bar = η v² dt + c |v| dt
            W_spread += pnl_spread_bar - cost_spread_bar

        Dollar accounting (real, mark-to-market with time-varying prices):
            pnl_dollar_bar  = Q · CONTRACT · (dp_HO − β_ep · dp_RB)
            c_dollar_t      = c · p_HO_t · CONTRACT      ← time-varying
            cost_dollar_bar = c_dollar_t · |v| · dt
            W_dollar += pnl_dollar_bar - cost_dollar_bar

        The dollar cost coefficient is computed at *the current bar* using
        the actual HO price at time t. This is the mathematically perfect
        dimension-matched conversion of the training-time spread-unit cost
        c · |v| · dt — see notes in the module docstring.
        """
        # Spread-unit accounting (for J / training-comparable diagnostics)
        pnl_spread = Q * dZ
        cost_spread = eta * v_k * v_k * dt + c * abs(v_k) * dt
        W_spread_new = W_spread + pnl_spread - cost_spread

        # Mark-to-market dollar accounting (real PnL with time-varying cost)
        pnl_dollar = Q * contract * (dp_HO - beta_ep * dp_RB)
        c_dollar_t = c * p_HO_t * contract  # time-varying dollar cost coefficient
        cost_dollar = c_dollar_t * abs(v_k) * dt
        # eta · v² term: dollarize the same way (kept for completeness; usually 0)
        if eta != 0.0:
            cost_dollar += eta * v_k * v_k * dt * p_HO_t * contract
        W_dollar_new = W_dollar + pnl_dollar - cost_dollar

        Q_new = Q + v_k * dt
        return W_dollar_new, W_spread_new, Q_new, pnl_dollar - cost_dollar, cost_dollar

    @staticmethod
    def _compute_J(W_spread: float, Q_T: float, running_q2: float,
                    alpha: float, phi: float) -> float:
        """Spread-unit J = W_spread - α·Q² - φ·∫Q²dt (matches training)."""
        return W_spread - alpha * (Q_T * Q_T) - phi * running_q2


# ---------------------------------------------------------------------------
# Day-log helper: a tiny accumulator that strategies push bar-level data into
# ---------------------------------------------------------------------------

class DayLogger:
    """Accumulate bar-level data into per-day records.

    Strategies call .start_day(...) at each new date and .add_bar(...) per bar.
    On day boundary, .close_day(...) emits a dict with the per-day summary.
    On rollout end, .finalize() emits the last day's record.
    """

    def __init__(self):
        self.records: list[dict] = []
        self._reset_buffer()
        self._last_date: str | None = None
        self._gp: int = -1
        self._n_recals_today: int = 0
        self._step_today_start: int = 0

    def _reset_buffer(self):
        self._v_acc: list[float] = []
        self._pnl_dollar_acc: float = 0.0
        self._cost_dollar_acc: float = 0.0
        self._pnl_spread_acc: float = 0.0
        self._traded_today: bool = False

    def begin(self, date: str, step_in_episode: int, Q: float, W_dollar: float,
               Z: float, p_HO: float, p_RB: float, gp: int):
        self._last_date = date
        self._gp = gp
        self._n_recals_today = 0
        self._step_today_start = step_in_episode
        self._reset_buffer()
        self._day_q_start = Q
        self._day_w_dollar_start = W_dollar
        self._day_z_start = Z
        self._day_p_HO_start = p_HO
        self._day_p_RB_start = p_RB

    def maybe_close_and_begin(self, date: str, step_in_episode: int, Q: float,
                                W_dollar: float, Z: float, p_HO: float, p_RB: float,
                                gp: int):
        if self._last_date is None:
            self.begin(date, step_in_episode, Q, W_dollar, Z, p_HO, p_RB, gp)
            return
        if date != self._last_date:
            self._close_record(Q_end=Q, W_dollar_end=W_dollar, Z_end=Z,
                                p_HO_end=p_HO, p_RB_end=p_RB)
            self.begin(date, step_in_episode, Q, W_dollar, Z, p_HO, p_RB, gp)

    def add_bar(self, v_k: float, pnl_dollar: float, cost_dollar: float,
                 pnl_spread: float):
        self._v_acc.append(v_k)
        self._pnl_dollar_acc += pnl_dollar
        self._cost_dollar_acc += cost_dollar
        self._pnl_spread_acc += pnl_spread
        if v_k != 0.0:
            self._traded_today = True

    def note_recalibration(self, new_gp: int):
        self._gp = new_gp
        self._n_recals_today += 1

    def _close_record(self, Q_end: float, W_dollar_end: float, Z_end: float,
                       p_HO_end: float, p_RB_end: float):
        v = np.asarray(self._v_acc) if self._v_acc else np.zeros(0)
        rec = {
            "date":              self._last_date,
            "step":              int(self._step_today_start),
            "gp":                int(self._gp),
            "trade":             bool(self._traded_today),
            "Q_start":           float(self._day_q_start),
            "Q_end":             float(Q_end),
            "Z_start":           float(self._day_z_start),
            "Z_end":             float(Z_end),
            "p_HO_start":        float(self._day_p_HO_start),
            "p_HO_end":          float(p_HO_end),
            "p_RB_start":        float(self._day_p_RB_start),
            "p_RB_end":          float(p_RB_end),
            "W_dollar_start":    float(self._day_w_dollar_start),
            "W_dollar_end":      float(W_dollar_end),
            "day_pnl_dollar":    float(self._pnl_dollar_acc),
            "day_cost_dollar":   float(self._cost_dollar_acc),
            "day_pnl_spread":    float(self._pnl_spread_acc),
            "day_v_mean":        float(v.mean()) if v.size else 0.0,
            "day_v_abs_mean":    float(np.abs(v).mean()) if v.size else 0.0,
            "day_v_max":         float(np.abs(v).max()) if v.size else 0.0,
            "day_n_bars":        int(v.size),
            "n_recals_today":    int(self._n_recals_today),
        }
        self.records.append(rec)

    def finalize(self, Q_end: float, W_dollar_end: float, Z_end: float,
                  p_HO_end: float, p_RB_end: float):
        if self._last_date is not None:
            self._close_record(Q_end, W_dollar_end, Z_end, p_HO_end, p_RB_end)
            self._last_date = None


# ---------------------------------------------------------------------------
# Classical baseline strategies
# ---------------------------------------------------------------------------

class _BaselineRolloutMixin:
    """Shared bookkeeping for the four classical baselines."""

    def _run_baseline(
        self, ctx: RolloutContext, decision_fn,
        Q_init: float, W_init_dollar: float, W_init_spread: float,
        running_q2_init: float, name: str,
    ) -> RolloutResult:
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt
        Q, W_dollar, W_spread, running_q2 = (
            Q_init, W_init_dollar, W_init_spread, running_q2_init,
        )
        trades = 0

        logger = DayLogger()

        for k in range(K):
            bar_date = ctx.dates_window[k]
            logger.maybe_close_and_begin(
                date=bar_date, step_in_episode=k, Q=Q, W_dollar=W_dollar,
                Z=float(ctx.z_np[0, k]), p_HO=float(ctx.p_HO_ep[k]),
                p_RB=float(ctx.p_RB_ep[k]), gp=-1,
            )

            v_k = decision_fn(k, Q, ctx)
            v_k = self._clamp_action(  # type: ignore[attr-defined]
                v_k, Q, dyn.v_bar * ctx.v_bar_scale, dt, dyn.q_max,
            )

            dZ = float(ctx.z_np[0, k + 1] - ctx.z_np[0, k])
            p_HO_t = float(ctx.p_HO_ep[k])
            dp_HO = float(ctx.p_HO_ep[k + 1] - ctx.p_HO_ep[k])
            dp_RB = float(ctx.p_RB_ep[k + 1] - ctx.p_RB_ep[k])
            running_q2 += Q * Q * dt

            W_dollar, W_spread, Q, pnl_d_bar, cost_d_bar = self._step_wealth_dual(  # type: ignore[attr-defined]
                W_dollar, W_spread, Q, v_k, dZ, p_HO_t, dp_HO, dp_RB,
                ctx.beta_ep, ctx.contract_size, dyn.eta, ctx.c_fraction, dt,
            )
            pnl_s_bar = Q * dZ  # spread-unit pnl for the day_log diagnostic
            logger.add_bar(v_k, pnl_d_bar + cost_d_bar, cost_d_bar, pnl_s_bar)
            if v_k != 0.0:
                trades += 1

        # Final day
        logger.finalize(
            Q_end=Q, W_dollar_end=W_dollar,
            Z_end=float(ctx.z_np[0, K]),
            p_HO_end=float(ctx.p_HO_ep[K]),
            p_RB_end=float(ctx.p_RB_ep[K]),
        )

        J = self._compute_J(  # type: ignore[attr-defined]
            W_spread, Q, running_q2, ctx.alpha_terminal, dyn.phi,
        )
        return RolloutResult(
            W_T_dollar=W_dollar, W_T_spread=W_spread, Q_T=Q,
            running_q2=running_q2, J=J, trades=trades, extra={},
            day_log=logger.records,
        )


class NoTradeStrategy(Strategy, _BaselineRolloutMixin):
    name = "no_trade"

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):
        return self._run_baseline(
            ctx, decision_fn=lambda k, Q, c: 0.0,
            Q_init=Q_init, W_init_dollar=W_init_dollar,
            W_init_spread=W_init_spread, running_q2_init=running_q2_init,
            name=self.name,
        )


class OULinearStrategy(Strategy, _BaselineRolloutMixin):
    """Linear feedback v = -(z - mu) - 0.5 Q. mu from most recent calibration."""
    name = "ou_linear"

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):
        # mu inferred from calibration at episode start
        first_date = ctx.dates_window[0]
        cal = find_most_recent_cal(ctx.cal_by_date, first_date, ctx.all_dates_sorted)
        mu = float(cal.get("mu", 0.0)) if cal is not None else 0.0

        def decision(k, Q, ctx):
            z_k = float(ctx.z_np[0, k])
            return -(z_k - mu) - 0.5 * Q

        result = self._run_baseline(
            ctx, decision_fn=decision,
            Q_init=Q_init, W_init_dollar=W_init_dollar,
            W_init_spread=W_init_spread, running_q2_init=running_q2_init,
            name=self.name,
        )
        result.extra = {"mu_est": mu}
        return result


class ZScoreStrategy(Strategy, _BaselineRolloutMixin):
    """Z-score band. Target -sign(z-score) on |z|>=1.5, flat on |z|<=0.5, hold otherwise."""
    name = "zscore"

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):
        target_state = {"target": 0.0}
        # Use the bar prefix from the episode itself for the rolling mean/std
        # (we use just past_spread within the episode, not global, so each
        # episode gets a fresh rolling lookback that doesn't leak the OOS).

        def decision(k, Q, ctx):
            dyn = ctx.dynamics
            past = ctx.z_np[0, : k + 1]
            if len(past) > 10:
                z_mean = float(past.mean())
                z_std = max(float(past.std()), 1e-8)
            else:
                z_mean, z_std = 0.0, 1.0
            zscore = (float(ctx.z_np[0, k]) - z_mean) / z_std
            if abs(zscore) >= 1.5:
                target_state["target"] = -np.sign(zscore)
            elif abs(zscore) <= 0.5:
                target_state["target"] = 0.0
            return (target_state["target"] - Q) / dyn.dt

        return self._run_baseline(
            ctx, decision_fn=decision,
            Q_init=Q_init, W_init_dollar=W_init_dollar,
            W_init_spread=W_init_spread, running_q2_init=running_q2_init,
            name=self.name,
        )


class BuyHoldStrategy(Strategy, _BaselineRolloutMixin):
    """Step Q from 0 to 1 in the first bar, hold until episode end."""
    name = "buy_hold"

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):

        def decision(k, Q, ctx):
            dyn = ctx.dynamics
            target = 1.0
            if abs(Q - target) < 1e-9:
                return 0.0
            return (target - Q) / dyn.dt

        return self._run_baseline(
            ctx, decision_fn=decision,
            Q_init=Q_init, W_init_dollar=W_init_dollar,
            W_init_spread=W_init_spread, running_q2_init=running_q2_init,
            name=self.name,
        )


# ---------------------------------------------------------------------------
# Signature policy strategy
# ---------------------------------------------------------------------------

class SignaturePolicyStrategy(Strategy):
    """Sig policy with daily recalibration + nearest-grid-point selection.

    Frozen-spread rewrite (April 2026): Z is computed once per episode with
    a frozen β/α, so dZ inside the episode is purely price-driven. The grid
    point selection still happens daily (a "recalibration" picks a new gp
    based on calibrated dynamics, not on a new β/α).
    """
    name = "signature"

    def __init__(self, bank, grid_points, grid_matrix_std, grid_means,
                  grid_stds, N, dim_n, windows):
        self.bank = bank
        self.grid_points = grid_points
        self.grid_matrix_std = grid_matrix_std
        self.grid_means = grid_means
        self.grid_stds = grid_stds
        self.N = N
        self.dim_n = dim_n
        self.windows = sorted(windows)

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt

        # Log-sig features for the episode's frozen-β spread path
        z_test_torch = torch.from_numpy(ctx.z_np)
        prefix_raw, window_feats_raw = compute_real_features(
            z_test_torch, dyn.T, K, self.N, self.windows,
        )

        Q, W_dollar, W_spread, running_q2 = (
            Q_init, W_init_dollar, W_init_spread, running_q2_init,
        )
        trades = 0
        current_date: str | None = None
        policy = None
        features = None
        effective_v_bar = dyn.v_bar * ctx.v_bar_scale
        gp_idx = -1
        n_recals = 0
        logger = DayLogger()

        for k in range(K):
            bar_date = ctx.dates_window[k]

            # Day boundary: emit prior day's record and start a new one
            logger.maybe_close_and_begin(
                date=bar_date, step_in_episode=k, Q=Q, W_dollar=W_dollar,
                Z=float(ctx.z_np[0, k]), p_HO=float(ctx.p_HO_ep[k]),
                p_RB=float(ctx.p_RB_ep[k]), gp=gp_idx,
            )

            if bar_date != current_date:
                current_date = bar_date
                cal = find_most_recent_cal(
                    ctx.cal_by_date, bar_date, ctx.all_dates_sorted,
                )
                if cal is not None:
                    new_gp_idx, _, _ = find_closest_grid_point(
                        cal, self.grid_matrix_std, self.grid_means, self.grid_stds,
                    )
                    decision_overlay = ctx.overlay.evaluate(
                        ctx.z_np[0, :], k,
                        global_bar_idx=ctx.bar_start_global + k,
                    )
                    effective_v_bar = (
                        0.0 if not decision_overlay.trade
                        else dyn.v_bar * decision_overlay.sizing * ctx.v_bar_scale
                    )
                    entry = self.bank.get(new_gp_idx)
                    if entry is not None:
                        policy = entry["policy"]
                        gp_idx = new_gp_idx
                        if entry["norm_stats"] is not None:
                            features = assemble_features(
                                prefix_raw, window_feats_raw,
                                entry["norm_stats"], self.dim_n,
                            )
                        else:
                            features = None
                    n_recals += 1
                    logger.note_recalibration(new_gp=gp_idx)

            if policy is not None and features is not None and effective_v_bar > 0:
                feat_k = features[:, k, :]
                with torch.no_grad():
                    raw_v = policy(feat_k)
                v_k = float(torch.clamp(raw_v, -effective_v_bar, effective_v_bar).item())
                v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)
            else:
                v_k = 0.0

            dZ = float(ctx.z_np[0, k + 1] - ctx.z_np[0, k])
            p_HO_t = float(ctx.p_HO_ep[k])
            dp_HO = float(ctx.p_HO_ep[k + 1] - ctx.p_HO_ep[k])
            dp_RB = float(ctx.p_RB_ep[k + 1] - ctx.p_RB_ep[k])
            running_q2 += Q * Q * dt

            W_dollar, W_spread, Q, pnl_d_bar, cost_d_bar = self._step_wealth_dual(
                W_dollar, W_spread, Q, v_k, dZ, p_HO_t, dp_HO, dp_RB,
                ctx.beta_ep, ctx.contract_size, dyn.eta, ctx.c_fraction, dt,
            )
            pnl_s_bar = Q * dZ
            logger.add_bar(v_k, pnl_d_bar + cost_d_bar, cost_d_bar, pnl_s_bar)
            if v_k != 0.0:
                trades += 1

        logger.finalize(
            Q_end=Q, W_dollar_end=W_dollar,
            Z_end=float(ctx.z_np[0, K]),
            p_HO_end=float(ctx.p_HO_ep[K]),
            p_RB_end=float(ctx.p_RB_ep[K]),
        )

        J = self._compute_J(W_spread, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(
            W_T_dollar=W_dollar, W_T_spread=W_spread, Q_T=Q,
            running_q2=running_q2, J=J, trades=trades,
            extra={"n_recals": n_recals, "last_gp": gp_idx},
            day_log=logger.records,
        )


class LSTMPolicyStrategy(Strategy):
    """LSTM policy bank with daily recalibration + nearest-grid-point selection.

    Same grid-matching and frozen-beta protocol as SignaturePolicyStrategy,
    but the LSTM receives (z_k, Q_k) at each step instead of precomputed
    log-signature features.  The hidden state is reset at each episode start.
    """
    name = "lstm"

    def __init__(self, bank, grid_points, grid_matrix_std, grid_means,
                 grid_stds):
        self.bank = bank
        self.grid_points = grid_points
        self.grid_matrix_std = grid_matrix_std
        self.grid_means = grid_means
        self.grid_stds = grid_stds

    def rollout(self, ctx, Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                 running_q2_init=0.0, state=None):
        dyn = ctx.dynamics
        K = dyn.K
        dt = dyn.dt

        Q, W_dollar, W_spread, running_q2 = (
            Q_init, W_init_dollar, W_init_spread, running_q2_init,
        )
        trades = 0
        current_date = None
        policy = None
        effective_v_bar = dyn.v_bar * ctx.v_bar_scale
        gp_idx = -1
        n_recals = 0
        logger = DayLogger()

        for k in range(K):
            bar_date = ctx.dates_window[k]

            logger.maybe_close_and_begin(
                date=bar_date, step_in_episode=k, Q=Q, W_dollar=W_dollar,
                Z=float(ctx.z_np[0, k]), p_HO=float(ctx.p_HO_ep[k]),
                p_RB=float(ctx.p_RB_ep[k]), gp=gp_idx,
            )

            if bar_date != current_date:
                current_date = bar_date
                cal = find_most_recent_cal(
                    ctx.cal_by_date, bar_date, ctx.all_dates_sorted,
                )
                if cal is not None:
                    new_gp_idx, _, _ = find_closest_grid_point(
                        cal, self.grid_matrix_std, self.grid_means,
                        self.grid_stds,
                    )
                    decision_overlay = ctx.overlay.evaluate(
                        ctx.z_np[0, :], k,
                        global_bar_idx=ctx.bar_start_global + k,
                    )
                    effective_v_bar = (
                        0.0 if not decision_overlay.trade
                        else dyn.v_bar * decision_overlay.sizing * ctx.v_bar_scale
                    )
                    entry = self.bank.get(new_gp_idx)
                    if entry is not None:
                        policy = entry["policy"]
                        # Reset LSTM hidden state when switching grid point
                        if new_gp_idx != gp_idx:
                            policy.reset(1, device="cpu")
                        gp_idx = new_gp_idx
                    n_recals += 1
                    logger.note_recalibration(new_gp=gp_idx)

            if policy is not None and effective_v_bar > 0:
                z_k = float(ctx.z_np[0, k])
                x_k = torch.tensor([[z_k, Q]], dtype=torch.float64)
                with torch.no_grad():
                    raw_v = policy(x_k)
                v_k = float(torch.clamp(raw_v, -effective_v_bar,
                                         effective_v_bar).item())
                v_k = self._clamp_action(v_k, Q, effective_v_bar, dt, dyn.q_max)
            else:
                v_k = 0.0

            dZ = float(ctx.z_np[0, k + 1] - ctx.z_np[0, k])
            p_HO_t = float(ctx.p_HO_ep[k])
            dp_HO = float(ctx.p_HO_ep[k + 1] - ctx.p_HO_ep[k])
            dp_RB = float(ctx.p_RB_ep[k + 1] - ctx.p_RB_ep[k])
            running_q2 += Q * Q * dt

            W_dollar, W_spread, Q, pnl_d_bar, cost_d_bar = self._step_wealth_dual(
                W_dollar, W_spread, Q, v_k, dZ, p_HO_t, dp_HO, dp_RB,
                ctx.beta_ep, ctx.contract_size, dyn.eta, ctx.c_fraction, dt,
            )
            pnl_s_bar = Q * dZ
            logger.add_bar(v_k, pnl_d_bar + cost_d_bar, cost_d_bar, pnl_s_bar)
            if v_k != 0.0:
                trades += 1

        logger.finalize(
            Q_end=Q, W_dollar_end=W_dollar,
            Z_end=float(ctx.z_np[0, K]),
            p_HO_end=float(ctx.p_HO_ep[K]),
            p_RB_end=float(ctx.p_RB_ep[K]),
        )

        J = self._compute_J(W_spread, Q, running_q2, ctx.alpha_terminal, dyn.phi)
        return RolloutResult(
            W_T_dollar=W_dollar, W_T_spread=W_spread, Q_T=Q,
            running_q2=running_q2, J=J, trades=trades,
            extra={"n_recals": n_recals, "last_gp": gp_idx},
            day_log=logger.records,
        )


# ---------------------------------------------------------------------------
# WalkForwardEvaluator base class
# ---------------------------------------------------------------------------

class WalkForwardEvaluator:
    """Base walk-forward evaluator. Subclasses override `_rollout_episode`
    and `_finalize`.
    """

    def __init__(self, eval_config, dynamics, strategies,
                  signature_bank: SignaturePolicyBank | None = None):
        self.eval_config = eval_config
        self.asset = eval_config.asset
        self.dynamics = dynamics
        self.strategies = strategies
        self.signature_bank = signature_bank

    mode_name: str = "base"

    def _episode_init_state(self) -> dict[str, dict]:
        return {s.name: {} for s in self.strategies}

    def _rollout_episode(self, episode_idx, n_episodes, ctx, carryover) -> dict:
        raise NotImplementedError

    def _finalize(self, rows: list[dict]) -> dict:
        raise NotImplementedError

    # ----- main driver -----
    def run(self) -> dict:
        df, calibrations = self._load_data()
        grid_data, _ = self._load_grid_and_bank()
        dollar_per_unit = self._compute_dollar_per_unit(df)
        spread_context = self._build_spread_context(df, dollar_per_unit, calibrations)

        # Pre-extract raw price arrays + dates
        p_HO_full = df[self.asset.close_a_col].values.astype(np.float64)
        p_RB_full = df[self.asset.close_b_col].values.astype(np.float64)
        lp_a_full = np.log(p_HO_full)
        lp_b_full = np.log(p_RB_full)
        dates_full = df["date_str"].values

        oos_mask = dates_full >= self.eval_config.oos_start
        if not oos_mask.any():
            raise RuntimeError(f"No bars on/after {self.eval_config.oos_start}")
        oos_start_bar = int(np.argmax(oos_mask))
        oos_n_bars = len(p_HO_full) - oos_start_bar

        K = self.dynamics.K
        n_episodes = oos_n_bars // K

        print(f"[eval-v2] mode={self.mode_name}  K={K}  T={self.dynamics.T}")
        print(f"  OOS bars: {oos_n_bars}, non-overlapping episodes: {n_episodes}")
        print(f"  alpha_training={self.dynamics.alpha}  phi={self.dynamics.phi}  "
              f"c={self.dynamics.c}  q_max={self.dynamics.q_max}")
        print(f"  CONTRACT={self.asset.contract_size}  "
              f"c (fractional) = {self.dynamics.c}  "
              f"-> c_dollar at OOS-mean p_HO = "
              f"${self.dynamics.c * dollar_per_unit:.2f}/spread-unit one-way "
              "(time-varying at eval time using actual p_HO at each bar)")

        cal_by_date = {c["date"]: c for c in calibrations}
        cal_lookup_dates = sorted(cal_by_date.keys())
        all_dates_sorted = sorted(set(dates_full))

        grid_points = grid_data["grid_points"]
        grid_matrix = build_grid_matrix(grid_points)
        grid_matrix_std, grid_means, grid_stds = standardise_matrix(grid_matrix)

        dim_n = LOGSIG_DIMS[self.eval_config.N]
        for s in self.strategies:
            if isinstance(s, (SignaturePolicyStrategy, LSTMPolicyStrategy)):
                s.grid_matrix_std = grid_matrix_std
                s.grid_means = grid_means
                s.grid_stds = grid_stds
                s.grid_points = grid_points
                s.dim_n = dim_n

        overlay_name = getattr(self.eval_config, "overlay_name", "none")
        if overlay_name == "segmented_sig":
            from src.risk_overlay import SegmentedSignatureOverlay
            raw_kw = getattr(self.eval_config, "overlay_kwargs", ())
            overlay_kwargs = dict(zip(raw_kw[::2], raw_kw[1::2])) if raw_kw else {}
            # Convert string values to proper types
            for k in ("short_window", "long_window"):
                if k in overlay_kwargs:
                    overlay_kwargs[k] = int(overlay_kwargs[k])
            for k in ("threshold", "sizing_when_blocked"):
                if k in overlay_kwargs:
                    overlay_kwargs[k] = float(overlay_kwargs[k])
            if "require_d_positive" in overlay_kwargs:
                overlay_kwargs["require_d_positive"] = str(overlay_kwargs["require_d_positive"]).lower() in ("true", "1", "yes")
            overlay = SegmentedSignatureOverlay(
                lp_a_full=lp_a_full,
                lp_b_full=lp_b_full,
                **overlay_kwargs,
            )
            print(f"  Overlay: segmented_sig (short_window={overlay.short_window}, "
                  f"long_window={overlay.long_window}, threshold={overlay.threshold}, "
                  f"require_d={overlay.require_d_positive})")
        else:
            overlay = get_overlay(overlay_name)

        carryover = self._episode_init_state()
        rows = []

        prev_beta_ep: float | None = None
        for w_idx in range(n_episodes):
            bar_start = oos_start_bar + w_idx * K
            bar_end = bar_start + K + 1
            if bar_end > len(p_HO_full):
                break

            # 1. Find the calibration to FREEZE for this episode (most recent
            #    calibration on or before the episode's start date)
            ep_start_date = str(dates_full[bar_start])
            beta_ep, alpha_ep = self._find_calibration_for_episode(
                cal_by_date, cal_lookup_dates, ep_start_date,
            )

            # 2. Build the frozen-spread for this episode
            #    Z_t = log p_HO[t] - α_ep - β_ep · log p_RB[t]
            slc = slice(bar_start, bar_end)
            z_episode = lp_a_full[slc] - alpha_ep - beta_ep * lp_b_full[slc]
            p_HO_ep = p_HO_full[slc]
            p_RB_ep = p_RB_full[slc]
            dates_window = dates_full[slc]
            first_date = dates_window[0]
            last_date = dates_window[-2]  # last bar where v can be set

            ctx = RolloutContext(
                z_np=z_episode.reshape(1, -1),
                p_HO_ep=p_HO_ep,
                p_RB_ep=p_RB_ep,
                beta_ep=beta_ep,
                alpha_ep=alpha_ep,
                contract_size=self.asset.contract_size,
                c_fraction=self.dynamics.c,
                dates_window=dates_window,
                bar_start_global=int(bar_start),
                cal_by_date=cal_by_date,
                all_dates_sorted=all_dates_sorted,
                overlay=overlay,
                dynamics=self.dynamics,
                alpha_terminal=0.0,  # subclass overrides
            )

            row = self._rollout_episode(
                w_idx, n_episodes, ctx, carryover,
                prev_beta_ep=prev_beta_ep,
            )
            row["window"] = w_idx
            row["date_start"] = str(first_date)
            row["date_end"] = str(last_date)
            row["bar_start"] = int(bar_start)
            row["K"] = int(K)
            row["beta_ep"] = float(beta_ep)
            row["alpha_ep"] = float(alpha_ep)
            rows.append(row)

            if w_idx % 10 == 0 or w_idx == n_episodes - 1:
                pre = " | ".join(
                    f"{s.name}_$={row.get(f'{s.name}_W_T_dollar', 0):+.0f}"
                    for s in self.strategies
                )
                print(f"  episode {w_idx:3d}/{n_episodes} ({first_date}-{last_date}): "
                      f"β={beta_ep:+.3f} | {pre}")

            prev_beta_ep = beta_ep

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
        result["accounting"] = "mark_to_market_dollar_v2"  # marker for analysis tooling
        return result

    @staticmethod
    def _find_calibration_for_episode(
        cal_by_date: dict[str, dict],
        cal_dates_sorted: list[str],
        ep_start_date: str,
    ) -> tuple[float, float]:
        """Most recent (β, α) on or BEFORE the episode start date."""
        # Binary search would be cleaner; this is fast enough for 640 episodes.
        chosen = None
        for d in cal_dates_sorted:
            if d <= ep_start_date:
                chosen = d
            else:
                break
        if chosen is None:
            chosen = cal_dates_sorted[0]
        cal = cal_by_date[chosen]
        beta = float(cal.get("hedge_ratio", 1.0))
        alpha = cal.get("alpha_kalman")
        alpha = float(alpha) if alpha is not None else 0.0
        return beta, alpha

    # ----- data loading -----
    def _load_data(self) -> tuple[pd.DataFrame, list[dict]]:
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
        calibrations = (
            cal_data if isinstance(cal_data, list)
            else cal_data.get("calibrations", cal_data)
        )
        return df, calibrations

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

        # Load LSTM bank if any strategy needs it
        for s in self.strategies:
            if isinstance(s, LSTMPolicyStrategy) and not s.bank.is_available():
                lstm_runs = getattr(cfg, 'lstm_runs_root', None) or cfg.runs_root
                s.bank.load_all(
                    runs_root=lstm_runs,
                    features_root=cfg.features_root,
                    grid_points=grid_data["grid_points"],
                    seeds=sorted(cfg.seeds),
                    N=cfg.N,
                    hidden=cfg.hidden,
                    windows=list(cfg.windows),
                    run_id_prefix=cfg.run_id_prefix,
                    feature_id_prefix=cfg.feature_id_prefix or cfg.run_id_prefix,
                )

        return grid_data, "none"

    def _compute_dollar_per_unit(self, df: pd.DataFrame) -> float:
        asset = self.asset
        oos_mask = df["date_str"] >= self.eval_config.oos_start
        if asset.dollar_per_unit_override is not None:
            return float(asset.dollar_per_unit_override)
        return float(df.loc[oos_mask, asset.close_a_col].mean()) * asset.contract_size

    def _build_spread_context(self, df: pd.DataFrame, dollar_per_unit: float,
                                calibrations: list[dict]) -> dict:
        asset = self.asset
        oos_mask = df["date_str"] >= self.eval_config.oos_start
        cal_oos = [c for c in calibrations if c["date"] >= self.eval_config.oos_start]
        beta_oos = np.array([float(c.get("hedge_ratio", 1.0)) for c in cal_oos])
        return {
            "asset_class": asset.asset_class,
            "pair_name": asset.pair_name,
            "contract_size": asset.contract_size,
            "hedge_ratio_method": "rolling_kalman_frozen_per_episode",
            "hedge_ratio_oos_mean": round(float(beta_oos.mean()), 6) if len(beta_oos) else 0.0,
            "hedge_ratio_oos_std": round(float(beta_oos.std()), 6) if len(beta_oos) else 0.0,
            "hedge_ratio_oos_min": round(float(beta_oos.min()), 6) if len(beta_oos) else 0.0,
            "hedge_ratio_oos_max": round(float(beta_oos.max()), 6) if len(beta_oos) else 0.0,
            "n_calibrations_oos": int(len(cal_oos)),
            "dollar_per_spread_unit": round(dollar_per_unit, 0),
            "c_fraction": float(self.dynamics.c),
            "c_dollar_at_mean_p_HO_one_way": round(self.dynamics.c * dollar_per_unit, 4),
            "cost_model": "time_varying: c_dollar_t = c * p_HO_t * CONTRACT",
        }


# ---------------------------------------------------------------------------
# Episodic evaluator: Q/W reset per episode, alpha at every episode end
# ---------------------------------------------------------------------------

class EpisodicEvaluator(WalkForwardEvaluator):
    mode_name = "episodic"

    def _rollout_episode(self, episode_idx, n_episodes, ctx, carryover, *,
                          prev_beta_ep):
        ctx = RolloutContext(**{**ctx.__dict__, "alpha_terminal": self.dynamics.alpha})
        row: dict = {}
        for s in self.strategies:
            state = carryover.get(s.name, {})
            r = s.rollout(
                ctx,
                Q_init=0.0, W_init_dollar=0.0, W_init_spread=0.0,
                running_q2_init=0.0, state=state,
            )
            row[f"{s.name}_W_T_dollar"] = float(r.W_T_dollar)
            row[f"{s.name}_W_T_spread"] = float(r.W_T_spread)
            row[f"{s.name}_Q_T"] = float(r.Q_T)
            row[f"{s.name}_running_q2"] = float(r.running_q2)
            row[f"{s.name}_J"] = float(r.J)
            row[f"{s.name}_penalty_terminal"] = float(self.dynamics.alpha * r.Q_T * r.Q_T)
            row[f"{s.name}_penalty_running"] = float(self.dynamics.phi * r.running_q2)
            row[f"{s.name}_trades"] = int(r.trades)
            row[f"{s.name}_day_log"] = r.day_log
            if r.extra:
                row[f"{s.name}_extra"] = r.extra
            # Backward-compat alias so the analysis script can still read W_T:
            row[f"{s.name}_W_T"] = float(r.W_T_dollar)
        return row

    def _finalize(self, rows: list[dict]) -> dict:
        from scripts.training.episodic_stats import compute_episodic_summary
        return compute_episodic_summary(rows, [s.name for s in self.strategies])


# ---------------------------------------------------------------------------
# Carry-forward evaluator: Q/W persist, alpha only at the very final end,
# rebalancing cost charged at episode boundaries when β changes.
# ---------------------------------------------------------------------------

class CarryForwardEvaluator(WalkForwardEvaluator):
    mode_name = "carryforward"

    def __init__(self, *args, inventory_decay_lambda: float = 0.0,
                 momentum_window: int = 0, momentum_threshold: float = 0.0,
                 vol_target: float = 0.0, vol_lookback: int = 0,
                 var_budget: float = 0.0, var_lookback: int = 0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self._Q: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        self._W_dollar: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        self._W_spread: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        self._rq2: dict[str, float] = {s.name: 0.0 for s in self.strategies}
        # Carry-forward overlays (opt-in, all default off)
        self.inventory_decay_lambda = inventory_decay_lambda
        self.momentum_window = momentum_window
        self.momentum_threshold = momentum_threshold
        self.vol_target = vol_target        # target episode-return vol (0 = off)
        self.vol_lookback = vol_lookback    # episodes for realized vol (0 = auto)
        self.var_budget = var_budget        # max acceptable 95th pctile loss (0 = off)
        self.var_lookback = var_lookback    # episodes for historical VaR (0 = auto)
        self._ep_W_history: dict[str, list[float]] = {s.name: [] for s in self.strategies}

    def _rollout_episode(self, episode_idx, n_episodes, ctx, carryover, *,
                          prev_beta_ep):
        import math as _math
        is_final = (episode_idx == n_episodes - 1)
        alpha_terminal = self.dynamics.alpha if is_final else 0.0

        d_beta = (ctx.beta_ep - prev_beta_ep) if prev_beta_ep is not None else 0.0

        # Rebalancing cost — full c, time-varying, evaluated at the actual price
        # at the episode start. The trade is |Q · Δβ| RB contracts, but we
        # charge it at the spread-unit one-way cost to be conservative and
        # consistent with how trading costs work inside the episode (the
        # training-time c was estimated as the all-in HO/RB market cost, so
        # using full c here matches that estimate).
        p_HO_at_boundary = float(ctx.p_HO_ep[0])  # actual price at episode start
        c_dollar_t = self.dynamics.c * p_HO_at_boundary * self.asset.contract_size

        row = {"is_final": is_final, "delta_beta": float(d_beta)}
        for s in self.strategies:
            state = carryover.get(s.name, {})
            Q_in = self._Q[s.name]
            W_dollar_in = self._W_dollar[s.name]
            W_spread_in = self._W_spread[s.name]
            rq2_in = self._rq2[s.name]

            # --- Risk overlays: momentum filter + vol targeting ---
            vbs = 1.0

            # Momentum filter: scale v_bar when rolling Sharpe is negative
            if self.momentum_window > 0 and len(self._ep_W_history[s.name]) >= self.momentum_window:
                recent = self._ep_W_history[s.name][-self.momentum_window:]
                arr = np.array(recent)
                roll_sharpe = float(arr.mean() / (arr.std() + 1e-10))
                if roll_sharpe < self.momentum_threshold:
                    vbs *= 0.5 if roll_sharpe > -0.5 else 0.1
                row[f"{s.name}_momentum_sharpe"] = round(roll_sharpe, 4)

            # Vol targeting: scale v_bar by target_vol / realized_vol
            if self.vol_target > 0:
                vl = self.vol_lookback if self.vol_lookback > 0 else max(self.momentum_window, 5)
                if len(self._ep_W_history[s.name]) >= vl:
                    recent_vol = self._ep_W_history[s.name][-vl:]
                    realized_vol = float(np.std(recent_vol))
                    if realized_vol > 1e-6:
                        vol_scale = min(2.0, self.vol_target / realized_vol)
                        vbs *= vol_scale
                        row[f"{s.name}_realized_vol"] = round(realized_vol, 2)
                        row[f"{s.name}_vol_scale"] = round(vol_scale, 4)

            # Historical VaR: scale down when 95th-pctile loss exceeds budget
            if self.var_budget > 0:
                vl_var = self.var_lookback if self.var_lookback > 0 else max(self.momentum_window, 10)
                if len(self._ep_W_history[s.name]) >= vl_var:
                    recent_hist = self._ep_W_history[s.name][-vl_var:]
                    hist_var_95 = float(-np.percentile(recent_hist, 5))  # 5th pctile of returns = 95% VaR
                    if hist_var_95 > self.var_budget and hist_var_95 > 1e-6:
                        var_scale = self.var_budget / hist_var_95
                        vbs *= min(1.0, var_scale)
                        row[f"{s.name}_hist_var_95"] = round(hist_var_95, 2)
                        row[f"{s.name}_var_scale"] = round(var_scale, 4)

            vbs = max(0.05, min(2.0, vbs))  # clamp to [0.05, 2.0]
            row[f"{s.name}_v_bar_scale"] = round(vbs, 4)

            ctx_s = RolloutContext(**{
                **ctx.__dict__,
                "alpha_terminal": alpha_terminal,
                "v_bar_scale": vbs,
            })

            # Rebalancing cost when β changes between episodes
            #   |Q · Δβ| spread units of RB-leg trading at full c, current price
            rebal_cost = abs(Q_in * d_beta) * c_dollar_t
            W_dollar_in_after_rebal = W_dollar_in - rebal_cost

            r = s.rollout(
                ctx_s,
                Q_init=Q_in,
                W_init_dollar=W_dollar_in_after_rebal,
                W_init_spread=W_spread_in,
                running_q2_init=rq2_in,
                state=state,
            )
            self._Q[s.name] = r.Q_T
            self._W_dollar[s.name] = r.W_T_dollar
            self._W_spread[s.name] = r.W_T_spread
            self._rq2[s.name] = r.running_q2

            ep_W_dollar = r.W_T_dollar - W_dollar_in_after_rebal
            ep_W_spread = r.W_T_spread - W_spread_in

            # Track episode return for momentum filter
            self._ep_W_history[s.name].append(ep_W_dollar)

            # --- Inventory decay: force partial liquidation at episode boundary ---
            if self.inventory_decay_lambda > 0 and not is_final:
                Q_old = self._Q[s.name]
                Q_new = Q_old * _math.exp(-self.inventory_decay_lambda)
                decay_amount = abs(Q_old - Q_new)
                decay_cost = decay_amount * c_dollar_t
                self._Q[s.name] = Q_new
                self._W_dollar[s.name] -= decay_cost
                row[f"{s.name}_decay_cost_dollar"] = float(decay_cost)
                row[f"{s.name}_Q_after_decay"] = round(float(Q_new), 6)

            # Use self._W_dollar / self._Q which reflect any post-rollout decay
            row[f"{s.name}_W_cumulative"] = float(self._W_dollar[s.name])  # PRIMARY: $
            row[f"{s.name}_W_episode"] = float(ep_W_dollar)                # PRIMARY: $
            row[f"{s.name}_W_spread_cumulative"] = float(r.W_T_spread)     # diagnostic
            row[f"{s.name}_W_spread_episode"] = float(ep_W_spread)
            row[f"{s.name}_Q_T"] = float(self._Q[s.name])
            row[f"{s.name}_J_episode_only"] = float(
                ep_W_spread - self.dynamics.phi * (r.running_q2 - rq2_in),
            )
            row[f"{s.name}_trades"] = int(r.trades)
            row[f"{s.name}_rebal_cost_dollar"] = float(rebal_cost)
            row[f"{s.name}_day_log"] = r.day_log
            if r.extra:
                row[f"{s.name}_extra"] = r.extra
            if is_final:
                row[f"{s.name}_J_final"] = float(r.J)
                row[f"{s.name}_penalty_terminal_final"] = float(self.dynamics.alpha * r.Q_T * r.Q_T)
                row[f"{s.name}_penalty_running_total"] = float(self.dynamics.phi * r.running_q2)
        return row

    def _finalize(self, rows: list[dict]) -> dict:
        from scripts.training.episodic_stats import compute_carryforward_summary
        return compute_carryforward_summary(rows, [s.name for s in self.strategies])
