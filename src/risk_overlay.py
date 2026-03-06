"""Risk overlay module for walk-forward backtest.

Three variants selectable via --overlay CLI flag:

  A  none            No overlay. Full position on all windows.
  B  rho_gate        Hard block if pre-window AR(1) rho_OLS >= 1.0.
  C  streamlined     Rho gate + continuous sizing (stationarity ramp,
                     mean-reversion strength, volatility stability).

All overlays compute their signals from the spread data alone (no external
calibration files needed), using a lookback window ending at window_start.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OverlayDecision:
    """Outcome of an overlay evaluation for a single walk-forward window."""
    trade: bool           # False = skip this window (use no-trade baseline)
    sizing: float         # [0, 1] multiplier on v_bar
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Signal estimators (work on raw spread array)
# ---------------------------------------------------------------------------

def _estimate_rho_ols(z: np.ndarray) -> float:
    """AR(1) OLS coefficient: z[t+1] = a + rho*z[t] + eps.

    Exact discrete OU: identical to what historical_calibrate.py produces.
    """
    if len(z) < 5:
        return 0.0
    x = z[:-1]
    y = z[1:]
    x_dm = x - x.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-30:
        return 0.0
    return float(x_dm @ (y - y.mean()) / denom)


def _estimate_hurst_variogram(z: np.ndarray,
                               lags: tuple[int, ...] = (1, 2, 4, 8, 16)) -> float:
    """Quick variogram-based Hurst estimator.

    Fits  log E[|z(t+tau) - z(t)|^2]  ~  2H * log(tau) + const
    and returns H = slope / 2.
    """
    n = len(z)
    log_lags = []
    log_vars = []
    for tau in lags:
        if tau >= n - 1:
            continue
        increments = z[tau:] - z[:-tau]
        var = np.mean(increments ** 2)
        if var > 1e-30:
            log_lags.append(np.log(tau))
            log_vars.append(np.log(var))

    if len(log_lags) < 2:
        return 0.5  # fallback: Brownian motion

    # OLS fit: log_var = slope * log_lag + intercept
    x = np.array(log_lags)
    y = np.array(log_vars)
    x_dm = x - x.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-30:
        return 0.5
    slope = float(x_dm @ (y - y.mean()) / denom)
    H = np.clip(slope / 2.0, 0.01, 0.99)
    return float(H)


def _rolling_vol_ratio(z: np.ndarray, short_window: int = 20) -> float:
    """Ratio of recent volatility to full-sample volatility.

    > 1 means vol is expanding (reduce size), < 1 means contracting.
    """
    if len(z) < short_window + 5:
        return 1.0
    dz = np.diff(z)
    vol_full = np.std(dz)
    vol_short = np.std(dz[-short_window:])
    if vol_full < 1e-12:
        return 1.0
    return float(vol_short / vol_full)


def _get_lookback_data(spread: np.ndarray, window_start: int,
                       lookback: int) -> np.ndarray:
    """Extract lookback data before window_start."""
    start = max(0, window_start - lookback)
    return spread[start:window_start]


# ---------------------------------------------------------------------------
# Overlay classes
# ---------------------------------------------------------------------------

class NoOverlay:
    """Variant A: No overlay. Full position on all windows."""
    name = "none"

    def evaluate(self, spread: np.ndarray, window_start: int) -> OverlayDecision:
        return OverlayDecision(trade=True, sizing=1.0, info={"variant": "none"})


class RhoGateOverlay:
    """Variant B: Hard block if pre-window AR(1) rho >= threshold."""
    name = "rho_gate"

    def __init__(self, lookback: int = 60, threshold: float = 1.0):
        self.lookback = lookback
        self.threshold = threshold

    def evaluate(self, spread: np.ndarray, window_start: int) -> OverlayDecision:
        z = _get_lookback_data(spread, window_start, self.lookback)
        if len(z) < 10:
            return OverlayDecision(trade=True, sizing=1.0,
                                   info={"variant": "rho_gate", "rho_ols": None,
                                         "reason": "insufficient_data"})

        rho = _estimate_rho_ols(z)
        blocked = rho >= self.threshold
        return OverlayDecision(
            trade=not blocked,
            sizing=0.0 if blocked else 1.0,
            info={"variant": "rho_gate", "rho_ols": round(rho, 6),
                  "blocked": blocked},
        )


class StreamlinedOverlay:
    """Variant C: Rho gate + continuous 3-signal sizing.

    Hard gate: rho_ols >= 1.0  ->  block.
    Soft sizing (multiplicative, clipped to [0.05, 1.0]):
      - Stationarity:  clip((1 - rho) / ramp_width, 0.10, 1.0)
      - Mean-reversion: clip((H_threshold - H) / 0.10, 0.10, 1.0)
      - Vol stability:  min(1.0, 1.0 / vol_ratio)  (penalise vol expansion)
    """
    name = "streamlined"

    def __init__(self, lookback: int = 60, rho_threshold: float = 1.0,
                 ramp_width: float = 0.10, H_threshold: float = 0.55):
        self.lookback = lookback
        self.rho_threshold = rho_threshold
        self.ramp_width = ramp_width
        self.H_threshold = H_threshold

    def evaluate(self, spread: np.ndarray, window_start: int) -> OverlayDecision:
        z = _get_lookback_data(spread, window_start, self.lookback)
        if len(z) < 10:
            return OverlayDecision(trade=True, sizing=1.0,
                                   info={"variant": "streamlined",
                                         "reason": "insufficient_data"})

        rho = _estimate_rho_ols(z)

        # Hard gate
        if rho >= self.rho_threshold:
            return OverlayDecision(
                trade=False, sizing=0.0,
                info={"variant": "streamlined", "rho_ols": round(rho, 6),
                      "blocked": True},
            )

        # Soft signals
        s_stat = float(np.clip((1.0 - rho) / self.ramp_width, 0.10, 1.0))

        H = _estimate_hurst_variogram(z)
        s_mr = float(np.clip((self.H_threshold - H) / 0.10, 0.10, 1.0))

        vr = _rolling_vol_ratio(z)
        s_vol = float(min(1.0, 1.0 / max(vr, 0.01)))

        sizing = float(np.clip(s_stat * s_mr * s_vol, 0.05, 1.0))

        return OverlayDecision(
            trade=True, sizing=sizing,
            info={
                "variant": "streamlined",
                "rho_ols": round(rho, 6),
                "H_variogram": round(H, 4),
                "vol_ratio": round(vr, 4),
                "s_stationarity": round(s_stat, 4),
                "s_mean_reversion": round(s_mr, 4),
                "s_vol_stability": round(s_vol, 4),
                "sizing": round(sizing, 4),
            },
        )


# ---------------------------------------------------------------------------
# Registry & factory
# ---------------------------------------------------------------------------

OVERLAYS: dict[str, type] = {
    "none": NoOverlay,
    "rho_gate": RhoGateOverlay,
    "streamlined": StreamlinedOverlay,
}


def get_overlay(name: str, **kwargs):
    """Factory: get an overlay instance by name."""
    if name not in OVERLAYS:
        raise ValueError(f"Unknown overlay '{name}'. Choose from: {list(OVERLAYS.keys())}")
    return OVERLAYS[name](**kwargs)
