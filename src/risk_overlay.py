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

    def evaluate(self, spread: np.ndarray, window_start: int,
                 global_bar_idx: int | None = None) -> OverlayDecision:
        return OverlayDecision(trade=True, sizing=1.0, info={"variant": "none"})


class RhoGateOverlay:
    """Variant B: Hard block if pre-window AR(1) rho >= threshold."""
    name = "rho_gate"

    def __init__(self, lookback: int = 60, threshold: float = 1.0):
        self.lookback = lookback
        self.threshold = threshold

    def evaluate(self, spread: np.ndarray, window_start: int,
                 global_bar_idx: int | None = None) -> OverlayDecision:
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

    def evaluate(self, spread: np.ndarray, window_start: int,
                 global_bar_idx: int | None = None) -> OverlayDecision:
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
# Segmented signature computation (Guo et al. 2025)
# ---------------------------------------------------------------------------

def _levy_area_discrete(x1: np.ndarray, x2: np.ndarray) -> float:
    """Signed Lévy area of a 2D discrete path via Shoelace formula.

    For centered coordinates u_i = x1_i - x1_0, v_i = x2_i - x2_0:
        A = (1/2) * sum_i (u_i * v_{i+1} - u_{i+1} * v_i)

    Parameters
    ----------
    x1, x2 : 1D arrays of equal length (>= 2)

    Returns
    -------
    Signed Lévy area (float).
    """
    u = x1 - x1[0]
    v = x2 - x2[0]
    return 0.5 * float(np.sum(u[:-1] * v[1:] - u[1:] * v[:-1]))


def _find_chord_crossings(x1: np.ndarray, x2: np.ndarray) -> list[int]:
    """Find indices where the 2D path crosses its chord.

    The chord is the straight line from (x1[0], x2[0]) to (x1[-1], x2[-1]).
    A crossing occurs between index k and k+1 when the signed distance
    to the chord changes sign.

    Returns list of crossing indices (the index of the bar BEFORE the crossing).
    """
    # Direction vector of the chord
    dx = x1[-1] - x1[0]
    dy = x2[-1] - x2[0]

    # Signed distance from each point to the chord line
    # d_k = dx * (x2_k - x2_0) - dy * (x1_k - x1_0)
    d = dx * (x2 - x2[0]) - dy * (x1 - x1[0])

    crossings = []
    for k in range(len(d) - 1):
        if d[k] * d[k + 1] < 0:  # sign change
            crossings.append(k)
    return crossings


def compute_segmented_signature(x1: np.ndarray, x2: np.ndarray) -> float:
    """Segmented signature C^{(1,2)} — sum of |Lévy area| over chord segments.

    Following Guo et al. (2025): split the path at chord crossings, compute
    the absolute Lévy area of each segment, sum them.

    Parameters
    ----------
    x1, x2 : 1D arrays of equal length (>= 2), typically log-prices.

    Returns
    -------
    C >= 0 (float).  Measures path interactivity / complexity.
    """
    if len(x1) < 3:
        return 0.0

    crossings = _find_chord_crossings(x1, x2)

    # Build segment boundaries: [0, cross_0+1, cross_1+1, ..., len-1]
    boundaries = [0]
    for c in crossings:
        # The crossing is between c and c+1; the new segment starts at c+1
        boundaries.append(c + 1)
    boundaries.append(len(x1) - 1)

    # Remove duplicates and ensure sorted
    boundaries = sorted(set(boundaries))

    C = 0.0
    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        if b - a < 2:
            continue  # need at least 2 points for area
        seg_x1 = x1[a : b + 1]
        seg_x2 = x2[a : b + 1]
        C += abs(_levy_area_discrete(seg_x1, seg_x2))

    return C


def compute_covariation_increments(x1: np.ndarray, x2: np.ndarray) -> float:
    """Covariation of increments D^{(1,2)} = 0.5 * Δx1 * Δx2.

    Parameters
    ----------
    x1, x2 : 1D arrays of equal length (>= 2), typically log-prices.

    Returns
    -------
    D (float).  Positive = both moved same direction, negative = opposite.
    """
    return 0.5 * float((x1[-1] - x1[0]) * (x2[-1] - x2[0]))


# ---------------------------------------------------------------------------
# Segmented signature overlay (Guo et al. 2025 filter)
# ---------------------------------------------------------------------------

class SegmentedSignatureOverlay:
    """Variant D: Guo et al. segmented signature + covariation filter.

    Operates on the RAW 2D price path (log HO, log RB), not the 1D spread.
    This captures pair-level interaction that the spread collapses away.

    Filter logic (evaluated at each recalibration point):
      1. Compute segmented signature C over a short lookback window
      2. Compute covariation of increments D over the same window
      3. Compare C to its rolling historical mean over a longer window
      4. TRADE if C < threshold * hist_mean(C) AND D > 0
         REDUCE/BLOCK otherwise

    The intuition: C small = assets are linearly aligned (good for
    mean-reversion); D > 0 = assets moving together (spread deviation
    is temporary, not a regime break).

    Parameters
    ----------
    lp_a_full : Full OOS log-price array for asset A (e.g., log HO)
    lp_b_full : Full OOS log-price array for asset B (e.g., log RB)
    short_window : Window for C/D computation (bars)
    long_window : Window for rolling mean of C (bars)
    threshold : C < threshold * rolling_mean(C) triggers trade
    require_d_positive : If True, also require D > 0
    block_mode : "hard" = block entirely, "soft" = scale v_bar by sizing_when_blocked
    sizing_when_blocked : v_bar multiplier when filter says don't trade (soft mode)
    """
    name = "segmented_sig"

    def __init__(
        self,
        lp_a_full: np.ndarray,
        lp_b_full: np.ndarray,
        short_window: int = 60,
        long_window: int = 500,
        threshold: float = 1.0,
        require_d_positive: bool = True,
        block_mode: str = "soft",
        sizing_when_blocked: float = 0.3,
    ):
        self.lp_a = lp_a_full
        self.lp_b = lp_b_full
        self.short_window = short_window
        self.long_window = long_window
        self.threshold = threshold
        self.require_d_positive = require_d_positive
        self.block_mode = block_mode
        self.sizing_when_blocked = sizing_when_blocked

        # Precompute rolling C for the entire series (avoids repeated work)
        self._rolling_C = self._precompute_rolling_C()

    def _precompute_rolling_C(self) -> np.ndarray:
        """Compute segmented signature C at every bar using short_window."""
        n = len(self.lp_a)
        C_arr = np.full(n, np.nan)
        for k in range(self.short_window, n):
            a_win = self.lp_a[k - self.short_window : k + 1]
            b_win = self.lp_b[k - self.short_window : k + 1]
            C_arr[k] = compute_segmented_signature(a_win, b_win)
        return C_arr

    def evaluate(self, spread: np.ndarray, window_start: int,
                 global_bar_idx: int | None = None) -> OverlayDecision:
        """Evaluate the Guo filter at the given bar.

        Parameters
        ----------
        spread : Episode spread array (unused — kept for interface compat)
        window_start : Bar index within episode (unused)
        global_bar_idx : Bar index in the FULL OOS price array.  This is
            required for the segmented signature overlay because C is
            computed from the full price arrays, not the episode spread.
            If None, falls back to trade=True (no filtering).
        """
        if global_bar_idx is None or global_bar_idx < self.short_window:
            return OverlayDecision(
                trade=True, sizing=1.0,
                info={"variant": "segmented_sig", "reason": "insufficient_data"},
            )

        # Current C value
        C_now = self._rolling_C[global_bar_idx]
        if not np.isfinite(C_now):
            return OverlayDecision(
                trade=True, sizing=1.0,
                info={"variant": "segmented_sig", "reason": "C_not_finite"},
            )

        # Rolling mean of C over long window (causal: only past bars)
        lb_start = max(self.short_window, global_bar_idx - self.long_window)
        C_history = self._rolling_C[lb_start : global_bar_idx + 1]
        C_history = C_history[np.isfinite(C_history)]
        if len(C_history) < 10:
            return OverlayDecision(
                trade=True, sizing=1.0,
                info={"variant": "segmented_sig", "reason": "insufficient_history"},
            )
        C_mean = float(np.mean(C_history))

        # D: covariation of increments over short window
        a_win = self.lp_a[global_bar_idx - self.short_window : global_bar_idx + 1]
        b_win = self.lp_b[global_bar_idx - self.short_window : global_bar_idx + 1]
        D = compute_covariation_increments(a_win, b_win)

        # Filter decision
        c_pass = C_now < self.threshold * C_mean if C_mean > 1e-15 else True
        d_pass = D > 0 if self.require_d_positive else True
        filter_pass = c_pass and d_pass

        if filter_pass:
            sizing = 1.0
            trade = True
        elif self.block_mode == "hard":
            sizing = 0.0
            trade = False
        else:  # soft
            sizing = self.sizing_when_blocked
            trade = True

        return OverlayDecision(
            trade=trade,
            sizing=sizing,
            info={
                "variant": "segmented_sig",
                "C": round(C_now, 8),
                "C_mean": round(C_mean, 8),
                "C_ratio": round(C_now / C_mean, 4) if C_mean > 1e-15 else None,
                "D": round(D, 8),
                "c_pass": c_pass,
                "d_pass": d_pass,
                "filter_pass": filter_pass,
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
    "segmented_sig": SegmentedSignatureOverlay,
}


def get_overlay(name: str, **kwargs):
    """Factory: get an overlay instance by name.

    Note: SegmentedSignatureOverlay requires lp_a_full and lp_b_full kwargs.
    """
    if name not in OVERLAYS:
        raise ValueError(f"Unknown overlay '{name}'. Choose from: {list(OVERLAYS.keys())}")
    return OVERLAYS[name](**kwargs)
