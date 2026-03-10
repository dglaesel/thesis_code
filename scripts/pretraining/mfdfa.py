"""Multifractal Detrended Fluctuation Analysis (MF-DFA).

Determines whether a time series is monofractal (single H sufficient)
or multifractal (single H inadequate) by computing the generalized
Hurst exponent h(q) across moment orders q.

Reference:
    Kantelhardt, J. W. et al. (2002). Multifractal detrended fluctuation
    analysis of nonstationary time series. *Physica A*, 316(1-4), 87-114.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import MFDFAResult

logger = logging.getLogger(__name__)


class MFDFA:
    """Multifractal Detrended Fluctuation Analysis.

    Args:
        q_range: Range of moment orders (min_q, max_q).
        n_q: Number of q values (linearly spaced).
        scales: Explicit scale array; if None, auto-determined.
        poly_order: Detrending polynomial order (1=linear, 2=quadratic).
        min_scale: Minimum segment length.
        max_scale_frac: Maximum scale as fraction of series length.
    """

    def __init__(
        self,
        q_range: Tuple[float, float] = (-5.0, 5.0),
        n_q: int = 41,
        scales: Optional[np.ndarray] = None,
        poly_order: int = 2,
        min_scale: int = 10,
        max_scale_frac: float = 0.25,
    ) -> None:
        self.q_range = q_range
        self.n_q = n_q
        self.scales = scales
        self.poly_order = poly_order
        self.min_scale = min_scale
        self.max_scale_frac = max_scale_frac

    def _compute_profile(self, x: np.ndarray) -> np.ndarray:
        """Compute cumulative deviation (profile) Y(i) = sum(x_k - <x>)."""
        return np.cumsum(x - np.mean(x))

    def _segment_variance(
        self,
        Y: np.ndarray,
        s: int,
    ) -> np.ndarray:
        """Compute detrended variance F^2(v, s) for all segments.

        Args:
            Y: Profile (cumulative sum).
            s: Segment length.

        Returns:
            Array of variances, shape (2 * N_s,).
        """
        N = len(Y)
        N_s = N // s

        variances = np.empty(2 * N_s)

        # Forward segments
        for v in range(N_s):
            start = v * s
            segment = Y[start: start + s]
            t = np.arange(s, dtype=np.float64)
            coeffs = np.polyfit(t, segment, self.poly_order)
            trend = np.polyval(coeffs, t)
            variances[v] = float(np.mean((segment - trend) ** 2))

        # Backward segments (from the end)
        for v in range(N_s):
            start = N - (v + 1) * s
            segment = Y[start: start + s]
            t = np.arange(s, dtype=np.float64)
            coeffs = np.polyfit(t, segment, self.poly_order)
            trend = np.polyval(coeffs, t)
            variances[N_s + v] = float(np.mean((segment - trend) ** 2))

        return variances

    def _fluctuation_function(
        self,
        variances: np.ndarray,
        q: float,
    ) -> float:
        """Compute q-th order fluctuation function F_q(s).

        F_q(s) = { (1/2N_s) sum [F^2(v,s)]^{q/2} }^{1/q}   for q != 0
        F_0(s) = exp{ (1/4N_s) sum ln[F^2(v,s)] }            for q = 0
        """
        # Filter out zero/negative variances to avoid log/power issues
        pos_var = variances[variances > 0]
        if len(pos_var) == 0:
            return np.nan

        n_seg = len(pos_var)

        if abs(q) < 1e-10:
            # q = 0: geometric mean
            return float(np.exp(0.5 * np.mean(np.log(pos_var))))
        else:
            # General q
            fq = float(np.mean(pos_var ** (q / 2.0))) ** (1.0 / q)
            return fq

    def fit(self, x: np.ndarray) -> MFDFAResult:
        """Run MF-DFA on time series x.

        Args:
            x: 1D array of returns (or any stationary-ish series).

        Returns:
            MFDFAResult with generalized Hurst exponents and diagnostics.
        """
        x = np.asarray(x, dtype=np.float64)
        N = len(x)
        if N < 100:
            raise ValueError(f"Need at least 100 observations, got {N}")

        # Compute profile
        Y = self._compute_profile(x)

        # Determine scales
        if self.scales is not None:
            scales = np.asarray(self.scales, dtype=int)
        else:
            max_scale = int(N * self.max_scale_frac)
            if max_scale < self.min_scale * 2:
                max_scale = self.min_scale * 2
            scales = np.unique(
                np.logspace(
                    np.log10(self.min_scale), np.log10(max_scale), 30
                ).astype(int)
            )

        # Filter valid scales
        scales = scales[(scales >= self.min_scale) & (scales <= N // 2)]
        if len(scales) < 4:
            raise ValueError(
                f"Only {len(scales)} valid scales for N={N}. "
                f"Reduce min_scale or increase data length."
            )

        # q values
        q_values = np.linspace(self.q_range[0], self.q_range[1], self.n_q)
        # Ensure q=2 is included
        if 2.0 not in q_values:
            q_values = np.sort(np.append(q_values, 2.0))

        # Compute F_q(s) for each (q, s) combination
        F_qs: Dict[float, List[float]] = {q: [] for q in q_values}
        valid_log_scales = []
        first_q = True

        for s in scales:
            variances = self._segment_variance(Y, int(s))

            all_valid = True
            for q in q_values:
                fq = self._fluctuation_function(variances, q)
                if np.isnan(fq) or fq <= 0:
                    all_valid = False
                    break
                F_qs[q].append(fq)

            if all_valid:
                valid_log_scales.append(np.log(float(s)))

        log_s = np.array(valid_log_scales)
        if len(log_s) < 4:
            raise ValueError(
                f"Only {len(log_s)} scales produced valid F_q values."
            )

        # Compute h(q) as slope of log F_q(s) vs log s
        h_q = np.empty(len(q_values))
        fluct_funcs: Dict[str, Tuple[List[float], List[float]]] = {}

        for i, q in enumerate(q_values):
            log_fq = np.log(np.array(F_qs[q])[: len(log_s)])
            if len(log_fq) != len(log_s):
                log_fq = log_fq[: len(log_s)]

            coeffs = np.polyfit(log_s, log_fq, 1)
            h_q[i] = coeffs[0]

            # Store for plotting
            q_str = f"q={q:.1f}"
            fluct_funcs[q_str] = (log_s.tolist(), log_fq.tolist())

        # Extract h(2)
        idx_2 = int(np.argmin(np.abs(q_values - 2.0)))
        h_2 = float(h_q[idx_2])

        # Spectrum width
        delta_h = float(h_q[0] - h_q[-1])  # h(q_min) - h(q_max)

        # Multifractal scaling exponent tau(q)
        tau_q = q_values * h_q - 1.0

        is_multifractal = abs(delta_h) > 0.10

        return MFDFAResult(
            q_values=q_values.tolist(),
            h_q=h_q.tolist(),
            h_2=h_2,
            delta_h=delta_h,
            is_multifractal=is_multifractal,
            tau_q=tau_q.tolist(),
            fluctuation_functions=fluct_funcs,
        )

    @staticmethod
    def multifractal_spectrum(
        h_q: np.ndarray,
        q: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute singularity spectrum f(alpha) via Legendre transform.

        tau(q) = q * h(q) - 1
        alpha = d(tau)/d(q)   (numerical derivative)
        f(alpha) = q * alpha - tau(q)

        Args:
            h_q: Generalized Hurst exponents, shape (n_q,).
            q: Moment orders, shape (n_q,).

        Returns:
            (alpha, f_alpha) arrays for the singularity spectrum.
        """
        h_q = np.asarray(h_q)
        q = np.asarray(q)

        tau_q = q * h_q - 1.0
        alpha = np.gradient(tau_q, q)
        f_alpha = q * alpha - tau_q

        return alpha, f_alpha
