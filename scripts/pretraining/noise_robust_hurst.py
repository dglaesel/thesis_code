"""Noise-robust Hurst exponent estimation.

Implements the pre-averaging approach from Szymanski (2024) and the
Ait-Sahalia et al. (2005) noise variance estimator for separating
microstructure noise from the true fractional signal.

References:
    Szymanski, G. (2024). Optimal estimation of the rough Hurst parameter
    in additive noise. *Stochastic Processes and their Applications*.

    Ait-Sahalia, Y., Mykland, P. A. & Zhang, L. (2005). How often to sample
    a continuous-time process in the presence of market microstructure noise.
    *Review of Financial Studies*, 18(2), 351-416.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from .config import NoiseRobustHurstResult

logger = logging.getLogger(__name__)


class NoiseRobustHurstEstimator:
    """Noise-robust Hurst estimation via pre-averaging and multi-scale analysis.

    Args:
        block_sizes: Block sizes for pre-averaging (in number of observations).
    """

    def __init__(
        self,
        block_sizes: Optional[List[int]] = None,
    ) -> None:
        self.block_sizes = block_sizes or [5, 10, 20, 50, 100]

    def estimate_noise_variance(self, x: np.ndarray) -> float:
        """Estimate microstructure noise variance.

        Uses the Ait-Sahalia et al. (2005) first-order autocovariance estimator:
            sigma^2_noise = -Cov(Delta Y_i, Delta Y_{i+1}) / 2

        Args:
            x: 1D array of observed prices/spread (level, not returns).

        Returns:
            Estimated noise variance (>= 0).
        """
        x = np.asarray(x, dtype=np.float64)
        if len(x) < 3:
            raise ValueError(f"Need at least 3 observations, got {len(x)}")

        dx = np.diff(x)
        # First-order autocovariance of returns
        acov1 = float(np.mean(dx[:-1] * dx[1:])) - float(np.mean(dx[:-1])) * float(
            np.mean(dx[1:])
        )
        noise_var = max(-acov1 / 2.0, 0.0)
        return noise_var

    def _triangular_kernel(self, j: int, k: int) -> float:
        """Triangular kernel g(j/k) = min(j/k, 1 - j/k)."""
        t = j / k
        return min(t, 1.0 - t)

    def _pre_average(self, x: np.ndarray, block_size: int) -> np.ndarray:
        """Compute pre-averaged series using triangular kernel.

        X_bar_i = (1/k) * sum_{j=0}^{k-1} g(j/k) * x[i+j]

        Args:
            x: Raw observations, shape (n,).
            block_size: Block size k.

        Returns:
            Pre-averaged series, shape (n - block_size + 1,).
        """
        k = block_size
        n = len(x)
        if k >= n:
            raise ValueError(f"block_size={k} >= n={n}")

        weights = np.array([self._triangular_kernel(j, k) for j in range(k)])
        weights = weights / np.sum(weights)  # normalize

        # Convolve to get pre-averaged values
        x_bar = np.convolve(x, weights, mode="valid")
        return x_bar

    def _variogram_hurst(self, x: np.ndarray, lags: Optional[List[int]] = None) -> float:
        """Estimate H from the variogram (structure function) of order 2.

        V(lag) = E[|X(t+lag) - X(t)|^2] ~ lag^{2H}

        Args:
            x: 1D array (level, not returns).
            lags: Lag values to use.

        Returns:
            Estimated H from log-log regression.
        """
        n = len(x)
        if lags is None:
            max_lag = min(n // 4, 200)
            lags = list(range(1, max_lag + 1))

        log_lags = []
        log_vars = []
        for lag in lags:
            if lag >= n:
                continue
            diffs = x[lag:] - x[:-lag]
            v = float(np.mean(diffs ** 2))
            if v > 0:
                log_lags.append(np.log(lag))
                log_vars.append(np.log(v))

        if len(log_lags) < 3:
            return 0.5  # fallback

        # Linear regression: log V = 2H * log(lag) + const
        coeffs = np.polyfit(log_lags, log_vars, 1)
        H = float(coeffs[0] / 2.0)
        return np.clip(H, 0.01, 0.99)

    def _dfa_hurst(self, x: np.ndarray, scales: Optional[List[int]] = None) -> float:
        """Estimate H using Detrended Fluctuation Analysis.

        Args:
            x: 1D array (returns or increments).
            scales: Window sizes to use.

        Returns:
            Estimated H.
        """
        n = len(x)
        # Cumulative sum (profile)
        y = np.cumsum(x - np.mean(x))

        if scales is None:
            min_s = 10
            max_s = n // 4
            if max_s <= min_s:
                return 0.5
            scales = np.unique(
                np.logspace(np.log10(min_s), np.log10(max_s), 20).astype(int)
            ).tolist()

        log_s = []
        log_f = []
        for s in scales:
            if s < 4 or s > n // 2:
                continue
            n_seg = n // s
            if n_seg < 2:
                continue

            fluct = 0.0
            count = 0
            for seg in range(n_seg):
                start = seg * s
                end = start + s
                segment = y[start:end]
                t = np.arange(s)
                # Linear detrend
                coeffs = np.polyfit(t, segment, 1)
                trend = np.polyval(coeffs, t)
                fluct += float(np.mean((segment - trend) ** 2))
                count += 1

            if count > 0:
                f2 = fluct / count
                if f2 > 0:
                    log_s.append(np.log(s))
                    log_f.append(0.5 * np.log(f2))

        if len(log_s) < 3:
            return 0.5

        coeffs = np.polyfit(log_s, log_f, 1)
        return float(np.clip(coeffs[0], 0.01, 0.99))

    def scale_dependent_hurst(
        self,
        x: np.ndarray,
        scales: Optional[List[int]] = None,
    ) -> Dict[int, float]:
        """Estimate H at multiple timescales by aggregation.

        For each scale s: aggregate x into non-overlapping blocks of size s,
        estimate H on the aggregated series using DFA.

        Args:
            x: 1D spread values (level, not returns).
            scales: Aggregation scales.

        Returns:
            {scale: H_estimate}.
        """
        n = len(x)
        if scales is None:
            scales = [1, 5, 10, 30, 60, 120, 288]  # for 5-min: up to daily
            scales = [s for s in scales if n // s >= 50]

        result: Dict[int, float] = {}
        for s in scales:
            n_blocks = n // s
            if n_blocks < 50:
                continue
            # Aggregate: take last value of each block
            x_agg = x[(np.arange(n_blocks) + 1) * s - 1]
            dx_agg = np.diff(x_agg)
            if len(dx_agg) < 30:
                continue
            H = self._dfa_hurst(dx_agg)
            result[s] = H

        return result

    def estimate(
        self,
        x: np.ndarray,
        dt: float = 1.0,
    ) -> NoiseRobustHurstResult:
        """Estimate H robustly using pre-averaging.

        Args:
            x: 1D array of spread values (NOT returns).
            dt: Sampling interval in time units.

        Returns:
            NoiseRobustHurstResult with noise-robust estimates.
        """
        x = np.asarray(x, dtype=np.float64)
        if len(x) < 100:
            raise ValueError(f"Need at least 100 observations, got {len(x)}")

        # Step 1: Estimate noise variance
        noise_var = self.estimate_noise_variance(x)

        # Step 2: Signal variance (total variance - noise)
        dx = np.diff(x)
        total_var = float(np.var(dx))
        signal_var = max(total_var - 2.0 * noise_var, 1e-12)
        snr = signal_var / max(noise_var, 1e-12) if noise_var > 0 else float("inf")

        # Step 3: Pre-averaged H estimates at multiple block sizes
        H_estimates = []
        for k in self.block_sizes:
            if k >= len(x) // 2:
                continue
            try:
                x_bar = self._pre_average(x, k)
                H_k = self._variogram_hurst(x_bar)
                H_estimates.append(H_k)
            except Exception:
                continue

        if not H_estimates:
            # Fallback to raw DFA
            H_pre = self._dfa_hurst(np.diff(x))
            H_se = 0.1  # unknown
        else:
            H_pre = float(np.median(H_estimates))
            H_se = float(np.std(H_estimates)) if len(H_estimates) > 1 else 0.05

        # Step 4: Scale-dependent H
        scale_H = self.scale_dependent_hurst(x)

        return NoiseRobustHurstResult(
            H_pre_averaged=H_pre,
            H_pre_averaged_se=H_se,
            noise_variance=noise_var,
            signal_to_noise=snr,
            scale_dependent_H=scale_H,
        )
