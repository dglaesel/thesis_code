"""Adaptive Conformal Inference (ACI) for coverage correction.

Post-hoc wrapper on backtest results that adapts prediction band width
to achieve target coverage under distribution shift.

Reference:
    Gibbs, I. & Candes, E. (2021). Adaptive Conformal Inference Under
    Distribution Shift. *NeurIPS 2021*.  arXiv: 2106.00170.
"""

import json
import logging
from typing import List, Optional, Tuple

import numpy as np

from .config import ACIConfig, ACIResult

logger = logging.getLogger(__name__)


class AdaptiveConformalInference:
    """Adaptive Conformal Inference for sequential coverage correction.

    Args:
        config: ACI configuration with target alpha and learning rate.
    """

    def __init__(self, config: Optional[ACIConfig] = None) -> None:
        self.config = config or ACIConfig()

    def fit(
        self,
        window_coverages: np.ndarray,
        nominal_level: float = 0.90,
    ) -> ACIResult:
        """Apply ACI to a sequence of window-level coverages.

        At each step, adapts the significance level alpha_t based on whether
        the previous window achieved the target coverage.  A window is
        counted as a "miss" if its coverage < nominal_level.

        Args:
            window_coverages: Shape (n_windows,), values in [0, 1].
                Must be in chronological order.
            nominal_level: The target coverage level (e.g. 0.90).

        Returns:
            ACIResult with adapted alphas, achieved coverage, trajectory.
        """
        n = len(window_coverages)
        if n < 2:
            raise ValueError(f"Need at least 2 windows, got {n}")

        alpha_target = self.config.alpha_target
        gamma = self.config.gamma
        coverages = np.asarray(window_coverages, dtype=np.float64)

        # Track adapted alpha (significance level) over time
        alphas = np.empty(n)
        alphas[0] = alpha_target

        # Track whether each window would achieve coverage under adapted bands
        # err_t = 1 if window coverage < (1 - alpha_t)
        hits = np.zeros(n, dtype=bool)
        running_cov = np.empty(n)

        for t in range(n):
            # Current adapted nominal level
            adapted_nominal = 1.0 - alphas[t]

            # A window "hits" if its raw coverage >= the adapted nominal
            hits[t] = coverages[t] >= adapted_nominal

            # Running average coverage under adaptation
            running_cov[t] = float(np.mean(hits[: t + 1]))

            # Update alpha for next step
            if t < n - 1:
                err_t = 0.0 if hits[t] else 1.0
                alphas[t + 1] = alphas[t] + gamma * (alpha_target - err_t)
                # Clamp to [0.001, 0.999]
                alphas[t + 1] = float(np.clip(alphas[t + 1], 0.001, 0.999))

        adapted_coverage = float(np.mean(hits))
        original_coverage = float(np.mean(coverages >= nominal_level))

        return ACIResult(
            adapted_alphas=[float(a) for a in alphas],
            adapted_coverage=adapted_coverage,
            original_coverage=original_coverage,
            gamma_used=gamma,
            coverage_trajectory=[float(c) for c in running_cov],
        )

    def fit_from_backtest(
        self,
        backtest_path: str,
        horizon: str = "horizon_5d",
    ) -> ACIResult:
        """Load backtest_v2.json and apply ACI to window coverages.

        Args:
            backtest_path: Path to backtest_v2.json.
            horizon: Which horizon key to use (e.g. "horizon_5d").

        Returns:
            ACIResult.
        """
        with open(backtest_path, "r") as f:
            data = json.load(f)

        if horizon not in data:
            available = [k for k in data if k.startswith("horizon_")]
            raise ValueError(
                f"Horizon '{horizon}' not in backtest. Available: {available}"
            )

        windows = data[horizon].get("windows", [])
        if not windows:
            raise ValueError(f"No windows found for horizon '{horizon}'")

        coverages = np.array(
            [w["coverage_90"] for w in windows if "coverage_90" in w],
            dtype=np.float64,
        )

        if len(coverages) < 2:
            raise ValueError(
                f"Only {len(coverages)} valid windows for horizon '{horizon}'"
            )

        return self.fit(coverages)

    @staticmethod
    def select_gamma(
        window_coverages: np.ndarray,
        candidates: Optional[List[float]] = None,
        nominal_level: float = 0.90,
    ) -> Tuple[float, ACIResult]:
        """Select gamma by minimizing |achieved - target| on first half.

        Args:
            window_coverages: Shape (n_windows,), chronological order.
            candidates: List of gamma values to try.
            nominal_level: Target coverage.

        Returns:
            (best_gamma, best_result) evaluated on second half.
        """
        if candidates is None:
            candidates = [0.001, 0.005, 0.01, 0.02, 0.05]

        n = len(window_coverages)
        split = n // 2
        train = window_coverages[:split]
        test = window_coverages[split:]

        best_gamma = candidates[0]
        best_gap = float("inf")
        best_result = None

        target_cov = 1.0 - 0.10  # 90% coverage target

        for gamma in candidates:
            cfg = ACIConfig(gamma=gamma)
            aci = AdaptiveConformalInference(cfg)
            result_train = aci.fit(train, nominal_level)
            gap = abs(result_train.adapted_coverage - target_cov)
            if gap < best_gap:
                best_gap = gap
                best_gamma = gamma

        # Evaluate best gamma on test set
        cfg = ACIConfig(gamma=best_gamma)
        aci = AdaptiveConformalInference(cfg)
        best_result = aci.fit(test, nominal_level)

        logger.info(
            "Selected gamma=%.4f (train gap=%.4f, test coverage=%.3f)",
            best_gamma,
            best_gap,
            best_result.adapted_coverage,
        )

        return best_gamma, best_result
