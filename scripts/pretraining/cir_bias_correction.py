"""Tang & Chen (2009) bootstrap bias correction for CIR parameters.

The MLE estimator for CIR diffusion coefficient xi^2 has a fixed discretization
bias that does NOT vanish as sample size grows.  The parametric bootstrap
corrects this to O(n^{-1}).

Reference:
    Tang, C. Y. & Chen, S. X. (2009). Parameter estimation and bias correction
    for diffusion processes. *Journal of Econometrics*, 149(1), 65-81.
"""

import logging
from typing import Optional

import numpy as np
from scipy import optimize, special, stats

from .config import CIRBiasCorrectionResult, CIRParams

logger = logging.getLogger(__name__)


class CIRBiasCorrector:
    """Bootstrap bias correction for CIR stochastic volatility estimates.

    Args:
        n_bootstrap: Number of bootstrap replications (default 500).
        seed: Base random seed for reproducibility.
    """

    def __init__(self, n_bootstrap: int = 500, seed: int = 42) -> None:
        if n_bootstrap < 50:
            raise ValueError(f"n_bootstrap={n_bootstrap} too small, need >= 50")
        self.n_bootstrap = n_bootstrap
        self.seed = seed

    # ------------------------------------------------------------------
    # Exact CIR simulation via non-central chi-squared
    # ------------------------------------------------------------------
    def simulate_exact(
        self,
        params: CIRParams,
        V0: float,
        n_steps: int,
        dt: float,
        seed: int,
    ) -> np.ndarray:
        """Simulate CIR using exact non-central chi-squared transitions.

        Args:
            params: CIR parameters (alpha, theta, xi).
            V0: Initial variance level.
            n_steps: Number of time steps.
            dt: Sampling interval.
            seed: Random seed.

        Returns:
            Array of shape (n_steps + 1,) with V[0] = V0.
        """
        alpha, theta, xi = params.alpha, params.theta, params.xi
        if alpha <= 0 or theta <= 0 or xi <= 0:
            raise ValueError(
                f"CIR params must be positive: alpha={alpha}, theta={theta}, xi={xi}"
            )

        rng = np.random.default_rng(seed)
        V = np.empty(n_steps + 1)
        V[0] = max(V0, 1e-10)

        exp_adt = np.exp(-alpha * dt)
        c = xi ** 2 * (1.0 - exp_adt) / (4.0 * alpha)
        delta = 4.0 * alpha * theta / xi ** 2  # degrees of freedom

        for k in range(n_steps):
            lam = 4.0 * alpha * exp_adt * V[k] / (xi ** 2 * (1.0 - exp_adt))
            # Non-central chi-squared draw, scaled by c
            val = c * rng.noncentral_chisquare(df=max(delta, 1e-6), nonc=max(lam, 0.0))
            V[k + 1] = max(val, 1e-10)

        return V

    # ------------------------------------------------------------------
    # Exact MLE for CIR via ncx2 log-likelihood
    # ------------------------------------------------------------------
    def fit_mle(
        self,
        V: np.ndarray,
        dt: float,
        x0: Optional[CIRParams] = None,
    ) -> CIRParams:
        """Fit CIR by exact MLE using ncx2 transition density.

        Args:
            V: Observed variance process, shape (n,).
            dt: Sampling interval.
            x0: Optional initial guess.

        Returns:
            Fitted CIRParams.
        """
        if len(V) < 10:
            raise ValueError(f"Need at least 10 observations, got {len(V)}")

        V = np.asarray(V, dtype=np.float64)
        V = np.clip(V, 1e-10, None)

        # Initial guess from method of moments
        if x0 is None:
            mean_v = float(np.mean(V))
            var_v = float(np.var(V))
            # OU-like moment matching
            rho = float(np.corrcoef(V[:-1], V[1:])[0, 1])
            alpha0 = max(-np.log(max(rho, 0.01)) / dt, 0.1)
            theta0 = max(mean_v, 1e-6)
            xi0 = max(np.sqrt(2.0 * alpha0 * var_v), 0.01)
        else:
            alpha0, theta0, xi0 = x0.alpha, x0.theta, x0.xi

        def neg_ll(log_params: np.ndarray) -> float:
            alpha = np.exp(log_params[0])
            theta = np.exp(log_params[1])
            xi = np.exp(log_params[2])

            exp_adt = np.exp(-alpha * dt)
            c = xi ** 2 * (1.0 - exp_adt) / (4.0 * alpha)
            if c <= 0:
                return 1e12
            delta = 4.0 * alpha * theta / xi ** 2

            u = V[:-1] * exp_adt / c  # non-centrality parameters
            v = V[1:] / c  # scaled observations

            # Use scipy ncx2 logpdf for numerical stability
            try:
                ll = np.sum(
                    stats.ncx2.logpdf(v, df=max(delta, 1e-6), nc=np.maximum(u, 1e-10))
                    - np.log(c)
                )
            except (ValueError, FloatingPointError):
                return 1e12

            if not np.isfinite(ll):
                return 1e12
            return -ll

        log_x0 = np.log([max(alpha0, 0.01), max(theta0, 1e-6), max(xi0, 0.01)])

        try:
            result = optimize.minimize(
                neg_ll,
                log_x0,
                method="Nelder-Mead",
                options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
            )
            alpha_hat = np.exp(result.x[0])
            theta_hat = np.exp(result.x[1])
            xi_hat = np.exp(result.x[2])
        except Exception as e:
            logger.warning("MLE optimization failed: %s; returning moment estimates", e)
            alpha_hat, theta_hat, xi_hat = alpha0, theta0, xi0

        return CIRParams(
            alpha=float(alpha_hat),
            theta=float(theta_hat),
            xi=float(xi_hat),
        )

    # ------------------------------------------------------------------
    # Bootstrap bias correction
    # ------------------------------------------------------------------
    def correct(
        self,
        V: np.ndarray,
        dt: float,
        mle_params: CIRParams,
    ) -> CIRBiasCorrectionResult:
        """Apply Tang & Chen (2009) parametric bootstrap bias correction.

        Args:
            V: Observed variance process, shape (n,).
            dt: Sampling interval.
            mle_params: MLE estimates to correct.

        Returns:
            CIRBiasCorrectionResult with original and corrected params.
        """
        n_obs = len(V) - 1  # number of transitions
        V0 = float(V[0])

        boot_alphas = np.empty(self.n_bootstrap)
        boot_thetas = np.empty(self.n_bootstrap)
        boot_xis = np.empty(self.n_bootstrap)
        n_failed = 0

        for m in range(self.n_bootstrap):
            seed_m = self.seed + m * 7919  # distinct seeds
            try:
                V_boot = self.simulate_exact(mle_params, V0, n_obs, dt, seed_m)
                mle_boot = self.fit_mle(V_boot, dt, x0=mle_params)
                boot_alphas[m] = mle_boot.alpha
                boot_thetas[m] = mle_boot.theta
                boot_xis[m] = mle_boot.xi
            except Exception as e:
                logger.debug("Bootstrap rep %d failed: %s", m, e)
                boot_alphas[m] = np.nan
                boot_thetas[m] = np.nan
                boot_xis[m] = np.nan
                n_failed += 1

        if n_failed > self.n_bootstrap * 0.5:
            logger.warning(
                "More than 50%% of bootstrap reps failed (%d/%d)",
                n_failed,
                self.n_bootstrap,
            )

        # Compute bias = mean(boot_estimates) - original_estimate
        mean_alpha = float(np.nanmean(boot_alphas))
        mean_theta = float(np.nanmean(boot_thetas))
        mean_xi = float(np.nanmean(boot_xis))

        bias_alpha = mean_alpha - mle_params.alpha
        bias_theta = mean_theta - mle_params.theta
        bias_xi = mean_xi - mle_params.xi

        # Corrected = original - bias = 2 * original - mean(boot)
        corr_alpha = max(mle_params.alpha - bias_alpha, 0.01)
        corr_theta = max(mle_params.theta - bias_theta, 1e-6)
        corr_xi = max(mle_params.xi - bias_xi, 0.001)

        # Enforce Feller condition: 2 * alpha * theta > xi^2
        # If violated, shrink xi toward original
        feller_lhs = 2.0 * corr_alpha * corr_theta
        if corr_xi ** 2 >= feller_lhs:
            corr_xi_max = np.sqrt(feller_lhs * 0.99)
            # Blend toward original to stay near Feller boundary
            corr_xi = float(0.5 * corr_xi_max + 0.5 * min(mle_params.xi, corr_xi_max))
            logger.info(
                "Feller condition violated after correction, shrinking xi: %.4f -> %.4f",
                mle_params.xi - bias_xi,
                corr_xi,
            )

        corrected = CIRParams(
            alpha=float(corr_alpha),
            theta=float(corr_theta),
            xi=float(corr_xi),
        )

        bias = CIRParams(
            alpha=float(bias_alpha),
            theta=float(bias_theta),
            xi=float(bias_xi),
        )

        bootstrap_std = CIRParams(
            alpha=float(np.nanstd(boot_alphas)),
            theta=float(np.nanstd(boot_thetas)),
            xi=float(np.nanstd(boot_xis)),
        )

        return CIRBiasCorrectionResult(
            original=mle_params,
            corrected=corrected,
            bias=bias,
            bootstrap_std=bootstrap_std,
            feller_ratio_original=mle_params.feller_ratio,
            feller_ratio_corrected=corrected.feller_ratio,
            n_bootstrap=self.n_bootstrap - n_failed,
        )
