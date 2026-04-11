#!/usr/bin/env python3
"""
Bias-correction and diagnostic functions for the historical calibration pipeline.

Four areas:
  1. kappa0 bias correction (Andrews median-unbiased, Kendall, multi-horizon)
  2. CIR via log-OU + Kendall correction (replaces MLE + jackknife)
  3. Kalman filter hedge ratio
  4. ESTAR diagnostics (Terasvirta linearity test, KSS unit-root test)

All functions are pure (no side effects) and operate on numpy arrays.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


# ============================================================================
# Area 1: kappa0 bias correction
# ============================================================================

def kendall_bias_corrected_rho(rho_ols: float, n: int) -> float:
    """Kendall (1954) analytical bias correction for AR(1) OLS estimator.

    E[rho_hat] approx rho - (1 + 3*rho) / n  =>  rho_corrected = (n*rho_hat + 1) / (n - 3).

    Parameters
    ----------
    rho_ols : OLS estimate of AR(1) coefficient
    n : sample size (number of observations, not returns)

    Returns
    -------
    Bias-corrected rho, clipped to (-1, 1).
    """
    if n <= 3:
        return rho_ols
    rho_corrected = (n * rho_ols + 1.0) / (n - 3.0)
    return float(np.clip(rho_corrected, -1.0 + 1e-10, 1.0 - 1e-10))


def andrews_median_unbiased_rho(
    rho_ols: float,
    n: int,
    n_sim: int = 50_000,
    seed: int = 42,
    max_iter: int = 15,
    tol: float = 1e-4,
) -> float:
    """Andrews (1993) simulation-based median-unbiased estimator for AR(1).

    Finds rho_true such that median(rho_hat_OLS | rho_true, n) = rho_ols
    via bisection over n_sim Monte Carlo replications.

    Parameters
    ----------
    rho_ols : observed OLS AR(1) coefficient
    n : sample size
    n_sim : number of Monte Carlo replications
    seed : RNG seed for reproducibility
    max_iter : maximum bisection iterations
    tol : convergence tolerance on rho

    Returns
    -------
    Median-unbiased rho, clipped to (-1, 1).
    """
    rng = np.random.default_rng(seed)

    def median_ols_rho(rho_true: float) -> float:
        """Simulate n_sim AR(1) series of length n at rho_true, return median OLS rho."""
        eps = rng.standard_normal((n_sim, n))
        y = np.zeros((n_sim, n))
        y[:, 0] = eps[:, 0]
        for t in range(1, n):
            y[:, t] = rho_true * y[:, t - 1] + eps[:, t]

        # Vectorised OLS: rho_hat = sum(y_lag * y_lead) / sum(y_lag^2)
        y_lag = y[:, :-1]
        y_lead = y[:, 1:]
        num = np.sum(y_lag * y_lead, axis=1)
        den = np.sum(y_lag ** 2, axis=1)
        rho_hats = num / np.maximum(den, 1e-30)
        return float(np.median(rho_hats))

    # Bisection: find rho_true such that median_ols(rho_true) = rho_ols
    lo, hi = -0.999, 0.999

    # Quick check: if rho_ols is outside the range of achievable medians, clamp
    med_lo = median_ols_rho(lo)
    med_hi = median_ols_rho(hi)
    if rho_ols <= med_lo:
        return lo
    if rho_ols >= med_hi:
        return hi

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        med_mid = median_ols_rho(mid)
        if med_mid < rho_ols:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break

    return float(np.clip((lo + hi) / 2.0, -1.0 + 1e-10, 1.0 - 1e-10))


def multi_horizon_kappa(
    z_daily: np.ndarray,
    horizons: list[int] | None = None,
    dt: float = 1.0 / 252,
) -> dict:
    """Diagnostic: AR(h) regression at multiple horizons.

    For each horizon h, estimates rho_h = exp(-kappa * h * dt) from:
        z_{t+h} = c + rho_h * z_t + eps

    Returns dict with per-horizon results and consistency assessment.
    """
    if horizons is None:
        horizons = [1, 5, 10, 20]

    results = {}
    kappas = []

    for h in horizons:
        if len(z_daily) <= h + 1:
            continue
        z_lag = z_daily[:-h]
        z_lead = z_daily[h:]
        X = np.column_stack([np.ones(len(z_lag)), z_lag])
        coefs, _, _, _ = np.linalg.lstsq(X, z_lead, rcond=None)
        rho_h = float(np.clip(coefs[1], 1e-6, 1.0 - 1e-6))
        kappa_h = -math.log(rho_h) / (h * dt)

        # Standard error via delta method
        resid = z_lead - X @ coefs
        sigma_eps = float(np.std(resid))
        se_rho = sigma_eps / float(np.sqrt(np.sum(z_lag ** 2)))
        se_kappa = se_rho / (rho_h * h * dt) if rho_h > 0 else np.nan

        results[h] = {
            "rho_h": round(rho_h, 6),
            "kappa_h": round(kappa_h, 4),
            "se_kappa": round(se_kappa, 4) if np.isfinite(se_kappa) else None,
            "n_obs": len(z_lag),
        }
        kappas.append(kappa_h)

    # Consistency: std of kappa across horizons (should be small if OU is correct)
    if len(kappas) >= 2:
        results["kappa_std_across_horizons"] = round(float(np.std(kappas)), 4)
        results["kappa_mean_across_horizons"] = round(float(np.mean(kappas)), 4)
    else:
        results["kappa_std_across_horizons"] = None
        results["kappa_mean_across_horizons"] = None

    return results


# ============================================================================
# Area 2: CIR via log-OU + Kendall correction
# ============================================================================

def calibrate_cir_log_ou(
    rv_annual: np.ndarray,
    dt: float = 1.0 / 252,
    horizon: int = 20,
) -> dict:
    """Estimate CIR-equivalent parameters via multi-horizon AR on log(RV).

    Daily log(RV) at lag-1 is dominated by microstructure noise, producing
    alpha >> 50.  At longer horizons the noise averages out and alpha converges
    to the true structural value (~5-10 for petroleum).

    Uses AR(1) at lag *horizon* on log(RV):
        log V_{t+h} = c + rho_h * log V_t + eps
        alpha = -log(rho_h) / (h * dt)

    Kendall (1954) bias correction is applied to rho_h.

    CIR-equivalent parameters are recovered via:
      theta = exp(mu_log + 0.5*sigma_log_stat^2)
      xi_cir ~ xi_log * sqrt(theta)  (delta method)

    Parameters
    ----------
    rv_annual : annualised realised variance series (daily)
    dt : time step (default 1/252)
    horizon : AR lag in days (default 20, ~1 month)

    Returns
    -------
    dict with alpha_cir, theta, xi, V0, rho_h, rho_h_corrected,
    horizon, mu_log, xi_log, feller_satisfied, method.
    """
    V = np.maximum(rv_annual, 1e-10)
    n = len(V)

    if n < horizon + 10:
        theta = float(V.mean())
        return {
            "alpha_cir": 3.0, "theta": theta, "xi": 0.3,
            "V0": float(V[0]), "rho_h": np.nan, "rho_h_corrected": np.nan,
            "horizon": horizon, "mu_log": np.nan, "xi_log": np.nan,
            "feller_satisfied": True, "method": "log_ou_h20_fallback",
        }

    logV = np.log(V)
    mu_log = float(logV.mean())

    # AR(1) at lag h on demeaned log(RV)
    logV_dm = logV - mu_log
    z_lag = logV_dm[:-horizon]
    z_lead = logV_dm[horizon:]
    rho_h = float(np.sum(z_lag * z_lead) / np.sum(z_lag ** 2))
    rho_h = float(np.clip(rho_h, -0.999, 0.999))

    # Kendall correction: effective sample size is n_eff = n // horizon
    # (non-overlapping blocks), but we use overlapping OLS with n - h obs
    n_eff = len(z_lag)
    rho_h_corrected = kendall_bias_corrected_rho(rho_h, n_eff)
    rho_h_corrected = float(np.clip(rho_h_corrected, 0.001, 0.9999))

    alpha = -math.log(rho_h_corrected) / (horizon * dt)
    alpha = float(np.clip(alpha, 0.1, 50.0))

    # xi_log from lag-1 residuals (lag-1 rho is biased for alpha but fine for
    # residual variance, which is a consistent estimator regardless of horizon)
    rho_1 = float(np.sum(logV_dm[:-1] * logV_dm[1:]) / np.sum(logV_dm[:-1] ** 2))
    rho_1 = float(np.clip(rho_1, -0.999, 0.999))
    resid = logV_dm[1:] - rho_1 * logV_dm[:-1]
    sigma_log = float(np.std(resid, ddof=1))
    xi_log = sigma_log / math.sqrt(dt) if dt > 0 else 0.3

    # Convert log-OU params to CIR-equivalent
    sigma_log_stat = float(np.std(logV, ddof=1))
    theta_cir = math.exp(mu_log + 0.5 * sigma_log_stat ** 2)
    xi_cir = xi_log * math.sqrt(theta_cir)

    # Enforce Feller: 2*alpha*theta > xi^2
    feller_ok = 2.0 * alpha * theta_cir > xi_cir * xi_cir
    if not feller_ok:
        xi_cir = math.sqrt(2.0 * alpha * theta_cir * 0.95)
        xi_cir = max(xi_cir, 0.01)
        feller_ok = True

    return {
        "alpha_cir": round(float(alpha), 4),
        "theta": round(float(theta_cir), 6),
        "xi": round(float(xi_cir), 4),
        "V0": round(float(V[0]), 6),
        "rho_h": round(float(rho_h), 6),
        "rho_h_corrected": round(float(rho_h_corrected), 6),
        "horizon": horizon,
        "mu_log": round(float(mu_log), 4),
        "xi_log": round(float(xi_log), 4),
        "feller_satisfied": bool(feller_ok),
        "method": "log_ou_h20",
    }


# ============================================================================
# Area 2b: Exact maximum-likelihood estimators (added 2026-04-12)
#
# These replace the moment-based / log-OU-based fits used in the petroleum
# pipeline. The CIR fit uses the noncentral chi-squared transition density;
# the OU fit uses the Gaussian transition density.
#
# Motivation: the original moment-of-moments / log-OU CIR fit produced
# wildly unstable parameter trajectories during regime changes (theta_cir
# jumped 5x between consecutive 252-day quarterly updates in 2022). Exact
# MLE extracts maximum information from the data, achieves the Cramér-Rao
# lower bound asymptotically, and produces noticeably smoother trajectories.
# References: Pearson & Sun (1994, J. Finance), Dyrting (2004, Comp. Econ.),
# Aït-Sahalia (2002, Econometrica).
# ============================================================================


def calibrate_cir_mle_exact(
    rv_annual: np.ndarray,
    dt: float = 1.0 / 252,
    enforce_feller: bool = True,
) -> dict:
    """Exact maximum-likelihood estimation of CIR parameters via the
    noncentral chi-squared transition density.

    The CIR process

        dV_t = α(θ - V_t) dt + ξ √V_t dW_t

    has the closed-form transition density

        2c · V_{t+Δ} | V_t  ~  χ²(2q + 2,  2u)

    where

        c = 2α / (ξ²(1 - exp(-αΔ)))
        u = c · V_t · exp(-αΔ)
        q = 2αθ/ξ² - 1     (Feller condition: q > 0  ⇔  2αθ > ξ²)

    The log-likelihood for one transition is

        log f(V_{t+Δ} | V_t)
            = log(2c) + log f_χ²(2c·V_{t+Δ}; 2q+2, 2u)

    (the log(2c) term is the Jacobian of Y = 2c V).

    Parameters are estimated by minimising the negative log-likelihood
    in log space (log α, log θ, log ξ) so that positivity is enforced
    automatically. Initial guess uses the same method-of-moments fit as
    the legacy `calibrate_cir_moments`. Optimisation uses scipy
    Nelder-Mead (no gradients required, robust on ill-conditioned
    likelihoods).

    Parameters
    ----------
    rv_annual : (T,) annualised realised variance series (daily, > 0)
    dt : time step in years (default 1/252 for daily data)
    enforce_feller : if True, project ξ onto sqrt(2αθ·0.95) when the
        Feller condition is violated (very rare with MLE in practice)

    Returns
    -------
    dict with alpha_cir, theta, xi, V0, log_likelihood, n_iter,
    converged, feller_satisfied, method.

    References
    ----------
    Pearson & Sun (1994). Exploiting the conditional density in
        estimating the term structure: an application to the
        Cox-Ingersoll-Ross model. Journal of Finance 49(4), 1279-1304.
    Dyrting (2004). Evaluating the noncentral chi-square distribution
        for the Cox-Ingersoll-Ross process. Computational Economics
        24(1), 35-50.
    """
    from scipy.stats import ncx2  # noqa: WPS433  (local import keeps top-level minimal)
    from scipy.optimize import minimize

    V = np.maximum(rv_annual, 1e-10)
    n = len(V)

    if n < 10:
        return {
            "alpha_cir":         3.0,
            "theta":             float(V.mean()) if n > 0 else 0.04,
            "xi":                0.3,
            "V0":                float(V[0]) if n > 0 else 0.04,
            "log_likelihood":    float("nan"),
            "n_iter":            0,
            "converged":         False,
            "feller_satisfied":  True,
            "method":            "mle_exact_fallback",
        }

    V_prev = V[:-1]   # V_t
    V_next = V[1:]    # V_{t+Δ}
    n_trans = len(V_prev)

    # Closed-form negative log-likelihood for CIR
    def neg_loglik(log_params: np.ndarray) -> float:
        log_alpha, log_theta, log_xi = log_params
        alpha = math.exp(log_alpha)
        theta = math.exp(log_theta)
        xi = math.exp(log_xi)

        # Numerical guards on the transition coefficient c
        exp_minus_aDt = math.exp(-alpha * dt)
        denom = 1.0 - exp_minus_aDt
        if denom <= 1e-12:
            return 1e10
        c = 2.0 * alpha / (xi * xi * denom)
        if c <= 0 or not math.isfinite(c):
            return 1e10

        # df = 2(q + 1) = 4αθ/ξ²
        df = 4.0 * alpha * theta / (xi * xi)
        if df <= 0 or not math.isfinite(df):
            return 1e10

        nc = 2.0 * c * V_prev * exp_minus_aDt   # one nc per transition
        x = 2.0 * c * V_next                    # one x per transition

        log_jacobian_per_obs = math.log(2.0 * c)
        log_pdf_each = ncx2.logpdf(x, df, nc)

        if not np.all(np.isfinite(log_pdf_each)):
            return 1e10

        # Negative log-likelihood = -(sum_i [log(2c) + log f_χ²(2c V_{t+Δ}; df, nc_i)])
        return -(n_trans * log_jacobian_per_obs + float(np.sum(log_pdf_each)))

    # ----- Initial guess from method-of-moments (same as legacy fallback) -----
    theta0 = float(V.mean())
    V_var = float(V.var(ddof=1))
    sxx = float(np.sum((V_prev - theta0) ** 2))
    if sxx > 1e-30:
        rho1 = float(np.sum((V_prev - theta0) * (V_next - theta0)) / sxx)
    else:
        rho1 = 0.95
    rho1 = float(np.clip(rho1, 0.001, 0.999))
    alpha0 = -math.log(rho1) / dt
    alpha0 = float(np.clip(alpha0, 0.1, 50.0))
    if theta0 > 0 and alpha0 > 0:
        xi0 = math.sqrt(max(2.0 * alpha0 * V_var / theta0, 1e-6))
    else:
        xi0 = 0.3
    # Enforce Feller for the initial guess too
    xi_max0 = math.sqrt(max(2.0 * alpha0 * theta0 * 0.95, 1e-12))
    xi0 = min(xi0, xi_max0)
    xi0 = max(xi0, 1e-3)

    x0 = np.array([math.log(alpha0), math.log(theta0), math.log(xi0)],
                   dtype=np.float64)

    # Sanity check the initial guess produces a finite likelihood
    f0 = neg_loglik(x0)
    if not math.isfinite(f0):
        # Last resort: walk α a bit
        for trial_alpha in (1.0, 5.0, 10.0, 20.0):
            x0_try = np.array([math.log(trial_alpha), math.log(theta0),
                               math.log(min(xi0, math.sqrt(2.0 * trial_alpha * theta0 * 0.95)))],
                              dtype=np.float64)
            if math.isfinite(neg_loglik(x0_try)):
                x0 = x0_try
                break

    result = minimize(
        neg_loglik, x0, method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000, "adaptive": True},
    )

    log_alpha, log_theta, log_xi = result.x
    alpha = math.exp(log_alpha)
    theta = math.exp(log_theta)
    xi = math.exp(log_xi)

    feller_ok = (2.0 * alpha * theta) > (xi * xi)
    if not feller_ok and enforce_feller:
        xi = math.sqrt(2.0 * alpha * theta * 0.95)
        xi = max(xi, 1e-3)
        feller_ok = True

    return {
        "alpha_cir":        round(float(alpha), 4),
        "theta":            round(float(theta), 6),
        "xi":               round(float(xi), 4),
        "V0":               round(float(V[0]), 6),
        "log_likelihood":   round(float(-result.fun), 4),
        "n_iter":           int(result.nit),
        "converged":        bool(result.success),
        "feller_satisfied": bool(feller_ok),
        "method":           "mle_exact",
    }


def calibrate_ou_mle_exact(
    z_daily: np.ndarray,
    dt: float = 1.0 / 252,
    bias_correct: bool = True,
) -> dict:
    """Exact (conditional) maximum-likelihood estimation of the discrete-time
    Ornstein-Uhlenbeck process via the Gaussian transition density,
    optionally with Andrews (1993) median-unbiased bias correction on
    the persistence coefficient.

    The OU process

        dZ_t = κ(μ - Z_t) dt + σ dW_t

    has the closed-form transition density

        Z_{t+Δ} | Z_t  ~  N( Z_t · e^(-κΔ) + μ(1 - e^(-κΔ)),
                              σ² (1 - e^(-2κΔ)) / (2κ) )

    Letting a = e^(-κΔ), the transition is the AR(1)

        Z_{t+Δ} = a · Z_t + μ(1 - a) + ε,    ε ~ N(0, v²),
        v² = σ² (1 - a²) / (2κ)

    The conditional MLE (treating Z_0 as fixed) coincides with the AR(1)
    OLS for (a, μ(1-a)) and is obtained in closed form. The exact MLE
    includes the marginal of Z_0 under the stationary distribution
    N(μ, σ²/(2κ)); for n ≳ 50 the contribution is O(1/n) and we omit it.

    Bias correction
    ---------------
    The OLS / conditional-MLE estimator of `a` has a known small-sample
    upward bias of order 1/n (Marriott & Pope 1954, Kendall 1954). With
    n ≈ 252 the bias inflates κ̂ by a factor that can be substantial when
    the true κ is large (a is close to 0). When `bias_correct=True`
    (default), we apply Andrews's (1993) median-unbiased estimator to
    `a_hat` BEFORE mapping back to (κ, μ, σ). This shifts kappa downward
    by the right amount on average and matches the previous historical
    pipeline's behaviour. Set `bias_correct=False` to get the raw
    conditional MLE estimate (which is the unmodified Cramér-Rao
    asymptotically-efficient estimator).

    Mapping (â, m̂, v̂²) → (κ, μ, σ):

        κ̂  = -log(â) / Δ
        μ̂  = m̂ / (1 - â)
        σ̂² = v̂² · (2κ̂) / (1 - â²)

    Parameters
    ----------
    z_daily : (T,) discrete OU observations (e.g. log-spread Z_t)
    dt : time step in years (default 1/252)
    bias_correct : if True (default), apply Andrews median-unbiased
        correction to `a_hat`. If False, use raw conditional MLE.

    Returns
    -------
    dict with kappa, mu, sigma, a_hat, a_hat_raw, m_hat, v2_hat,
    log_likelihood, n_obs, bias_corrected, method.
    """
    z = np.asarray(z_daily, dtype=np.float64)
    n = len(z)

    if n < 10:
        return {
            "kappa":            5.0,
            "mu":               float(z.mean()) if n > 0 else 0.0,
            "sigma":            0.2,
            "a_hat":            math.exp(-5.0 * dt),
            "a_hat_raw":        math.exp(-5.0 * dt),
            "m_hat":            0.0,
            "v2_hat":           0.04,
            "log_likelihood":   float("nan"),
            "n_obs":            int(n),
            "bias_corrected":   bool(bias_correct),
            "method":           "ou_mle_exact_fallback",
        }

    z_lag = z[:-1]
    z_lead = z[1:]
    n_trans = len(z_lag)

    # AR(1) closed form: a_hat from centred cross-product, m_hat from intercept.
    z_lag_mean = float(z_lag.mean())
    z_lead_mean = float(z_lead.mean())
    z_lag_c = z_lag - z_lag_mean
    z_lead_c = z_lead - z_lead_mean
    sxx = float(np.dot(z_lag_c, z_lag_c))
    sxy = float(np.dot(z_lag_c, z_lead_c))
    if sxx <= 1e-30:
        a_hat_raw = 0.99
    else:
        a_hat_raw = sxy / sxx
    a_hat_raw = float(np.clip(a_hat_raw, 1e-6, 0.9999))

    # Andrews median-unbiased correction on the persistence coefficient.
    # This is the small-sample bias correction for AR(1); negligible at n
    # >> 1000 but meaningful at n ~ 252.
    if bias_correct:
        a_hat = andrews_median_unbiased_rho(a_hat_raw, n_trans)
        a_hat = float(np.clip(a_hat, 1e-6, 0.9999))
    else:
        a_hat = a_hat_raw

    # m_hat from the constraint that the transition has the right mean
    m_hat = float(z_lead_mean - a_hat * z_lag_mean)

    # Residuals and innovation variance use the (possibly bias-corrected) a_hat
    resid = z_lead - a_hat * z_lag - m_hat
    v2_hat = float(np.mean(resid * resid))
    v2_hat = max(v2_hat, 1e-30)

    # Map back to (κ, μ, σ)
    kappa = -math.log(a_hat) / dt
    mu = m_hat / (1.0 - a_hat) if abs(1.0 - a_hat) > 1e-12 else float(z.mean())
    sigma2 = v2_hat * 2.0 * kappa / max(1.0 - a_hat * a_hat, 1e-12)
    sigma = math.sqrt(max(sigma2, 1e-12))

    # Conditional log-likelihood for diagnostics
    log_lik = float(
        -0.5 * n_trans * math.log(2.0 * math.pi * v2_hat)
        - 0.5 * float(np.sum(resid * resid)) / v2_hat
    )

    return {
        "kappa":          round(float(kappa), 4),
        "mu":             round(float(mu), 6),
        "sigma":          round(float(sigma), 4),
        "a_hat":          round(float(a_hat), 6),
        "a_hat_raw":      round(float(a_hat_raw), 6),
        "m_hat":          round(float(m_hat), 6),
        "v2_hat":         round(float(v2_hat), 8),
        "log_likelihood": round(log_lik, 4),
        "n_obs":          int(n),
        "bias_corrected": bool(bias_correct),
        "method":         "ou_mle_exact_andrews" if bias_correct else "ou_mle_exact",
    }


# ============================================================================
# Area 3: Kalman filter hedge ratio
# ============================================================================

def kalman_hedge_ratio(
    lp1: np.ndarray,
    lp2: np.ndarray,
    delta: float = 1e-4,
    Ve: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar Kalman filter for time-varying hedge ratio.

    State equation:   beta_t = beta_{t-1} + eta,    Var(eta) = delta
    Observation:      lp1_t = beta_t * lp2_t + eps,  Var(eps) = Ve

    Parameters
    ----------
    lp1 : log-price of asset 1
    lp2 : log-price of asset 2
    delta : state noise variance (controls adaptiveness)
    Ve : observation noise variance

    Returns
    -------
    (beta_series, P_series) — filtered beta and its variance at each time step.
    """
    n = len(lp1)
    beta = np.zeros(n)
    P = np.zeros(n)

    # Initialise with OLS on first 20 observations (or all if fewer)
    init_n = min(20, n)
    if init_n >= 2:
        X_init = np.column_stack([lp2[:init_n]])
        coefs, _, _, _ = np.linalg.lstsq(X_init, lp1[:init_n], rcond=None)
        beta[0] = coefs[0]
        P[0] = 1.0  # start with moderate uncertainty
    else:
        beta[0] = 1.0
        P[0] = 1.0

    for t in range(1, n):
        # Predict
        beta_pred = beta[t - 1]
        P_pred = P[t - 1] + delta

        # Update
        y_t = lp1[t]
        H_t = lp2[t]
        S = H_t * P_pred * H_t + Ve  # innovation variance
        K = P_pred * H_t / S          # Kalman gain
        innovation = y_t - beta_pred * H_t
        beta[t] = beta_pred + K * innovation
        P[t] = (1.0 - K * H_t) * P_pred

    return beta, P


def kalman_update_incremental(
    beta_prev: float,
    P_prev: float,
    lp1_t: float,
    lp2_t: float,
    delta: float = 1e-4,
    Ve: float = 1e-3,
) -> tuple[float, float]:
    """Single-step Kalman update for streaming use in the rolling loop.

    Returns (beta_new, P_new).
    """
    # Predict
    P_pred = P_prev + delta
    # Update
    S = lp2_t * P_pred * lp2_t + Ve
    K = P_pred * lp2_t / S
    innovation = lp1_t - beta_prev * lp2_t
    beta_new = beta_prev + K * innovation
    P_new = (1.0 - K * lp2_t) * P_pred
    return float(beta_new), float(P_new)


# ============================================================================
# Area 3b: 2D Kalman filter — cointegration with intercept
# ============================================================================

class KalmanCointegrationFilter:
    """2D Kalman filter: lp1_t = alpha_t + beta_t * lp2_t + eps_t.

    State:  x = [alpha, beta]^T,  F = I_2 (random walk)
    Q = diag(delta_alpha, delta_beta)
    R = Ve  (scalar observation noise)
    H_t = [1, lp2_t]

    The intercept alpha absorbs structural level shifts between the two
    log-price series, stabilising beta and naturally demeaning the spread
    (so mu -> ~0).  Setting delta_alpha=0 degenerates to the scalar
    Kalman filter in Area 3.
    """

    def __init__(
        self,
        delta_alpha: float = 1e-5,
        delta_beta: float = 1e-4,
        Ve: float = 1e-3,
    ) -> None:
        self.delta_alpha = delta_alpha
        self.delta_beta = delta_beta
        self.Ve = Ve
        self._alpha = 0.0
        self._beta = 1.0
        self._P = np.eye(2)  # 2x2 state covariance

    # ------------------------------------------------------------------
    # Batch initialisation
    # ------------------------------------------------------------------

    def fit_batch(
        self,
        lp1: np.ndarray,
        lp2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the full filter on a batch of observations.

        Parameters
        ----------
        lp1, lp2 : log-price arrays of equal length n.

        Returns
        -------
        (alpha_series, beta_series, P_series) where P_series is (n, 2, 2).
        """
        n = len(lp1)
        alpha_out = np.zeros(n)
        beta_out = np.zeros(n)
        P_out = np.zeros((n, 2, 2))

        # Initialise with OLS *with intercept* on first 20 obs
        init_n = min(20, n)
        if init_n >= 3:
            X_init = np.column_stack([np.ones(init_n), lp2[:init_n]])
            coefs, _, _, _ = np.linalg.lstsq(X_init, lp1[:init_n], rcond=None)
            self._alpha = float(coefs[0])
            self._beta = float(coefs[1])
        else:
            self._alpha = 0.0
            self._beta = 1.0
        self._P = np.eye(2)

        alpha_out[0] = self._alpha
        beta_out[0] = self._beta
        P_out[0] = self._P.copy()

        Q_mat = np.diag([self.delta_alpha, self.delta_beta])

        for t in range(1, n):
            # Predict
            x_pred = np.array([self._alpha, self._beta])
            P_pred = self._P + Q_mat

            # Observation model: H_t = [1, lp2_t]
            H_t = np.array([1.0, lp2[t]])
            y_pred = H_t @ x_pred
            innovation = lp1[t] - y_pred
            S = H_t @ P_pred @ H_t + self.Ve
            K = (P_pred @ H_t) / S  # (2,) Kalman gain

            # Update
            x_new = x_pred + K * innovation
            self._P = P_pred - np.outer(K, H_t) @ P_pred
            self._alpha = float(x_new[0])
            self._beta = float(x_new[1])

            alpha_out[t] = self._alpha
            beta_out[t] = self._beta
            P_out[t] = self._P.copy()

        return alpha_out, beta_out, P_out

    # ------------------------------------------------------------------
    # Single-step incremental update
    # ------------------------------------------------------------------

    def update(self, lp1_t: float, lp2_t: float) -> tuple[float, float]:
        """Single-step Kalman update for streaming use.

        Returns (alpha, beta) after incorporating the new observation.
        """
        Q_mat = np.diag([self.delta_alpha, self.delta_beta])

        # Predict
        P_pred = self._P + Q_mat
        x_pred = np.array([self._alpha, self._beta])

        # Update
        H_t = np.array([1.0, lp2_t])
        S = H_t @ P_pred @ H_t + self.Ve
        K = (P_pred @ H_t) / S
        innovation = lp1_t - H_t @ x_pred
        x_new = x_pred + K * innovation
        self._P = P_pred - np.outer(K, H_t) @ P_pred

        self._alpha = float(x_new[0])
        self._beta = float(x_new[1])
        return self._alpha, self._beta

    # ------------------------------------------------------------------
    # Reconstruct from saved state
    # ------------------------------------------------------------------

    @classmethod
    def from_state(
        cls,
        alpha: float,
        beta: float,
        P: np.ndarray,
        delta_alpha: float = 1e-5,
        delta_beta: float = 1e-4,
        Ve: float = 1e-3,
    ) -> "KalmanCointegrationFilter":
        """Reconstruct a filter from previously saved state."""
        obj = cls(delta_alpha=delta_alpha, delta_beta=delta_beta, Ve=Ve)
        obj._alpha = alpha
        obj._beta = beta
        obj._P = np.array(P).reshape(2, 2)
        return obj

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def state(self) -> dict:
        """Return full filter state for serialisation."""
        return {
            "alpha": self._alpha,
            "beta": self._beta,
            "P": self._P.tolist(),
        }


# ============================================================================
# Area 4: ESTAR diagnostics
# ============================================================================

def terasvirta_linearity_test(
    z_daily: np.ndarray,
    d: int = 1,
) -> dict:
    """Terasvirta (1994) LM linearity test via Taylor expansion.

    Tests H0: linear AR(1) vs H1: STAR nonlinearity.
    Uses third-order Taylor expansion of the transition function.

    The auxiliary regression is:
        u_t = beta0 + beta1*z_{t-d} + beta2*z_{t-d}^2 + beta3*z_{t-d}^3 + e_t

    where u_t are OLS residuals from the linear AR(1).

    F-test on (beta2, beta3) = 0 tests for STAR-type nonlinearity.
    Specific test of beta2=0 (given beta3) distinguishes ESTAR (H02) vs LSTAR (H03).

    Parameters
    ----------
    z_daily : daily spread series
    d : delay parameter (default 1)

    Returns
    -------
    dict with F_stat, p_value, F_estar (H02), p_estar, recommendation.
    """
    from scipy.stats import f as f_dist

    n = len(z_daily)
    if n < d + 10:
        return {"F_stat": 0.0, "p_value": 1.0, "F_estar": 0.0, "p_estar": 1.0,
                "recommendation": "insufficient_data"}

    # Step 1: Linear AR(1) residuals
    y = z_daily[d:]
    z_lag = z_daily[:-d] if d > 0 else z_daily
    # Trim to same length
    min_len = min(len(y), len(z_lag))
    y = y[:min_len]
    z_lag = z_lag[:min_len]

    X_lin = np.column_stack([np.ones(min_len), z_lag])
    coefs_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    u = y - X_lin @ coefs_lin

    # Step 2: Auxiliary regression
    z2 = z_lag ** 2
    z3 = z_lag ** 3
    X_aux = np.column_stack([np.ones(min_len), z_lag, z2, z3])

    coefs_aux, _, _, _ = np.linalg.lstsq(X_aux, u, rcond=None)
    u_aux = u - X_aux @ coefs_aux

    # F-test: H0: beta2=beta3=0 (overall nonlinearity)
    SSR0 = float(np.sum(u ** 2))
    SSR1 = float(np.sum(u_aux ** 2))
    q = 2  # number of restrictions (beta2, beta3)
    k = X_aux.shape[1]
    n_obs = min_len

    if SSR1 > 0 and n_obs > k:
        F_stat = ((SSR0 - SSR1) / q) / (SSR1 / (n_obs - k))
        p_value = float(1.0 - f_dist.cdf(F_stat, q, n_obs - k))
    else:
        F_stat = 0.0
        p_value = 1.0

    # ESTAR-specific test: H02: beta2=0 (given beta1, beta3)
    # Restricted model: regression on [1, z_lag, z3] only
    X_restr = np.column_stack([np.ones(min_len), z_lag, z3])
    coefs_restr, _, _, _ = np.linalg.lstsq(X_restr, u, rcond=None)
    u_restr = u - X_restr @ coefs_restr
    SSR_restr = float(np.sum(u_restr ** 2))

    if SSR1 > 0 and n_obs > k:
        F_estar = ((SSR_restr - SSR1) / 1) / (SSR1 / (n_obs - k))
        p_estar = float(1.0 - f_dist.cdf(F_estar, 1, n_obs - k))
    else:
        F_estar = 0.0
        p_estar = 1.0

    # Decision
    if p_value < 0.05:
        if p_estar < 0.05:
            recommendation = "ESTAR"
        else:
            recommendation = "LSTAR"
    else:
        recommendation = "linear"

    return {
        "F_stat": round(F_stat, 4),
        "p_value": round(p_value, 6),
        "F_estar": round(F_estar, 4),
        "p_estar": round(p_estar, 6),
        "recommendation": recommendation,
        "n_obs": n_obs,
    }


def kss_test(
    z_daily: np.ndarray,
    max_lag: int | None = None,
) -> dict:
    """KSS (2003) nonlinear unit-root test for ESTAR processes.

    Estimates: Delta z_t = delta * z^3_{t-1} + sum(phi_j * Delta z_{t-j}) + eps

    Under H0 (unit root): delta = 0.
    Critical values from Kapetanios, Shin & Snell (2003) Table 1 (Case 2: demeaned).

    Parameters
    ----------
    z_daily : daily spread series
    max_lag : number of augmenting lags (default: int(12*(n/100)^{1/4}))

    Returns
    -------
    dict with t_stat, critical_values, reject_5pct, n_obs.
    """
    z = z_daily - z_daily.mean()  # demean (Case 2)
    n = len(z)

    if max_lag is None:
        max_lag = int(12 * (n / 100.0) ** 0.25)
    max_lag = min(max_lag, n // 4)

    dz = np.diff(z)
    z_lag = z[:-1]
    z_cubed = z_lag ** 3

    # Build regression matrix
    n_eff = len(dz) - max_lag
    if n_eff < 10:
        return {"t_stat": 0.0, "critical_values": {}, "reject_5pct": False,
                "n_obs": n_eff}

    y = dz[max_lag:]
    X_parts = [z_cubed[max_lag:].reshape(-1, 1)]

    for j in range(1, max_lag + 1):
        X_parts.append(dz[max_lag - j : -j if j < len(dz) - max_lag + max_lag - j + 1 else None]
                       .reshape(-1, 1)[:n_eff])

    # Safer lag construction
    X_parts_clean = [z_cubed[max_lag:].reshape(-1, 1)]
    for j in range(1, max_lag + 1):
        lag_j = dz[max_lag - j : max_lag - j + n_eff]
        X_parts_clean.append(lag_j.reshape(-1, 1))

    X = np.hstack(X_parts_clean)
    y = dz[max_lag : max_lag + n_eff]

    # OLS
    coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    delta_hat = coefs[0]
    resid = y - X @ coefs
    sigma = float(np.std(resid, ddof=X.shape[1]))

    # t-statistic for delta
    XtX_inv = np.linalg.pinv(X.T @ X)
    se_delta = float(np.sqrt(max(sigma ** 2 * XtX_inv[0, 0], 1e-30)))
    t_stat = float(delta_hat / se_delta) if se_delta > 0 else 0.0

    # Critical values from KSS Table 1, Case 2 (demeaned), asymptotic
    critical_values = {
        "1pct": -3.48,
        "5pct": -2.93,
        "10pct": -2.66,
    }

    return {
        "t_stat": round(t_stat, 4),
        "critical_values": critical_values,
        "reject_5pct": bool(t_stat < critical_values["5pct"]),
        "n_obs": n_eff,
        "max_lag": max_lag,
    }


def determine_nonlinearity(
    z_daily: np.ndarray,
    dt: float = 1.0 / 252,
) -> dict:
    """Determine whether the spread exhibits ESTAR-type nonlinearity.

    Combines the Terasvirta linearity test and the KSS unit-root test.

    Decision logic:
      - If Terasvirta rejects linearity AND recommends ESTAR: use ESTAR
      - If KSS rejects unit root: supports mean-reversion (linear or ESTAR)
      - If both tests fail to reject: recommend linear OU

    Returns dict with all test results and final recommendation.
    """
    terasvirta = terasvirta_linearity_test(z_daily, d=1)
    kss = kss_test(z_daily)

    # Combine
    estar_supported = (
        terasvirta["recommendation"] == "ESTAR"
        and terasvirta["p_value"] < 0.05
    )
    mean_reverting = kss["reject_5pct"]

    if estar_supported and mean_reverting:
        recommendation = "ESTAR_mean_reverting"
    elif estar_supported and not mean_reverting:
        recommendation = "ESTAR_weak_evidence"
    elif mean_reverting:
        recommendation = "linear_mean_reverting"
    else:
        recommendation = "no_clear_evidence"

    return {
        "terasvirta": terasvirta,
        "kss": kss,
        "estar_supported": bool(estar_supported),
        "mean_reverting": bool(mean_reverting),
        "recommendation": recommendation,
    }
