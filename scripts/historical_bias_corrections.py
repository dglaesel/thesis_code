#!/usr/bin/env python3
"""
Bias-correction and diagnostic functions for the historical calibration pipeline.

Four areas:
  1. kappa0 bias correction (Andrews median-unbiased, Kendall, multi-horizon)
  2. CIR MLE with multistart + Phillips-Yu jackknife
  3. Kalman filter hedge ratio
  4. ESTAR diagnostics (Terasvirta linearity test, KSS unit-root test)

All functions are pure (no side effects) and operate on numpy arrays.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import ncx2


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
# Area 2: CIR MLE with multistart + Phillips-Yu jackknife
# ============================================================================

def calibrate_cir_mle_multistart(
    rv_annual: np.ndarray,
    dt: float = 1.0 / 252,
    feller_penalty: float = 100.0,
    n_starts: int = 10,
    seed: int = 42,
) -> dict:
    """CIR MLE via ncx2 transition density with multi-start optimisation.

    dV = alpha*(theta - V)dt + xi*sqrt(V)dW

    Uses L-BFGS-B with bounds. Starting points: 1 moment-of-methods warm-start
    + 9 from a 3x3 grid on (alpha, xi).

    Parameters
    ----------
    rv_annual : annualised realised variance series
    dt : time step (default 1/252 for daily)
    feller_penalty : soft penalty weight for Feller violation
    n_starts : total number of optimisation starts
    seed : not used (deterministic grid), kept for API consistency

    Returns
    -------
    dict with alpha_cir, theta, xi, V0, loglik, feller_satisfied, method.
    """
    V = np.maximum(rv_annual, 1e-10)
    n = len(V) - 1

    if n < 5:
        theta = float(V.mean())
        return {
            "alpha_cir": 3.0, "theta": theta, "xi": 0.3,
            "V0": float(V[0]), "loglik": np.nan,
            "feller_satisfied": True, "method": "fallback",
        }

    # Moment-of-methods initial guess
    V_mean = float(V.mean())
    V_var = float(V.var())
    alpha_mom = 3.0
    theta_mom = V_mean
    xi_mom = max(0.1, math.sqrt(2.0 * alpha_mom * V_var / max(V_mean, 1e-10)))

    # Bounds
    alpha_bounds = (0.1, 100.0)
    theta_bounds = (1e-6, 10.0)
    xi_bounds = (0.01, 10.0)
    bounds = [alpha_bounds, theta_bounds, xi_bounds]

    def neg_loglik(params):
        alpha, theta, xi = params
        if alpha <= 0 or theta <= 0 or xi <= 0:
            return 1e10

        exp_adt = math.exp(-alpha * dt)
        c = xi * xi * (1.0 - exp_adt) / (4.0 * alpha)
        if c <= 1e-30:
            return 1e10
        df = 4.0 * alpha * theta / (xi * xi)

        ll = 0.0
        for i in range(n):
            nc = V[i] * exp_adt / c
            if nc < 0:
                return 1e10
            x = V[i + 1] / c
            if x <= 0:
                return 1e10
            lp = ncx2.logpdf(x, df, nc)
            if not np.isfinite(lp):
                return 1e10
            ll += lp - math.log(c)

        # Soft Feller penalty
        feller_margin = 2.0 * alpha * theta - xi * xi
        penalty = 0.0
        if feller_margin < 0:
            penalty = feller_penalty * feller_margin ** 2

        return -ll + penalty

    # Build starting points: MoM + 3x3 grid on (alpha, xi)
    alpha_grid = [1.0, 5.0, 15.0]
    xi_grid = [0.1, 0.5, 1.5]
    starts = [(alpha_mom, theta_mom, xi_mom)]
    for a0 in alpha_grid:
        for x0 in xi_grid:
            starts.append((a0, theta_mom, x0))

    best_val = 1e20
    best_params = (alpha_mom, theta_mom, xi_mom)

    for s in starts[:n_starts]:
        try:
            result = minimize(
                neg_loglik, list(s),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-10},
            )
            if result.fun < best_val:
                best_val = result.fun
                best_params = tuple(result.x)
        except Exception:
            continue

    alpha, theta, xi = best_params
    feller_ok = 2.0 * alpha * theta > xi * xi

    # If Feller violated, reduce xi
    if not feller_ok:
        xi = math.sqrt(2.0 * alpha * theta * 0.95)
        xi = max(xi, 0.01)
        feller_ok = True

    return {
        "alpha_cir": round(float(alpha), 4),
        "theta": round(float(theta), 6),
        "xi": round(float(xi), 4),
        "V0": round(float(V[0]), 6),
        "loglik": round(float(-best_val), 2),
        "feller_satisfied": bool(feller_ok),
        "method": "mle_multistart",
    }


def phillips_yu_jackknife_alpha(
    rv_annual: np.ndarray,
    alpha_full: float,
    dt: float = 1.0 / 252,
) -> dict:
    """Phillips-Yu (2005) half-sample jackknife for CIR mean-reversion speed.

    alpha_jack = 2 * alpha_full - 0.5 * (alpha_half1 + alpha_half2)

    This removes the O(1/n) bias in alpha_cir estimation.

    Parameters
    ----------
    rv_annual : annualised realised variance series
    alpha_full : alpha estimated from the full sample
    dt : time step

    Returns
    -------
    dict with alpha_jackknife, alpha_half1, alpha_half2, alpha_full.
    """
    V = np.maximum(rv_annual, 1e-10)
    n = len(V)
    mid = n // 2

    if mid < 10:
        return {
            "alpha_jackknife": alpha_full,
            "alpha_half1": alpha_full,
            "alpha_half2": alpha_full,
            "alpha_full": alpha_full,
        }

    def estimate_alpha_moments(v_sub):
        """Quick MoM alpha from an RV subsample."""
        if len(v_sub) < 5:
            return alpha_full
        # 5-day smoothed AR(1) for alpha
        smooth_window = min(5, len(v_sub) - 2)
        if smooth_window < 2:
            return alpha_full
        v_smooth = np.convolve(v_sub, np.ones(smooth_window) / smooth_window,
                               mode="valid")
        if len(v_smooth) < 3:
            return alpha_full
        v_lag = v_smooth[:-1]
        v_lead = v_smooth[1:]
        X = np.column_stack([np.ones(len(v_lag)), v_lag])
        coefs, _, _, _ = np.linalg.lstsq(X, v_lead, rcond=None)
        rho = float(np.clip(coefs[1], 0.01, 0.999))
        alpha = -math.log(rho) / dt
        return float(np.clip(alpha, 0.1, 200.0))

    alpha_h1 = estimate_alpha_moments(V[:mid])
    alpha_h2 = estimate_alpha_moments(V[mid:])

    alpha_jack = 2.0 * alpha_full - 0.5 * (alpha_h1 + alpha_h2)
    alpha_jack = float(np.clip(alpha_jack, 0.1, 200.0))

    return {
        "alpha_jackknife": round(alpha_jack, 4),
        "alpha_half1": round(alpha_h1, 4),
        "alpha_half2": round(alpha_h2, 4),
        "alpha_full": round(alpha_full, 4),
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
