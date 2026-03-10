#!/usr/bin/env python3
"""
Unified cointegration test battery for spread pairs.

Provides a single entry point (full_battery) that runs all cointegration and
stationarity tests and returns standardized results. Used by:
  - Petroleum seasonal cointegration analysis
  - Equity pair screening
  - Crypto pair screening

All functions return dicts with at minimum: stat, p_value, reject_5pct.
"""
from __future__ import annotations
import sys, os, math, warnings
import numpy as np
import pandas as pd

# Project imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)
sys.path.insert(0, os.path.join(_script_dir, "crypto"))


# ---------------------------------------------------------------------------
# 1. ADF test
# ---------------------------------------------------------------------------
def run_adf(series: np.ndarray) -> dict:
    """Augmented Dickey-Fuller unit root test.

    H0: series has a unit root (non-stationary).
    Reject at 5% => evidence of stationarity.
    """
    from statsmodels.tsa.stattools import adfuller

    series = np.asarray(series, dtype=np.float64)
    series = series[np.isfinite(series)]

    if len(series) < 20:
        return {"stat": None, "p_value": None, "critical_values": {},
                "reject_5pct": False, "n_obs": len(series), "max_lag": None,
                "error": "insufficient_obs"}

    try:
        result = adfuller(series, autolag="AIC")
        stat, p_value, used_lag, n_obs, crit_vals, icbest = result
        return {
            "stat": round(float(stat), 4),
            "p_value": round(float(p_value), 6),
            "critical_values": {k: round(float(v), 4) for k, v in crit_vals.items()},
            "reject_5pct": bool(p_value < 0.05),
            "n_obs": int(n_obs),
            "max_lag": int(used_lag),
        }
    except Exception as e:
        return {"stat": None, "p_value": None, "critical_values": {},
                "reject_5pct": False, "n_obs": len(series), "max_lag": None,
                "error": str(e)}


# ---------------------------------------------------------------------------
# 2. KPSS test
# ---------------------------------------------------------------------------
def run_kpss(series: np.ndarray) -> dict:
    """KPSS stationarity test.

    H0: series is stationary. Opposite of ADF.
    reject_5pct=True means evidence AGAINST stationarity.
    """
    from statsmodels.tsa.stattools import kpss

    series = np.asarray(series, dtype=np.float64)
    series = series[np.isfinite(series)]

    if len(series) < 20:
        return {"stat": None, "p_value": None, "critical_values": {},
                "reject_5pct": False, "n_obs": len(series),
                "error": "insufficient_obs"}

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning,
                                    message=".*interpolation.*")
            warnings.filterwarnings("ignore", message=".*p-value is smaller.*")
            warnings.filterwarnings("ignore", message=".*p-value is greater.*")
            stat, p_value, n_lags, crit_vals = kpss(series, regression="c")

        return {
            "stat": round(float(stat), 4),
            "p_value": round(float(p_value), 6),
            "critical_values": {k: round(float(v), 4) for k, v in crit_vals.items()},
            "reject_5pct": bool(p_value < 0.05),
            "n_obs": len(series),
        }
    except Exception as e:
        return {"stat": None, "p_value": None, "critical_values": {},
                "reject_5pct": False, "n_obs": len(series),
                "error": str(e)}


# ---------------------------------------------------------------------------
# 3. KSS nonlinear unit root test
# ---------------------------------------------------------------------------
def run_kss(z_daily: np.ndarray) -> dict:
    """KSS (2003) nonlinear unit root test for ESTAR processes.

    Delegates to kss_test in historical_bias_corrections.
    """
    z_daily = np.asarray(z_daily, dtype=np.float64)
    z_daily = z_daily[np.isfinite(z_daily)]

    if len(z_daily) < 30:
        return {"t_stat": None, "critical_values": {}, "reject_5pct": False,
                "n_obs": len(z_daily), "error": "insufficient_obs"}

    try:
        from historical_bias_corrections import kss_test
        return kss_test(z_daily)
    except Exception as e:
        return {"t_stat": None, "critical_values": {}, "reject_5pct": False,
                "n_obs": len(z_daily), "error": str(e)}


# ---------------------------------------------------------------------------
# 4. Engle-Granger cointegration test
# ---------------------------------------------------------------------------
def run_engle_granger(p1: np.ndarray, p2: np.ndarray) -> dict:
    """Engle-Granger two-step cointegration test.

    Takes RAW prices (not log). OLS is done internally on log-prices.
    Returns standardized dict with stat, p_value, reject_5pct plus extras.
    """
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    mask = np.isfinite(p1) & np.isfinite(p2) & (p1 > 0) & (p2 > 0)
    p1, p2 = p1[mask], p2[mask]

    if len(p1) < 30:
        return {"stat": None, "p_value": None, "reject_5pct": False,
                "hedge_ratio": None, "r_squared": None,
                "spread_mean": None, "spread_std": None,
                "n_obs": len(p1), "error": "insufficient_obs"}

    try:
        from historical_cointegration import engle_granger_test
        eg = engle_granger_test(p1, p2)

        return {
            "stat": eg.get("coint_stat"),
            "p_value": eg.get("coint_pvalue"),
            "reject_5pct": bool(eg.get("is_cointegrated", False)),
            "hedge_ratio": eg.get("hedge_ratio"),
            "intercept": eg.get("intercept"),
            "r_squared": eg.get("r_squared"),
            "spread_mean": eg.get("spread_mean"),
            "spread_std": eg.get("spread_std"),
            "spread_skew": eg.get("spread_skew"),
            "spread_kurt": eg.get("spread_kurt"),
            "adf_stat": eg.get("adf_stat"),
            "adf_pvalue": eg.get("adf_pvalue"),
            "n_obs": eg.get("n_obs", len(p1)),
        }
    except Exception as e:
        return {"stat": None, "p_value": None, "reject_5pct": False,
                "hedge_ratio": None, "r_squared": None,
                "spread_mean": None, "spread_std": None,
                "n_obs": len(p1), "error": str(e)}


# ---------------------------------------------------------------------------
# 5. Johansen cointegration test
# ---------------------------------------------------------------------------
def run_johansen(lp1: np.ndarray, lp2: np.ndarray,
                 det_order: int = 0, k_ar_diff: int = 5) -> dict:
    """Johansen cointegration test on log-prices.

    Uses statsmodels directly (not the crypto wrapper).
    Returns trace and max-eigenvalue statistics with 95% critical values.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    lp1 = np.asarray(lp1, dtype=np.float64)
    lp2 = np.asarray(lp2, dtype=np.float64)

    mask = np.isfinite(lp1) & np.isfinite(lp2)
    lp1, lp2 = lp1[mask], lp2[mask]

    if len(lp1) < k_ar_diff + 20:
        return {"trace_stats": None, "trace_crit_95": None,
                "max_eigen_stats": None, "max_eigen_crit_95": None,
                "n_cointegrating": 0, "n_obs": len(lp1),
                "error": "insufficient_obs"}

    try:
        data = np.column_stack([lp1, lp2])
        result = coint_johansen(data, det_order, k_ar_diff)

        trace_stats = result.lr1.tolist()
        trace_crit = result.cvt.tolist()       # [90%, 95%, 99%] per r
        max_eigen_stats = result.lr2.tolist()
        max_eigen_crit = result.cvm.tolist()

        trace_crit_95 = [row[1] for row in trace_crit]
        max_eigen_crit_95 = [row[1] for row in max_eigen_crit]

        n_coint = sum(
            1 for ts, cv in zip(trace_stats, trace_crit_95)
            if ts > cv
        )

        return {
            "trace_stats": trace_stats,
            "trace_crit_95": trace_crit_95,
            "max_eigen_stats": max_eigen_stats,
            "max_eigen_crit_95": max_eigen_crit_95,
            "n_cointegrating": n_coint,
            "n_obs": len(lp1),
        }
    except Exception as e:
        return {"trace_stats": None, "trace_crit_95": None,
                "max_eigen_stats": None, "max_eigen_crit_95": None,
                "n_cointegrating": 0, "n_obs": len(lp1),
                "error": str(e)}


# ---------------------------------------------------------------------------
# 6. Phillips-Ouliaris cointegration test
# ---------------------------------------------------------------------------
def run_phillips_ouliaris(lp1: np.ndarray, lp2: np.ndarray) -> dict:
    """Phillips-Ouliaris residual-based cointegration test.

    Step 1: OLS  lp1 = alpha + beta * lp2 + epsilon
    Step 2: Phillips-Perron Z_t statistic on OLS residuals
    Uses Newey-West HAC for long-run variance estimation.

    Critical values (asymptotic, 2 variables) for Z_t from
    Phillips & Ouliaris (1990) Table IIb:
        1%: -3.96,  5%: -3.37,  10%: -3.07
    """
    lp1 = np.asarray(lp1, dtype=np.float64)
    lp2 = np.asarray(lp2, dtype=np.float64)

    mask = np.isfinite(lp1) & np.isfinite(lp2)
    lp1, lp2 = lp1[mask], lp2[mask]
    n = len(lp1)

    if n < 30:
        return {"stat": None, "p_value": None, "reject_5pct": False,
                "hedge_ratio": None, "n_obs": n,
                "error": "insufficient_obs"}

    try:
        # Step 1: OLS regression
        X = np.column_stack([np.ones(n), lp2])
        coefs, _, _, _ = np.linalg.lstsq(X, lp1, rcond=None)
        alpha_hat, beta_hat = coefs
        resid = lp1 - X @ coefs

        # Step 2: Phillips-Perron Z_t on residuals
        # AR(1) on residuals: e_t = rho * e_{t-1} + u_t
        e_lag = resid[:-1]
        e_curr = resid[1:]
        n_pp = len(e_curr)

        # OLS: e_t = rho * e_{t-1} + u_t
        rho_hat = float(np.dot(e_lag, e_curr) / np.dot(e_lag, e_lag))
        u_hat = e_curr - rho_hat * e_lag
        sigma2_u = float(np.sum(u_hat ** 2) / n_pp)

        # Newey-West bandwidth
        bw = int(4.0 * (n / 100.0) ** (2.0 / 9.0))
        bw = max(bw, 1)

        # Long-run variance via Newey-West (Bartlett kernel)
        gamma_0 = float(np.sum(u_hat ** 2) / n_pp)
        lambda_sq = gamma_0
        for j in range(1, bw + 1):
            weight = 1.0 - j / (bw + 1.0)
            gamma_j = float(np.sum(u_hat[j:] * u_hat[:-j]) / n_pp)
            lambda_sq += 2.0 * weight * gamma_j

        # Standard error of rho_hat
        se_rho = math.sqrt(max(sigma2_u / np.dot(e_lag, e_lag), 1e-30))

        # Phillips-Perron Z_t statistic
        # Z_t = sqrt(gamma_0 / lambda_sq) * t_rho - 0.5 * (lambda_sq - gamma_0) / sqrt(lambda_sq) * n_pp * se_rho / sqrt(gamma_0)
        # Simplified:
        t_rho = (rho_hat - 1.0) / se_rho

        if lambda_sq > 0 and gamma_0 > 0:
            ratio = math.sqrt(gamma_0 / lambda_sq)
            correction = 0.5 * (lambda_sq - gamma_0) / math.sqrt(lambda_sq)
            Z_t = ratio * t_rho - correction * (n_pp * se_rho / math.sqrt(gamma_0))
        else:
            Z_t = t_rho

        Z_t = float(Z_t)

        # Critical values (Phillips & Ouliaris 1990, Table IIb, 2 variables)
        critical_values = {"1pct": -3.96, "5pct": -3.37, "10pct": -3.07}
        reject_5pct = bool(Z_t < critical_values["5pct"])

        # Rough p-value interpolation
        if Z_t < -3.96:
            p_value = 0.005  # below 1% CV
        elif Z_t < -3.37:
            # Interpolate between 1% and 5%
            p_value = 0.01 + (0.05 - 0.01) * (Z_t - (-3.96)) / ((-3.37) - (-3.96))
        elif Z_t < -3.07:
            # Interpolate between 5% and 10%
            p_value = 0.05 + (0.10 - 0.05) * (Z_t - (-3.37)) / ((-3.07) - (-3.37))
        elif Z_t < -2.50:
            # Extrapolate beyond 10%
            p_value = 0.10 + (0.25 - 0.10) * (Z_t - (-3.07)) / ((-2.50) - (-3.07))
        else:
            p_value = None  # beyond table range

        if p_value is not None:
            p_value = round(max(0.0, min(1.0, p_value)), 4)

        return {
            "stat": round(Z_t, 4),
            "p_value": p_value,
            "reject_5pct": reject_5pct,
            "critical_values": critical_values,
            "hedge_ratio": round(float(beta_hat), 6),
            "intercept": round(float(alpha_hat), 4),
            "nw_bandwidth": bw,
            "n_obs": n,
        }
    except Exception as e:
        return {"stat": None, "p_value": None, "reject_5pct": False,
                "hedge_ratio": None, "n_obs": n,
                "error": str(e)}


# ---------------------------------------------------------------------------
# 7. Fractional cointegration via GPH estimator
# ---------------------------------------------------------------------------
def run_fcvar(p_array: np.ndarray) -> dict:
    """Fractional cointegration test via GPH log-periodogram regression.

    Takes p_array = np.column_stack([p1, p2]) of raw prices.
    Computes spread via OLS on log-prices, then estimates the fractional
    differencing parameter d from the spread's periodogram.

    If 0 < d < 0.5: fractionally cointegrated (long memory, mean-reverting).
    If 0.5 <= d < 1.0: long memory, possibly non-stationary.
    """
    p_array = np.asarray(p_array, dtype=np.float64)

    if p_array.ndim != 2 or p_array.shape[1] < 2:
        return {"d_hat": None, "se_d": None, "H_implied": None,
                "is_fractionally_cointegrated": False, "bandwidth": None,
                "n_obs": 0, "error": "invalid_input_shape"}

    p1 = p_array[:, 0]
    p2 = p_array[:, 1]

    mask = np.isfinite(p1) & np.isfinite(p2) & (p1 > 0) & (p2 > 0)
    p1, p2 = p1[mask], p2[mask]
    n = len(p1)

    if n < 50:
        return {"d_hat": None, "se_d": None, "H_implied": None,
                "is_fractionally_cointegrated": False, "bandwidth": None,
                "n_obs": n, "error": "insufficient_obs"}

    try:
        # OLS on log prices to get spread
        lp1 = np.log(p1)
        lp2 = np.log(p2)
        X = np.column_stack([np.ones(n), lp2])
        coefs, _, _, _ = np.linalg.lstsq(X, lp1, rcond=None)
        spread = lp1 - X @ coefs

        # GPH (Geweke-Porter-Hudak) log-periodogram regression
        # Bandwidth: m = n^{0.5} (standard choice)
        m = int(n ** 0.5)
        m = max(m, 10)
        m = min(m, n // 2 - 1)

        # Periodogram at Fourier frequencies lambda_j = 2*pi*j/n, j=1,...,m
        freqs = np.array([2.0 * np.pi * j / n for j in range(1, m + 1)])
        log_freqs = np.log(2.0 * np.sin(freqs / 2.0))

        # Compute periodogram
        fft_vals = np.fft.fft(spread - spread.mean())
        I_j = (np.abs(fft_vals[1:m + 1]) ** 2) / (2.0 * np.pi * n)

        # Handle zeros in periodogram
        valid = I_j > 0
        if valid.sum() < 10:
            return {"d_hat": None, "se_d": None, "H_implied": None,
                    "is_fractionally_cointegrated": False, "bandwidth": m,
                    "n_obs": n, "error": "degenerate_periodogram"}

        log_I = np.log(I_j[valid])
        log_f = log_freqs[valid]

        # OLS: log(I_j) = c - 2d * log(2 sin(lambda_j / 2)) + eps
        X_gph = np.column_stack([np.ones(len(log_f)), log_f])
        coefs_gph, _, _, _ = np.linalg.lstsq(X_gph, log_I, rcond=None)
        d_hat = -coefs_gph[1] / 2.0

        # Standard error: pi^2 / (6 * sum((x - x_bar)^2))
        # The variance of the log-periodogram OLS is pi^2/6 for the residuals
        x_bar = log_f.mean()
        ss_x = float(np.sum((log_f - x_bar) ** 2))
        if ss_x > 0:
            se_d = math.sqrt((math.pi ** 2 / 6.0) / (4.0 * ss_x))
        else:
            se_d = float("inf")

        d_hat = float(d_hat)
        se_d = float(se_d)
        H_implied = d_hat + 0.5

        return {
            "d_hat": round(d_hat, 4),
            "se_d": round(se_d, 4),
            "H_implied": round(H_implied, 4),
            "is_fractionally_cointegrated": bool(0.0 < d_hat < 0.5),
            "bandwidth": m,
            "n_obs": n,
        }
    except Exception as e:
        return {"d_hat": None, "se_d": None, "H_implied": None,
                "is_fractionally_cointegrated": False, "bandwidth": None,
                "n_obs": n, "error": str(e)}


# ---------------------------------------------------------------------------
# 8. Terasvirta linearity test
# ---------------------------------------------------------------------------
def run_terasvirta(z_daily: np.ndarray) -> dict:
    """Terasvirta (1994) LM linearity test.

    Delegates to terasvirta_linearity_test in historical_bias_corrections.
    Tests H0: linear AR vs H1: STAR nonlinearity.
    """
    z_daily = np.asarray(z_daily, dtype=np.float64)
    z_daily = z_daily[np.isfinite(z_daily)]

    if len(z_daily) < 20:
        return {"F_stat": None, "p_value": None, "F_estar": None,
                "p_estar": None, "recommendation": "insufficient_data",
                "n_obs": len(z_daily), "error": "insufficient_obs"}

    try:
        from historical_bias_corrections import terasvirta_linearity_test
        return terasvirta_linearity_test(z_daily)
    except Exception as e:
        return {"F_stat": None, "p_value": None, "F_estar": None,
                "p_estar": None, "recommendation": "error",
                "n_obs": len(z_daily), "error": str(e)}


# ---------------------------------------------------------------------------
# 9. Rolling ADF
# ---------------------------------------------------------------------------
def rolling_adf(spread: np.ndarray, window: int = 252) -> pd.DataFrame:
    """Rolling ADF test on spread with given window size.

    Steps by 1 observation. Returns DataFrame with test results per window.
    """
    from statsmodels.tsa.stattools import adfuller

    spread = np.asarray(spread, dtype=np.float64)
    n = len(spread)

    if n < window + 10:
        return pd.DataFrame(columns=["start_idx", "end_idx", "adf_stat",
                                      "p_value", "reject_5pct", "reject_10pct"])

    records = []
    for i in range(n - window + 1):
        chunk = spread[i : i + window]

        # Skip windows with NaN
        if np.any(~np.isfinite(chunk)):
            continue

        try:
            result = adfuller(chunk, autolag="AIC")
            stat = float(result[0])
            pval = float(result[1])
            records.append({
                "start_idx": i,
                "end_idx": i + window - 1,
                "adf_stat": round(stat, 4),
                "p_value": round(pval, 6),
                "reject_5pct": bool(pval < 0.05),
                "reject_10pct": bool(pval < 0.10),
            })
        except Exception:
            continue

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 10. Full battery orchestrator
# ---------------------------------------------------------------------------
def full_battery(lp1: np.ndarray, lp2: np.ndarray,
                 spread: np.ndarray,
                 z_daily: np.ndarray | None = None) -> dict:
    """Run full cointegration and stationarity test battery.

    Parameters
    ----------
    lp1, lp2 : array-like
        Log-prices of the two assets.
    spread : array-like
        Pre-computed spread (may differ from OLS residual, e.g. Kalman beta).
    z_daily : array-like, optional
        Daily version of spread for KSS/Terasvirta. If None, uses spread.

    Returns
    -------
    dict with keys: adf, kpss, kss, engle_granger, johansen,
        phillips_ouliaris, fcvar, terasvirta,
        rolling_adf_fraction_5pct, rolling_adf_fraction_10pct
    """
    lp1 = np.asarray(lp1, dtype=np.float64)
    lp2 = np.asarray(lp2, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)

    if z_daily is None:
        z_daily = spread.copy()
    else:
        z_daily = np.asarray(z_daily, dtype=np.float64)

    # Raw prices for Engle-Granger
    p1 = np.exp(lp1)
    p2 = np.exp(lp2)

    # Raw price array for FCVAR
    p_array = np.column_stack([p1, p2])

    results = {}

    # --- Stationarity tests on spread ---
    results["adf"] = run_adf(spread)
    results["kpss"] = run_kpss(spread)
    results["kss"] = run_kss(z_daily)

    # --- Cointegration tests on price levels ---
    results["engle_granger"] = run_engle_granger(p1, p2)
    results["johansen"] = run_johansen(lp1, lp2)
    results["phillips_ouliaris"] = run_phillips_ouliaris(lp1, lp2)
    results["fcvar"] = run_fcvar(p_array)

    # --- Nonlinearity test ---
    results["terasvirta"] = run_terasvirta(z_daily)

    # --- Rolling ADF fractions ---
    radf = rolling_adf(spread)
    if len(radf) > 0:
        results["rolling_adf_fraction_5pct"] = round(
            float(radf["reject_5pct"].mean()), 4)
        results["rolling_adf_fraction_10pct"] = round(
            float(radf["reject_10pct"].mean()), 4)
    else:
        results["rolling_adf_fraction_5pct"] = None
        results["rolling_adf_fraction_10pct"] = None

    return results


# ---------------------------------------------------------------------------
# Simple test on simulated OU process
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)

    # Simulate OU process: dz = -kappa*(z - mu)*dt + sigma*dW
    n_steps = 1000
    dt = 1.0 / 252
    kappa, mu, sigma = 5.0, 0.0, 0.20
    z = np.zeros(n_steps)
    for t in range(1, n_steps):
        z[t] = z[t - 1] - kappa * (z[t - 1] - mu) * dt + sigma * math.sqrt(dt) * np.random.randn()

    # Simulate two cointegrated log-price series
    beta_true = 0.8
    lp2_sim = np.cumsum(0.001 * np.random.randn(n_steps))  # random walk
    lp1_sim = 0.5 + beta_true * lp2_sim + z               # cointegrated

    print("=" * 60)
    print("Cointegration Battery - Simulated OU Test")
    print("=" * 60)

    # Individual tests
    print("\n--- ADF on spread ---")
    adf_res = run_adf(z)
    print(f"  stat={adf_res['stat']}, p={adf_res['p_value']}, "
          f"reject_5pct={adf_res['reject_5pct']}")

    print("\n--- KPSS on spread ---")
    kpss_res = run_kpss(z)
    print(f"  stat={kpss_res['stat']}, p={kpss_res['p_value']}, "
          f"reject_5pct={kpss_res['reject_5pct']} (True = non-stationary)")

    print("\n--- Phillips-Ouliaris ---")
    po_res = run_phillips_ouliaris(lp1_sim, lp2_sim)
    print(f"  Z_t={po_res['stat']}, p={po_res['p_value']}, "
          f"reject_5pct={po_res['reject_5pct']}, beta={po_res.get('hedge_ratio')}")

    print("\n--- FCVAR (GPH) ---")
    p1_sim = np.exp(lp1_sim)
    p2_sim = np.exp(lp2_sim)
    fcvar_res = run_fcvar(np.column_stack([p1_sim, p2_sim]))
    print(f"  d_hat={fcvar_res['d_hat']}, se={fcvar_res['se_d']}, "
          f"H_implied={fcvar_res['H_implied']}, "
          f"frac_coint={fcvar_res['is_fractionally_cointegrated']}")

    print("\n--- Johansen ---")
    joh_res = run_johansen(lp1_sim, lp2_sim)
    print(f"  trace_stats={joh_res.get('trace_stats')}, "
          f"n_coint={joh_res.get('n_cointegrating')}")

    print("\n--- Rolling ADF (window=252) ---")
    radf = rolling_adf(z, window=252)
    if len(radf) > 0:
        frac5 = radf["reject_5pct"].mean()
        frac10 = radf["reject_10pct"].mean()
        print(f"  {len(radf)} windows, reject@5%={frac5:.1%}, reject@10%={frac10:.1%}")
    else:
        print("  Not enough data for window=252")

    # Full battery
    print("\n" + "=" * 60)
    print("Full Battery")
    print("=" * 60)
    battery = full_battery(lp1_sim, lp2_sim, z)
    for key, val in battery.items():
        if isinstance(val, dict):
            stat_key = "stat" if "stat" in val else "t_stat" if "t_stat" in val else "F_stat"
            p_key = "p_value" if "p_value" in val else "p_estar"
            s = val.get(stat_key, "N/A")
            p = val.get(p_key, "N/A")
            r = val.get("reject_5pct", "N/A")
            print(f"  {key:25s}: stat={s}, p={p}, reject_5pct={r}")
        else:
            print(f"  {key:25s}: {val}")

    print("\nAll tests completed successfully.")
