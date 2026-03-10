#!/usr/bin/env python3
"""
Enhanced model validation backtest (v2) for the historical calibration pipeline.

Coverage improvements over the original:
  - Hourly evaluation granularity (35+ comparison points vs 6 daily)
  - Ensemble Hurst estimation (median of 5 working estimators)
  - Hedge ratio clamping to economic bounds [0.3, 2.0]
  - Realised-vol scaling to correct CIR underestimation
  - Blowup detection (rho_ols >= 1.0 flagging)
  - Coverage excludes trivial step 0 (all paths start at Z0)
  - Pooled PIT uniformity test across all windows
  - Per-step CRPS (proper scoring rule)

Original features retained:
  - Dual horizons: 5-day AND 10-day forward
  - 400 eval dates
  - Extended metrics: PIT, energy score, KS tests, ACF, skew/kurtosis,
    tracking error, MAE

Usage:
    python scripts/historical_backtest_v2.py \\
        --data-dir data/historical --results-dir results/historical \\
        --n-eval 400 --n-paths 1000 --seed 42

    # Reproduce old behaviour (daily, single H, no clamp, no RV scaling):
    python scripts/historical_backtest_v2.py \\
        --eval-granularity daily --h-method log_qv \\
        --no-hedge-clamp --no-rv-scaling
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from historical_backtest import (
    simulate_fbm_cholesky_np,
    simulate_cir_exact_np,
    simulate_spread_euler_np,
    compute_backtest_metrics,
    select_eval_dates,
    CT, NYMEX_DAY_HOURS,
)

# Hedge ratio economic bounds (HO/RB are both refined CL products)
HEDGE_RATIO_BOUNDS = (0.3, 2.0)

# Working H estimator keys (exclude broken Whittle=0.99 and Variogram=0.01)
ENSEMBLE_H_KEYS = ["H_log_qv", "H_seg_sig", "H_dfa", "H_rs", "H_gph"]

N_BARS_PER_DAY = len(NYMEX_DAY_HOURS)  # 7


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _autocorrelation(x: np.ndarray, lag: int) -> float:
    """Sample autocorrelation at given lag."""
    n = len(x)
    if n <= lag:
        return np.nan
    xm = x - x.mean()
    c0 = float(np.dot(xm, xm))
    if c0 == 0:
        return 0.0
    clag = float(np.dot(xm[:n - lag], xm[lag:]))
    return clag / c0


def _get_ensemble_H(cal: dict, method: str = "ensemble") -> float | None:
    """Extract Hurst exponent from calibration record.

    method="ensemble": median of 5 working estimators (robust).
    method="log_qv":   single estimator (original behaviour).
    """
    if method == "ensemble":
        candidates = []
        for key in ENSEMBLE_H_KEYS:
            val = cal.get(key)
            if val is not None and np.isfinite(val) and 0.05 < val < 0.95:
                candidates.append(val)
        if not candidates:
            return None
        return float(np.median(candidates))
    else:
        key = f"H_{method}" if not method.startswith("H_") else method
        H = cal.get(key) or cal.get("H_log_qv")
        if H is None or not np.isfinite(H):
            return None
        return float(np.clip(H, 0.05, 0.95))


def _compute_rv_scale(
    rv_df, rv_col: str, eval_date: str,
    all_dates, date_to_idx: dict,
    theta_cir: float,
    lookback: int = 20,
    threshold: float = 1.5,
) -> float:
    """Compute realised-vol scaling factor.

    If recent 20-day mean annualised RV exceeds theta_CIR by more than
    `threshold`, returns sqrt(ratio) so that simulation variance V can be
    scaled by ratio (i.e. sqrt(V) scaled by sqrt(ratio)).
    """
    cal_idx = date_to_idx.get(eval_date)
    if cal_idx is None or theta_cir <= 0:
        return 1.0

    start_idx = max(0, cal_idx - lookback)
    recent_dates = set(all_dates[start_idx:cal_idx])

    rv_mask = rv_df["trading_date"].dt.date.isin(recent_dates)
    rv_recent = rv_df.loc[rv_mask, rv_col].dropna().values

    if len(rv_recent) < 5:
        return 1.0

    rv_annual = float(np.mean(rv_recent)) * 252.0
    r_scale = rv_annual / theta_cir

    if r_scale > threshold:
        return math.sqrt(r_scale)
    return 1.0


# ---------------------------------------------------------------------------
# Extended metrics
# ---------------------------------------------------------------------------
def compute_backtest_metrics_v2(
    Z_sim: np.ndarray, Z_actual: np.ndarray,
) -> dict:
    """Extended backtest metrics.

    Coverage excludes step 0 (trivially within band since all paths
    start at Z0).  PIT values also exclude step 0.

    Parameters
    ----------
    Z_sim : (M, K+1) simulated spread paths.
    Z_actual : (K+1,) observed spread path.

    Returns
    -------
    dict with coverage_90, rmse, variance_ratio, terminal_percentile,
    pit_values, pit_ks_stat/pvalue, mean_crps, energy_score,
    ks_returns_stat/pvalue, acf_comparison, skew/kurtosis,
    tracking_error_pctls, mean_absolute_error, max_deviation.
    """
    from scipy import stats as sp_stats

    # Base metrics from v1 (includes step-0 coverage — we override below)
    base = compute_backtest_metrics(Z_sim, Z_actual)

    M, Kp1 = Z_sim.shape
    K = Kp1 - 1

    # --- Override coverage: exclude step 0 ---
    if K >= 1:
        q05 = np.percentile(Z_sim[:, 1:], 5, axis=0)
        q95 = np.percentile(Z_sim[:, 1:], 95, axis=0)
        within = (Z_actual[1:] >= q05) & (Z_actual[1:] <= q95)
        base["coverage_90"] = round(float(within.mean()), 4)
    base["n_eval_points"] = K  # non-trivial comparison points

    # --- PIT values (exclude step 0) + KS test ---
    pit = np.array([
        float(np.mean(Z_sim[:, k] <= Z_actual[k]))
        for k in range(1, Kp1)
    ])
    base["pit_values"] = [round(float(p), 6) for p in pit]
    if len(pit) >= 4:
        ks_result = sp_stats.kstest(pit, "uniform")
        base["pit_ks_stat"] = round(float(ks_result.statistic), 6)
        base["pit_ks_pvalue"] = round(float(ks_result.pvalue), 6)
    else:
        base["pit_ks_stat"] = None
        base["pit_ks_pvalue"] = None

    # --- Per-step CRPS (proper scoring rule, exclude step 0) ---
    rng_es = np.random.default_rng(0)
    n_mc = min(500, M * (M - 1) // 2)
    idx_i = rng_es.integers(0, M, size=n_mc)
    idx_j = rng_es.integers(0, M, size=n_mc)

    crps_steps = []
    for k in range(1, Kp1):
        term1 = float(np.mean(np.abs(Z_sim[:, k] - Z_actual[k])))
        term2 = 0.5 * float(np.mean(np.abs(Z_sim[idx_i, k] - Z_sim[idx_j, k])))
        crps_steps.append(term1 - term2)
    base["mean_crps"] = round(float(np.mean(crps_steps)), 8) if crps_steps else None
    base["energy_score"] = round(crps_steps[-1], 8) if crps_steps else None

    # --- KS test: simulated vs actual returns ---
    actual_returns = np.diff(Z_actual)
    sim_returns = np.diff(Z_sim, axis=1)  # (M, K)
    sim_returns_pooled = sim_returns.ravel()

    if len(actual_returns) >= 3 and len(sim_returns_pooled) >= 3:
        ks_ret = sp_stats.ks_2samp(actual_returns, sim_returns_pooled)
        base["ks_returns_stat"] = round(float(ks_ret.statistic), 6)
        base["ks_returns_pvalue"] = round(float(ks_ret.pvalue), 6)
    else:
        base["ks_returns_stat"] = None
        base["ks_returns_pvalue"] = None

    # --- ACF comparison (lag 1, 2, 5) ---
    acf_lags = [1, 2, 5]
    actual_acf = {}
    sim_median_acf = {}
    for lag in acf_lags:
        if K >= lag + 2:
            actual_acf[lag] = round(_autocorrelation(actual_returns, lag), 6)
            per_path = np.array([
                _autocorrelation(sim_returns[m], lag)
                for m in range(M)
            ])
            per_path = per_path[np.isfinite(per_path)]
            sim_median_acf[lag] = round(float(np.median(per_path)), 6) if len(per_path) > 0 else None
        else:
            actual_acf[lag] = None
            sim_median_acf[lag] = None

    base["acf_comparison"] = {
        "actual_acf": actual_acf,
        "sim_median_acf": sim_median_acf,
    }

    # --- Skewness / kurtosis ---
    if len(actual_returns) >= 4:
        base["skew_actual"] = round(float(sp_stats.skew(actual_returns)), 6)
        base["kurtosis_actual"] = round(float(sp_stats.kurtosis(actual_returns)), 6)

        per_path_skew = np.array([
            float(sp_stats.skew(sim_returns[m])) for m in range(M)
        ])
        per_path_kurt = np.array([
            float(sp_stats.kurtosis(sim_returns[m])) for m in range(M)
        ])
        per_path_skew = per_path_skew[np.isfinite(per_path_skew)]
        per_path_kurt = per_path_kurt[np.isfinite(per_path_kurt)]

        base["skew_sim_median"] = round(float(np.median(per_path_skew)), 6) if len(per_path_skew) > 0 else None
        base["kurtosis_sim_median"] = round(float(np.median(per_path_kurt)), 6) if len(per_path_kurt) > 0 else None
    else:
        base["skew_actual"] = None
        base["kurtosis_actual"] = None
        base["skew_sim_median"] = None
        base["kurtosis_sim_median"] = None

    # --- Tracking error percentiles ---
    per_path_rmse = np.sqrt(np.mean((Z_sim - Z_actual[None, :]) ** 2, axis=1))
    base["tracking_error_pctls"] = {
        "p25": round(float(np.percentile(per_path_rmse, 25)), 6),
        "p50": round(float(np.percentile(per_path_rmse, 50)), 6),
        "p75": round(float(np.percentile(per_path_rmse, 75)), 6),
        "p95": round(float(np.percentile(per_path_rmse, 95)), 6),
    }

    # --- Mean absolute error (sim mean vs actual) ---
    sim_mean = Z_sim.mean(axis=0)
    base["mean_absolute_error"] = round(float(np.mean(np.abs(sim_mean - Z_actual))), 6)

    # --- Max deviation (sim mean vs actual) ---
    base["max_deviation"] = round(float(np.max(np.abs(sim_mean - Z_actual))), 6)

    return base


# ---------------------------------------------------------------------------
# Main backtest v2
# ---------------------------------------------------------------------------
def run_backtest_v2(
    data_dir: str,
    results_dir: str,
    pair_name: str = "petroleum",
    n_eval: int = 400,
    n_paths: int = 1000,
    horizons: list[int] | None = None,
    substeps: int = 10,
    base_seed: int = 42,
    # --- Coverage improvement parameters ---
    eval_granularity: str = "hourly",
    h_method: str = "ensemble",
    hedge_clamp: bool = True,
    rv_scaling: bool = True,
    rv_lookback: int = 20,
    rv_threshold: float = 1.5,
) -> dict:
    """Run forward-simulation backtest with coverage improvements.

    Parameters
    ----------
    eval_granularity : "hourly" compares against all hourly bars (35+ points
        per 5-day window); "daily" uses daily close only (6 points, original).
    h_method : "ensemble" uses median of 5 working estimators;
        "log_qv" uses single estimator (original behaviour).
    hedge_clamp : if True, clamp hedge ratio to [0.3, 2.0].
    rv_scaling : if True, scale CIR variance when recent RV >> theta_CIR.

    Returns dict with keys "horizon_5d", "horizon_10d", etc.
    """
    import pandas as pd

    if horizons is None:
        horizons = [5, 10]

    name_map = {"petroleum": ("HO", "RB")}
    name_a, name_b = name_map[pair_name]

    # Load calibrations
    cal_path = os.path.join(results_dir, pair_name, "calibrations.json")
    with open(cal_path) as f:
        cal_data = json.load(f)
    calibrations = cal_data["calibrations"]
    cal_by_date = {c["date"]: c for c in calibrations}
    cal_dates = sorted(cal_by_date.keys())
    print(f"  Loaded {len(calibrations)} calibration records")
    print(f"  Eval granularity: {eval_granularity}")
    print(f"  H method: {h_method}")
    print(f"  Hedge clamp: {hedge_clamp} {HEDGE_RATIO_BOUNDS}")
    print(f"  RV scaling: {rv_scaling} (lookback={rv_lookback}, threshold={rv_threshold})")

    # Load hourly data
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["is_day"] = df["hour_ct"].dt.hour.isin(NYMEX_DAY_HOURS)

    # Load daily RV for scaling
    rv_df = None
    rv_col = f"rv_{name_a}"
    if rv_scaling:
        rv_path = os.path.join(data_dir, pair_name, "daily_rv.csv")
        if os.path.exists(rv_path):
            rv_df = pd.read_csv(rv_path, parse_dates=["trading_date"])
            print(f"  Loaded {len(rv_df)} daily RV records")
        else:
            print(f"  WARNING: {rv_path} not found, disabling RV scaling")
            rv_scaling = False

    # Only dates with day-session bars
    day_df = df.loc[df["is_day"]]
    all_dates = sorted(day_df["date"].unique())
    all_dates_str = [str(d) for d in all_dates]
    date_to_idx = {d: i for i, d in enumerate(all_dates_str)}

    # Only calibration dates present in day-session data
    day_date_set = set(all_dates_str)
    cal_dates_valid = [d for d in cal_dates if d in day_date_set]

    combined_results = {}

    for forward_days in horizons:
        horizon_key = f"horizon_{forward_days}d"
        print(f"\n{'='*60}")
        print(f"  Horizon: {forward_days} trading days ({eval_granularity})")
        print(f"{'='*60}")

        # Select evaluation dates for this horizon
        eval_dates = select_eval_dates(cal_dates_valid, all_dates_str, n_eval, forward_days)
        print(f"  Selected {len(eval_dates)} evaluation dates")
        if not eval_dates:
            print("  WARNING: No eligible evaluation dates found")
            combined_results[horizon_key] = {"summary": {}, "windows": []}
            continue

        T = forward_days / 252.0
        # Euler substeps: 2 per hourly bar, or user-specified per day
        hourly_subs = 2

        windows = []
        all_pit_values = []  # pooled across all windows

        for wi, eval_date in enumerate(eval_dates):
            cal = cal_by_date[eval_date]

            # --- Ensemble H ---
            H = _get_ensemble_H(cal, method=h_method)
            if H is None:
                continue
            H = float(np.clip(H, 0.05, 0.95))

            # --- Parameters ---
            kappa0 = cal["kappa0"]
            delta_kappa = cal["delta_kappa"]
            gamma = cal["gamma"]
            mu = cal["mu"]
            alpha_cir = cal["alpha_cir"]
            theta_cir = cal["theta_cir"]
            xi_cir = cal["xi_cir"]
            hedge_ratio = cal["hedge_ratio"]
            rho_ols = cal.get("rho_ols")

            # --- Hedge ratio clamp ---
            hedge_ratio_raw = hedge_ratio
            if hedge_clamp:
                hedge_ratio = float(np.clip(hedge_ratio, *HEDGE_RATIO_BOUNDS))

            # --- Blowup detection (from prior study: rho >= 1.0 is perfect classifier) ---
            is_blowup = rho_ols is not None and rho_ols >= 1.0

            # --- V0 ---
            V0 = cal.get("V0_cir")
            if V0 is None or V0 <= 0:
                V0 = theta_cir

            # --- Enforce Feller ---
            feller_prod = 2.0 * alpha_cir * theta_cir * 0.95
            if feller_prod > 0:
                xi_cir_safe = min(xi_cir, math.sqrt(feller_prod))
            else:
                xi_cir_safe = xi_cir
            xi_cir_safe = max(xi_cir_safe, 0.01)

            # --- RV scaling ---
            vol_scale = 1.0
            if rv_scaling and rv_df is not None:
                vol_scale = _compute_rv_scale(
                    rv_df, rv_col, eval_date, all_dates, date_to_idx,
                    theta_cir, lookback=rv_lookback, threshold=rv_threshold,
                )

            # --- Forward data extraction ---
            eval_date_idx = date_to_idx.get(eval_date)
            if eval_date_idx is None:
                continue

            if eval_granularity == "hourly":
                # Z0: last bar of eval_date
                eval_date_obj = all_dates[eval_date_idx]
                eval_mask = (df["date"] == eval_date_obj) & df["is_day"]
                eval_bars = df.loc[eval_mask].sort_values("hour_bin")
                if len(eval_bars) == 0:
                    continue
                z0_p1 = float(eval_bars[f"close_{name_a}"].iloc[-1])
                z0_p2 = float(eval_bars[f"close_{name_b}"].iloc[-1])
                Z0 = math.log(z0_p1) - hedge_ratio * math.log(z0_p2)

                # Forward hourly bars (days 1..forward_days)
                end_idx = eval_date_idx + forward_days + 1
                if end_idx > len(all_dates):
                    continue
                fwd_dates_list = all_dates[eval_date_idx + 1 : end_idx]
                fwd_mask = df["date"].isin(fwd_dates_list) & df["is_day"]
                fwd_bars = df.loc[fwd_mask].sort_values("hour_bin")
                K_bars = len(fwd_bars)
                if K_bars < forward_days * 5:  # need >= 5 bars/day
                    continue

                p1_fwd = fwd_bars[f"close_{name_a}"].values
                p2_fwd = fwd_bars[f"close_{name_b}"].values
                Z_fwd = np.log(p1_fwd) - hedge_ratio * np.log(p2_fwd)
                Z_actual = np.concatenate([[Z0], Z_fwd])

                K_sim = K_bars * hourly_subs
                subs = hourly_subs

            else:  # daily (backward compatible)
                fwd_dates = all_dates[eval_date_idx : eval_date_idx + forward_days + 1]
                fwd_mask = df["date"].isin(fwd_dates) & df["is_day"]
                fwd_close = df.loc[fwd_mask].groupby("date").last()

                if len(fwd_close) < forward_days + 1:
                    continue

                p1_fwd = fwd_close[f"close_{name_a}"].values[: forward_days + 1]
                p2_fwd = fwd_close[f"close_{name_b}"].values[: forward_days + 1]
                Z_actual = np.log(p1_fwd) - hedge_ratio * np.log(p2_fwd)
                Z0 = Z_actual[0]

                K_bars = forward_days
                K_sim = K_bars * substeps
                subs = substeps

            # --- Simulate ---
            rng = np.random.default_rng(base_seed + wi + forward_days * 10000)
            B_H = simulate_fbm_cholesky_np(H, T, K_sim, n_paths, rng)
            V = simulate_cir_exact_np(
                n_paths, K_sim, T, alpha_cir, theta_cir,
                xi_cir_safe, V0, rng,
            )

            # Apply RV vol scaling (scale V, so sqrt(V) scales by vol_scale)
            if vol_scale > 1.0:
                V = V * (vol_scale ** 2)

            Z_sim_fine = simulate_spread_euler_np(
                B_H, V, Z0, mu, kappa0, delta_kappa, gamma, T, K_sim,
            )

            # Downsample to evaluation points
            bar_idx = np.arange(0, K_sim + 1, subs)
            Z_sim = Z_sim_fine[:, bar_idx]

            # Skip non-finite
            if not np.all(np.isfinite(Z_sim)):
                continue

            # --- Metrics ---
            metrics = compute_backtest_metrics_v2(Z_sim, Z_actual)

            # Collect PIT values for pooled test
            pit_vals = metrics.get("pit_values", [])
            all_pit_values.extend(pit_vals)

            window_record = {
                "eval_date": eval_date,
                "H": round(H, 4),
                "h_method": h_method,
                "kappa0": round(kappa0, 4),
                "delta_kappa": round(delta_kappa, 4),
                "alpha_cir": round(alpha_cir, 4),
                "theta_cir": round(theta_cir, 6),
                "xi_cir": round(xi_cir, 4),
                "V0": round(V0, 6),
                "mu": round(mu, 6),
                "hedge_ratio": round(hedge_ratio, 6),
                "hedge_ratio_raw": round(hedge_ratio_raw, 6),
                "hedge_clamped": hedge_ratio != hedge_ratio_raw,
                "rho_ols": round(rho_ols, 6) if rho_ols is not None else None,
                "is_blowup": is_blowup,
                "vol_scale": round(vol_scale, 4),
                "Z0": round(Z0, 6),
                "Z_actual_T": round(float(Z_actual[-1]), 6),
                "n_eval_points": metrics.get("n_eval_points", K_bars),
                "eval_granularity": eval_granularity,
                **metrics,
            }
            windows.append(window_record)

            if wi % 50 == 0 or wi == len(eval_dates) - 1:
                blowup_tag = " [BLOWUP]" if is_blowup else ""
                clamp_tag = " [clamp]" if hedge_ratio != hedge_ratio_raw else ""
                scale_tag = f" [rv*{vol_scale:.1f}]" if vol_scale > 1.0 else ""
                print(f"    [{wi+1}/{len(eval_dates)}] {eval_date}: "
                      f"cov={metrics['coverage_90']:.2f}  "
                      f"rmse={metrics['rmse']:.4f}  "
                      f"vr={metrics['variance_ratio']:.2f}  "
                      f"crps={metrics.get('mean_crps', 0):.4f}  "
                      f"pts={metrics.get('n_eval_points', '?')}"
                      f"{blowup_tag}{clamp_tag}{scale_tag}")

        # --- Summary ---
        if windows:
            from scipy import stats as sp_stats

            def _safe_mean(key, wlist):
                vals = [w[key] for w in wlist
                        if w.get(key) is not None and np.isfinite(w[key])]
                return round(float(np.mean(vals)), 6) if vals else None

            def _safe_median(key, wlist):
                vals = [w[key] for w in wlist
                        if w.get(key) is not None and np.isfinite(w[key])]
                return round(float(np.median(vals)), 6) if vals else None

            # Split by blowup
            normal = [w for w in windows if not w.get("is_blowup", False)]
            blowup = [w for w in windows if w.get("is_blowup", False)]
            clean = [w for w in windows if w["rmse"] < 1.0]
            n_hedge_clamped = sum(1 for w in windows if w.get("hedge_clamped", False))
            n_rv_scaled = sum(1 for w in windows if w.get("vol_scale", 1.0) > 1.0)

            # Pooled PIT test
            pit_arr = np.array(all_pit_values)
            pit_arr = pit_arr[np.isfinite(pit_arr)]
            if len(pit_arr) >= 10:
                pooled_ks = sp_stats.kstest(pit_arr, "uniform")
                pooled_pit_ks_stat = round(float(pooled_ks.statistic), 6)
                pooled_pit_ks_pvalue = round(float(pooled_ks.pvalue), 6)
            else:
                pooled_pit_ks_stat = None
                pooled_pit_ks_pvalue = None

            summary = {
                "n_eval_windows": len(windows),
                "n_blowup_rho": len(blowup),
                "n_blowup_rmse": len(windows) - len(clean),
                "n_hedge_clamped": n_hedge_clamped,
                "n_rv_scaled": n_rv_scaled,
                "eval_granularity": eval_granularity,
                "h_method": h_method,
                "hedge_clamp": hedge_clamp,
                "rv_scaling": rv_scaling,
                # All windows
                "mean_coverage": _safe_mean("coverage_90", windows),
                "mean_rmse": _safe_mean("rmse", windows),
                "mean_variance_ratio": _safe_mean("variance_ratio", windows),
                "median_variance_ratio": _safe_median("variance_ratio", windows),
                "mean_crps": _safe_mean("mean_crps", windows),
                "mean_energy_score": _safe_mean("energy_score", windows),
                "mean_terminal_percentile": _safe_mean("terminal_percentile", windows),
                # Pooled PIT
                "pooled_pit_n": int(len(pit_arr)),
                "pooled_pit_ks_stat": pooled_pit_ks_stat,
                "pooled_pit_ks_pvalue": pooled_pit_ks_pvalue,
                # Normal (non-blowup rho) windows
                "normal_n": len(normal),
                "normal_coverage": _safe_mean("coverage_90", normal),
                "normal_rmse": _safe_mean("rmse", normal),
                "normal_variance_ratio": _safe_mean("variance_ratio", normal),
                "normal_crps": _safe_mean("mean_crps", normal),
                # Trimmed (RMSE < 1.0)
                "trimmed_n": len(clean),
                "trimmed_coverage": _safe_mean("coverage_90", clean),
                "trimmed_rmse": _safe_mean("rmse", clean),
                "trimmed_variance_ratio_mean": _safe_mean("variance_ratio", clean),
                "trimmed_variance_ratio_median": _safe_median("variance_ratio", clean),
                "trimmed_crps": _safe_mean("mean_crps", clean),
            }
        else:
            summary = {"n_eval_windows": 0}
            pooled_pit_ks_stat = None
            pooled_pit_ks_pvalue = None

        horizon_result = {"summary": summary, "windows": windows}
        combined_results[horizon_key] = horizon_result

        # Print summary
        print(f"\n  --- {horizon_key} summary ---")
        if windows:
            print(f"  All ({len(windows)}): "
                  f"cov={summary['mean_coverage']:.3f}  "
                  f"vr={summary['mean_variance_ratio']:.3f}  "
                  f"crps={summary['mean_crps']:.4f}")
            print(f"  Normal ({summary['normal_n']}, "
                  f"excl {summary['n_blowup_rho']} blowups): "
                  f"cov={summary['normal_coverage']:.3f}  "
                  f"vr={summary['normal_variance_ratio']:.3f}")
            if summary.get("trimmed_n"):
                print(f"  Trimmed ({summary['trimmed_n']}): "
                      f"cov={summary['trimmed_coverage']:.3f}  "
                      f"vr_med={summary.get('trimmed_variance_ratio_median', 'N/A')}")
            print(f"  Pooled PIT: n={summary['pooled_pit_n']}, "
                  f"KS={pooled_pit_ks_stat}, p={pooled_pit_ks_pvalue}")
            print(f"  Fixes applied: "
                  f"{n_hedge_clamped} hedge-clamped, "
                  f"{n_rv_scaled} rv-scaled")
        else:
            print("  No valid evaluation windows")

    # Save combined results
    out_path = os.path.join(results_dir, pair_name, "backtest_v2.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(combined_results, f, indent=2)
    print(f"\n  Saved {out_path}")

    return combined_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Enhanced model validation backtest v2 (historical pipeline)"
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--results-dir", default="results/historical")
    parser.add_argument("--n-eval", type=int, default=400)
    parser.add_argument("--n-paths", type=int, default=1000)
    parser.add_argument("--horizons", default="5,10",
                        help="Comma-separated forward horizons in trading days (default: 5,10)")
    parser.add_argument("--substeps", type=int, default=10,
                        help="Euler sub-steps per day (daily mode only)")
    parser.add_argument("--seed", type=int, default=42)
    # Coverage improvement flags
    parser.add_argument("--eval-granularity", default="hourly",
                        choices=["hourly", "daily"],
                        help="Compare against hourly bars (35+ pts) or daily close (6 pts)")
    parser.add_argument("--h-method", default="ensemble",
                        help="H estimation: 'ensemble' (median of 5) or 'log_qv' (single)")
    parser.add_argument("--no-hedge-clamp", action="store_true",
                        help="Disable hedge ratio clamping to [0.3, 2.0]")
    parser.add_argument("--no-rv-scaling", action="store_true",
                        help="Disable realised-vol scaling")
    parser.add_argument("--rv-lookback", type=int, default=20,
                        help="Days for RV scaling lookback")
    parser.add_argument("--rv-threshold", type=float, default=1.5,
                        help="RV/theta_CIR ratio threshold for scaling")
    args = parser.parse_args()

    horizons = [int(h.strip()) for h in args.horizons.split(",")]

    print("=" * 60)
    print("Enhanced Model Validation Backtest (v2)")
    print(f"  Horizons: {horizons}")
    print(f"  n_eval: {args.n_eval}, n_paths: {args.n_paths}")
    print(f"  Eval granularity: {args.eval_granularity}")
    print(f"  H method: {args.h_method}")
    print(f"  Hedge clamp: {not args.no_hedge_clamp}")
    print(f"  RV scaling: {not args.no_rv_scaling}")
    print("=" * 60)
    t0 = time.perf_counter()

    run_backtest_v2(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        pair_name="petroleum",
        n_eval=args.n_eval,
        n_paths=args.n_paths,
        horizons=horizons,
        substeps=args.substeps,
        base_seed=args.seed,
        eval_granularity=args.eval_granularity,
        h_method=args.h_method,
        hedge_clamp=not args.no_hedge_clamp,
        rv_scaling=not args.no_rv_scaling,
        rv_lookback=args.rv_lookback,
        rv_threshold=args.rv_threshold,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n  Backtest v2 completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
