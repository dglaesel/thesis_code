#!/usr/bin/env python3
"""
Enhanced model validation backtest (v2) for the historical calibration pipeline.

Extensions over historical_backtest.py:
  - Dual horizons: 5-day AND 10-day forward
  - 400 eval dates (up from 200)
  - Extended metrics: PIT values, energy score, KS tests, ACF comparison,
    skew/kurtosis, tracking error percentiles

Imports simulation functions from historical_backtest.py to avoid duplication.

Usage:
    python scripts/historical_backtest_v2.py \
        --data-dir data/historical --results-dir results/historical \
        --n-eval 400 --n-paths 1000 --seed 42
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


# ---------------------------------------------------------------------------
# Extended metrics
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


def compute_backtest_metrics_v2(
    Z_sim: np.ndarray, Z_actual: np.ndarray,
) -> dict:
    """Extended backtest metrics (superset of v1).

    Parameters
    ----------
    Z_sim : (M, K+1) simulated spread paths.
    Z_actual : (K+1,) observed spread path.

    Returns
    -------
    dict with all v1 metrics plus:
      pit_ks_stat, pit_ks_pvalue,
      energy_score,
      ks_returns_stat, ks_returns_pvalue,
      acf_comparison,
      skew_actual, kurtosis_actual, skew_sim_median, kurtosis_sim_median,
      tracking_error_pctls,
      mean_absolute_error, max_deviation.
    """
    from scipy import stats as sp_stats

    # Base metrics from v1
    base = compute_backtest_metrics(Z_sim, Z_actual)

    M, Kp1 = Z_sim.shape
    K = Kp1 - 1

    # --- PIT values + KS test against Uniform(0,1) ---
    pit = np.array([
        float(np.mean(Z_sim[:, k] <= Z_actual[k]))
        for k in range(Kp1)
    ])
    ks_result = sp_stats.kstest(pit, "uniform")
    base["pit_ks_stat"] = round(float(ks_result.statistic), 6)
    base["pit_ks_pvalue"] = round(float(ks_result.pvalue), 6)

    # --- Energy score (terminal only) ---
    Z_T_sim = Z_sim[:, -1]
    Z_T_actual = Z_actual[-1]

    # E[|Z_sim_T - Z_actual_T|]
    term1 = float(np.mean(np.abs(Z_T_sim - Z_T_actual)))

    # 0.5 * E[|Z_sim_i_T - Z_sim_j_T|], subsampled for efficiency
    rng_es = np.random.default_rng(0)
    n_pairs = min(500, M * (M - 1) // 2)
    idx_i = rng_es.integers(0, M, size=n_pairs)
    idx_j = rng_es.integers(0, M, size=n_pairs)
    term2 = 0.5 * float(np.mean(np.abs(Z_T_sim[idx_i] - Z_T_sim[idx_j])))

    base["energy_score"] = round(term1 - term2, 8)

    # --- KS test: simulated vs actual daily returns ---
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

    # --- Skewness / kurtosis: actual vs sim distribution ---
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
    per_path_rmse = np.sqrt(np.mean((Z_sim - Z_actual[None, :]) ** 2, axis=1))  # (M,)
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
) -> dict:
    """Run forward-simulation backtest at multiple horizons.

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

    # Load hourly data
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["is_day"] = df["hour_ct"].dt.hour.isin(NYMEX_DAY_HOURS)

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
        print(f"  Horizon: {forward_days} trading days")
        print(f"{'='*60}")

        # Select evaluation dates for this horizon
        eval_dates = select_eval_dates(cal_dates_valid, all_dates_str, n_eval, forward_days)
        print(f"  Selected {len(eval_dates)} evaluation dates")
        if not eval_dates:
            print("  WARNING: No eligible evaluation dates found")
            combined_results[horizon_key] = {"summary": {}, "windows": []}
            continue

        T = forward_days / 252.0
        K_sim = forward_days * substeps

        windows = []
        for wi, eval_date in enumerate(eval_dates):
            cal = cal_by_date[eval_date]

            # Extract parameters
            H = cal.get("H_log_qv") or cal.get("H_whittle")
            if H is None or not np.isfinite(H):
                continue
            H = float(np.clip(H, 0.05, 0.95))

            kappa0 = cal["kappa0"]
            delta_kappa = cal["delta_kappa"]
            gamma = cal["gamma"]
            mu = cal["mu"]
            alpha_cir = cal["alpha_cir"]
            theta_cir = cal["theta_cir"]
            xi_cir = cal["xi_cir"]
            hedge_ratio = cal["hedge_ratio"]

            V0 = cal.get("V0_cir")
            if V0 is None or V0 <= 0:
                V0 = theta_cir

            # Enforce Feller
            feller_prod = 2.0 * alpha_cir * theta_cir * 0.95
            if feller_prod > 0:
                xi_cir_safe = min(xi_cir, math.sqrt(feller_prod))
            else:
                xi_cir_safe = xi_cir
            xi_cir_safe = max(xi_cir_safe, 0.01)

            # Get actual forward spread
            eval_date_idx = date_to_idx.get(eval_date)
            if eval_date_idx is None:
                continue
            fwd_dates = all_dates[eval_date_idx : eval_date_idx + forward_days + 1]
            fwd_mask = df["date"].isin(fwd_dates) & df["is_day"]
            fwd_close = df.loc[fwd_mask].groupby("date").last()

            if len(fwd_close) < forward_days + 1:
                continue

            p1_fwd = fwd_close[f"close_{name_a}"].values[: forward_days + 1]
            p2_fwd = fwd_close[f"close_{name_b}"].values[: forward_days + 1]
            Z_actual = np.log(p1_fwd) - hedge_ratio * np.log(p2_fwd)

            Z0 = Z_actual[0]

            # Simulate
            rng = np.random.default_rng(base_seed + wi + forward_days * 10000)
            B_H = simulate_fbm_cholesky_np(H, T, K_sim, n_paths, rng)
            V = simulate_cir_exact_np(n_paths, K_sim, T, alpha_cir, theta_cir,
                                      xi_cir_safe, V0, rng)
            Z_sim_fine = simulate_spread_euler_np(B_H, V, Z0, mu, kappa0,
                                                  delta_kappa, gamma, T, K_sim)

            # Downsample to daily
            daily_idx = np.arange(0, K_sim + 1, substeps)
            Z_sim = Z_sim_fine[:, daily_idx]

            # Skip non-finite
            if not np.all(np.isfinite(Z_sim)):
                n_bad = int(np.sum(~np.isfinite(Z_sim)))
                print(f"    {eval_date}: skip (non-finite values in {n_bad} cells)")
                continue

            # Extended metrics
            metrics = compute_backtest_metrics_v2(Z_sim, Z_actual)
            window_record = {
                "eval_date": eval_date,
                "H": round(H, 4),
                "kappa0": round(kappa0, 4),
                "delta_kappa": round(delta_kappa, 4),
                "alpha_cir": round(alpha_cir, 4),
                "theta_cir": round(theta_cir, 6),
                "xi_cir": round(xi_cir, 4),
                "V0": round(V0, 6),
                "mu": round(mu, 6),
                "hedge_ratio": round(hedge_ratio, 6),
                "Z0": round(Z0, 6),
                "Z_actual_T": round(float(Z_actual[-1]), 6),
                **metrics,
            }
            windows.append(window_record)

            if wi % 50 == 0 or wi == len(eval_dates) - 1:
                print(f"    [{wi+1}/{len(eval_dates)}] {eval_date}: "
                      f"cov={metrics['coverage_90']:.2f}  "
                      f"rmse={metrics['rmse']:.4f}  "
                      f"var_ratio={metrics['variance_ratio']:.2f}  "
                      f"ES={metrics['energy_score']:.4f}  "
                      f"PIT_KS_p={metrics['pit_ks_pvalue']:.3f}")

        # Summary
        if windows:
            clean = [w for w in windows if w["rmse"] < 1.0]
            n_blowup = len(windows) - len(clean)

            def _safe_mean(key, wlist):
                vals = [w[key] for w in wlist if w.get(key) is not None and np.isfinite(w[key])]
                return round(float(np.mean(vals)), 6) if vals else None

            summary = {
                "n_eval_windows": len(windows),
                "n_blowup": n_blowup,
                "mean_coverage": _safe_mean("coverage_90", windows),
                "mean_rmse": _safe_mean("rmse", windows),
                "mean_variance_ratio": _safe_mean("variance_ratio", windows),
                "mean_terminal_percentile": _safe_mean("terminal_percentile", windows),
                "mean_energy_score": _safe_mean("energy_score", windows),
                "mean_pit_ks_stat": _safe_mean("pit_ks_stat", windows),
                "mean_pit_ks_pvalue": _safe_mean("pit_ks_pvalue", windows),
                "mean_ks_returns_stat": _safe_mean("ks_returns_stat", windows),
                "mean_mae": _safe_mean("mean_absolute_error", windows),
                "mean_max_deviation": _safe_mean("max_deviation", windows),
            }
            if clean:
                summary["trimmed_n"] = len(clean)
                summary["trimmed_coverage"] = _safe_mean("coverage_90", clean)
                summary["trimmed_rmse"] = _safe_mean("rmse", clean)
                summary["trimmed_variance_ratio_mean"] = _safe_mean("variance_ratio", clean)
                vr_vals = [w["variance_ratio"] for w in clean
                           if w.get("variance_ratio") is not None and np.isfinite(w["variance_ratio"])]
                summary["trimmed_variance_ratio_median"] = round(float(np.median(vr_vals)), 4) if vr_vals else None
                summary["trimmed_terminal_percentile"] = _safe_mean("terminal_percentile", clean)
                summary["trimmed_energy_score"] = _safe_mean("energy_score", clean)
        else:
            summary = {"n_eval_windows": 0}

        horizon_result = {"summary": summary, "windows": windows}
        combined_results[horizon_key] = horizon_result

        # Print summary
        print(f"\n  --- {horizon_key} summary ---")
        if windows:
            print(f"  Raw ({len(windows)}): coverage={summary['mean_coverage']:.3f}  "
                  f"rmse={summary['mean_rmse']:.4f}  "
                  f"var_ratio={summary['mean_variance_ratio']:.3f}  "
                  f"ES={summary['mean_energy_score']:.4f}")
            if summary.get("trimmed_n"):
                print(f"  Trimmed ({summary['trimmed_n']}, excl {n_blowup} blow-ups): "
                      f"coverage={summary['trimmed_coverage']:.3f}  "
                      f"rmse={summary['trimmed_rmse']:.4f}  "
                      f"var_ratio_med={summary['trimmed_variance_ratio_median']:.3f}  "
                      f"ES={summary['trimmed_energy_score']:.4f}")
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
                        help="Euler sub-steps per trading day")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    horizons = [int(h.strip()) for h in args.horizons.split(",")]

    print("=" * 60)
    print("Enhanced Model Validation Backtest (v2)")
    print(f"  Horizons: {horizons}")
    print(f"  n_eval: {args.n_eval}, n_paths: {args.n_paths}")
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
    )

    elapsed = time.perf_counter() - t0
    print(f"\n  Backtest v2 completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
