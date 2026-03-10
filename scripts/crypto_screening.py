#!/usr/bin/env python3
"""
Screening diagnostics for SOL/ETH crypto pair.

Adapts the equity screening battery for crypto-specific features:
  - 24/7 trading (no session boundaries)
  - Subsample 5-min -> daily for cointegration tests
  - Returns-based Kalman hedge ratio (delta=5e-4)
  - Funding rate analysis
  - Weekend effect analysis

Usage:
    python scripts/crypto_screening.py \
        --config config/crypto.yaml \
        --out-dir results/crypto/SOL_ETH
"""
from __future__ import annotations
import argparse, json, os, sys, yaml
import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from screening_diagnostics import hurst_all, halflife_mean_reversion, rolling_adf_fraction, cir_vol_clustering, hedge_ratio_kalman
from cointegration_battery import full_battery
from fourier_seasonal import deseasonalize


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _subsample_to_daily(bars: pd.DataFrame) -> pd.DataFrame:
    """Take last bar of each calendar day (288th bar or last available).

    Crypto trades 24/7, so every calendar day has bars.
    Returns a DataFrame with one row per calendar day.
    """
    df = bars.copy()
    df["date"] = df["timestamp"].dt.date
    # Last bar per calendar day
    daily = df.groupby("date").last().reset_index()
    return daily


def _compute_returns_kalman_spread(
    bars: pd.DataFrame,
    delta: float = 5e-4,
    Ve: float = 1e-3,
    init_window: int = 2880,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute returns-based Kalman hedge ratio and spread on 5-min bars.

    Returns (spread, beta_series) arrays of length n.
    """
    lp_a = np.log(bars["close_a"].values).astype(np.float64)
    lp_b = np.log(bars["close_b"].values).astype(np.float64)
    n = len(lp_a)

    beta = np.zeros(n)
    P = np.zeros(n)

    # OLS init on returns
    init_n = min(init_window, n)
    if init_n >= 20:
        dlp_a = np.diff(lp_a[:init_n])
        dlp_b = np.diff(lp_b[:init_n])
        denom = float(dlp_b @ dlp_b)
        beta[0] = float(dlp_b @ dlp_a / denom) if denom > 1e-30 else 1.0
    else:
        beta[0] = 1.0
    P[0] = 1.0

    for t in range(1, n):
        da = lp_a[t] - lp_a[t - 1]
        db = lp_b[t] - lp_b[t - 1]
        P_pred = P[t - 1] + delta
        S = db * P_pred * db + Ve
        if abs(S) < 1e-30:
            beta[t] = beta[t - 1]
            P[t] = P_pred
            continue
        K = P_pred * db / S
        innovation = da - beta[t - 1] * db
        beta[t] = beta[t - 1] + K * innovation
        P[t] = (1.0 - K * db) * P_pred

    spread = lp_a - beta * lp_b
    return spread, beta


# ---------------------------------------------------------------------------
# Funding rate analysis
# ---------------------------------------------------------------------------

def analyze_funding_rates(
    raw_dir: str,
    symbol_a: str,
    symbol_b: str,
) -> dict:
    """Load funding rates and compute annualized cost for long-short position.

    Binance perpetual futures charge funding every 8 hours (3x/day).
    Annualized rate = mean per-interval rate * 3 * 365.25.
    """
    results = {}
    for label, symbol in [("a", symbol_a), ("b", symbol_b)]:
        funding_dir = os.path.join(raw_dir, symbol, "funding")
        if not os.path.exists(funding_dir):
            results[f"mean_rate_{label}"] = None
            results[f"annualized_{label}"] = None
            continue

        csvs = sorted(f for f in os.listdir(funding_dir) if f.endswith(".csv"))
        rates = []
        for csv_file in csvs:
            path = os.path.join(funding_dir, csv_file)
            try:
                df = pd.read_csv(path)
                # Try known column name variants
                for col_name in ["funding_rate", "fundingRate", "lastFundingRate",
                                 "last_funding_rate"]:
                    if col_name in df.columns:
                        vals = pd.to_numeric(df[col_name], errors="coerce").dropna()
                        rates.extend(vals.tolist())
                        break
                else:
                    # Fallback: third column
                    cols = df.columns.tolist()
                    if len(cols) >= 3:
                        vals = pd.to_numeric(df[cols[2]], errors="coerce").dropna()
                        rates.extend(vals.tolist())
            except Exception:
                continue

        if rates:
            mean_rate = float(np.mean(rates))
            # 3 funding intervals per day * 365.25 days/year
            annualized = mean_rate * 3 * 365.25
            results[f"mean_rate_{label}"] = round(mean_rate, 8)
            results[f"annualized_{label}"] = round(annualized, 4)
            results[f"n_records_{label}"] = len(rates)
        else:
            results[f"mean_rate_{label}"] = None
            results[f"annualized_{label}"] = None
            results[f"n_records_{label}"] = 0

    # Net funding drag for long A / short B
    ann_a = results.get("annualized_a")
    ann_b = results.get("annualized_b")
    if ann_a is not None and ann_b is not None:
        # Long A pays rate_a; short B receives rate_b
        # Net cost = rate_a - rate_b (positive = drag)
        results["net_annualized_drag"] = round(ann_a - ann_b, 4)
    else:
        results["net_annualized_drag"] = None

    return results


# ---------------------------------------------------------------------------
# Weekend effect analysis
# ---------------------------------------------------------------------------

def analyze_weekend_effect(bars: pd.DataFrame, spread: np.ndarray) -> dict:
    """Compare spread volatility and returns on weekends vs weekdays.

    Crypto trades 24/7; weekends (Sat/Sun) may have different liquidity.
    """
    df = bars[["timestamp"]].copy()
    df["spread_ret"] = np.concatenate([[np.nan], np.diff(spread)])
    df["dow"] = df["timestamp"].dt.dayofweek  # 0=Mon, 6=Sun
    df["is_weekend"] = df["dow"].isin([5, 6])
    df = df.dropna(subset=["spread_ret"])

    weekend_rets = df.loc[df["is_weekend"], "spread_ret"].values
    weekday_rets = df.loc[~df["is_weekend"], "spread_ret"].values

    if len(weekend_rets) < 100 or len(weekday_rets) < 100:
        return {"error": "insufficient_data"}

    vol_weekend = float(np.std(weekend_rets))
    vol_weekday = float(np.std(weekday_rets))
    vol_ratio = vol_weekend / vol_weekday if vol_weekday > 1e-15 else np.nan

    mean_weekend = float(np.mean(weekend_rets))
    mean_weekday = float(np.mean(weekday_rets))

    # Welch t-test for mean difference
    from scipy.stats import ttest_ind
    t_stat, p_value = ttest_ind(weekend_rets, weekday_rets, equal_var=False)

    return {
        "vol_weekend": round(vol_weekend, 10),
        "vol_weekday": round(vol_weekday, 10),
        "vol_ratio_we_wd": round(vol_ratio, 4),
        "mean_ret_weekend": round(mean_weekend, 10),
        "mean_ret_weekday": round(mean_weekday, 10),
        "t_stat_mean_diff": round(float(t_stat), 4),
        "p_value_mean_diff": round(float(p_value), 4),
        "n_weekend_bars": len(weekend_rets),
        "n_weekday_bars": len(weekday_rets),
    }


# ---------------------------------------------------------------------------
# Vol clustering from 5-min data
# ---------------------------------------------------------------------------

def vol_clustering_from_5min(
    bars: pd.DataFrame,
    spread: np.ndarray,
    bars_per_day: int = 288,
) -> dict:
    """AR(1) on log(daily RV) where daily RV = sum of squared 5-min spread returns.

    This uses 5-min granularity to build daily RV, then tests for
    volatility clustering in the daily RV series.
    """
    df = bars[["timestamp"]].copy()
    df["date"] = df["timestamp"].dt.date
    df["spread_ret"] = np.concatenate([[np.nan], np.diff(spread)])

    daily_rv = (
        df.dropna(subset=["spread_ret"])
        .groupby("date")["spread_ret"]
        .apply(lambda x: float(np.sum(x.values ** 2)))
        .reset_index(name="rv")
    )

    if len(daily_rv) < 30:
        return {"error": "insufficient_daily_rv"}

    rv_values = daily_rv["rv"].values
    return cir_vol_clustering(rv_values)


# ---------------------------------------------------------------------------
# Main screening pipeline
# ---------------------------------------------------------------------------

def run_crypto_screening(config: dict, out_dir: str) -> dict:
    """Run the full screening battery for SOL/ETH crypto pair."""
    proc_dir = config["data"]["processed_dir"]
    raw_dir = config["data"]["raw_dir"]
    bars_file = config["data"]["bars_file"]
    bars_per_day = config["bars_per_day"]

    # IS/OOS dates from config
    is_start = config["dates"]["is_start"]
    is_end = config["dates"]["is_end"]
    oos_start = config["dates"]["oos_start"]

    sym_a = config["pair"]["asset_a"]
    sym_b = config["pair"]["asset_b"]
    pair_name = config["pair"]["pair_name"]

    kalman_delta = config["hedge"]["kalman_delta"]
    kalman_Ve = config["hedge"]["kalman_Ve"]
    init_window = config["hedge"]["init_window"]

    # ------------------------------------------------------------------
    # Step 1: Load 5-min bars
    # ------------------------------------------------------------------
    bars_path = os.path.join(proc_dir, bars_file)
    print(f"Loading 5-min bars from {bars_path}...")
    bars = pd.read_parquet(bars_path)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    n_total = len(bars)
    print(f"  {n_total} bars, {bars['timestamp'].min()} to {bars['timestamp'].max()}")

    # ------------------------------------------------------------------
    # Step 2: Subsample to daily (last close of each calendar day)
    # ------------------------------------------------------------------
    print("Subsampling to daily...")
    daily = _subsample_to_daily(bars)
    n_daily = len(daily)
    print(f"  {n_daily} daily observations")

    # ------------------------------------------------------------------
    # Step 3: Split IS/OOS
    # ------------------------------------------------------------------
    daily["date_str"] = daily["date"].astype(str)
    is_mask = (daily["date_str"] >= is_start) & (daily["date_str"] <= is_end)
    oos_mask = daily["date_str"] >= oos_start
    daily_is = daily[is_mask].reset_index(drop=True)
    daily_oos = daily[oos_mask].reset_index(drop=True)
    print(f"  IS: {len(daily_is)} days, OOS: {len(daily_oos)} days")

    # ------------------------------------------------------------------
    # Step 4: Compute returns-based Kalman hedge ratio and spread (5-min)
    # ------------------------------------------------------------------
    print("Computing returns-based Kalman hedge ratio on 5-min bars...")
    spread_5m, beta_5m = _compute_returns_kalman_spread(
        bars, delta=kalman_delta, Ve=kalman_Ve, init_window=init_window,
    )
    print(f"  mean hedge ratio: {np.mean(beta_5m):.4f}")
    print(f"  mean spread: {np.mean(spread_5m):.6f}, std: {np.std(spread_5m):.6f}")

    # Daily spread: subsample from 5-min spread
    bars_with_spread = bars.copy()
    bars_with_spread["spread_kalman"] = spread_5m
    bars_with_spread["date"] = bars_with_spread["timestamp"].dt.date
    daily_spread_df = bars_with_spread.groupby("date")["spread_kalman"].last().reset_index()
    daily_spread_df["date_str"] = daily_spread_df["date"].astype(str)

    spread_daily_full = daily_spread_df["spread_kalman"].values
    spread_daily_is = daily_spread_df.loc[
        (daily_spread_df["date_str"] >= is_start) & (daily_spread_df["date_str"] <= is_end),
        "spread_kalman",
    ].values
    spread_daily_oos = daily_spread_df.loc[
        daily_spread_df["date_str"] >= oos_start,
        "spread_kalman",
    ].values

    results = {
        "pair": pair_name,
        "n_bars_5m": n_total,
        "n_days": n_daily,
        "n_days_is": len(daily_is),
        "n_days_oos": len(daily_oos),
        "bars_per_day": bars_per_day,
    }

    # ------------------------------------------------------------------
    # Step 5: H estimators on daily spread
    # ------------------------------------------------------------------
    print("\n=== H Estimation (daily spread) ===")
    for label, sp in [("full", spread_daily_full), ("is", spread_daily_is), ("oos", spread_daily_oos)]:
        if len(sp) < 50:
            results[f"hurst_{label}"] = {"error": "insufficient_data"}
            continue
        print(f"  Running H estimators on {label} ({len(sp)} days)...")
        h_res = hurst_all(sp)
        results[f"hurst_{label}"] = {
            k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v)
            for k, v in h_res.items()
        }
        rec_h = h_res.get("recommended_H", np.nan)
        print(f"    recommended H = {rec_h:.4f}" if np.isfinite(rec_h) else f"    recommended H = N/A")

    # ------------------------------------------------------------------
    # Step 6: Cointegration battery on daily subsample
    # ------------------------------------------------------------------
    print("\n=== Cointegration Battery (daily) ===")
    for label, d_df, sp in [
        ("full", daily, spread_daily_full),
        ("is", daily_is, spread_daily_is),
        ("oos", daily_oos, spread_daily_oos),
    ]:
        if len(d_df) < 50:
            results[f"cointegration_{label}"] = {"error": "insufficient_data"}
            continue
        print(f"  Running cointegration battery on {label} ({len(d_df)} days)...")
        lp1 = np.log(d_df["close_a"].values.astype(np.float64))
        lp2 = np.log(d_df["close_b"].values.astype(np.float64))
        bat = full_battery(lp1, lp2, sp)
        # Strip non-serializable items
        clean_bat = {}
        for k, v in bat.items():
            if isinstance(v, dict):
                clean_bat[k] = {
                    kk: (round(vv, 6) if isinstance(vv, float) else vv)
                    for kk, vv in v.items()
                }
            else:
                clean_bat[k] = v
        results[f"cointegration_{label}"] = clean_bat
        adf_p = bat.get("adf", {}).get("p_value", "N/A")
        print(f"    ADF p-value: {adf_p}")

    # ------------------------------------------------------------------
    # Step 7: Deseasonalize with Fourier (annual + weekly)
    # ------------------------------------------------------------------
    print("\n=== Fourier Deseasonalization ===")
    deseas_results = {}
    if len(daily) >= 60:
        dates_dt = pd.to_datetime(daily["date"])

        # Annual pattern (period = 365 calendar days)
        print("  Fitting annual harmonics (period=365 days)...")
        try:
            annual_deseas = deseasonalize(
                spread_daily_full, dates_dt, n_harmonics_list=[2, 3],
            )
            for nh, info in annual_deseas.items():
                fit = info.get("fit_result", {})
                r2 = fit.get("r_squared", None)
                deseas_results[f"annual_h{nh}_r2"] = round(r2, 6) if r2 is not None else None
                print(f"    {nh} harmonics: R^2 = {r2:.6f}" if r2 is not None else f"    {nh} harmonics: error")
        except Exception as e:
            deseas_results["annual_error"] = str(e)

        # Weekly pattern (period = 7 calendar days)
        print("  Fitting weekly harmonics (period=7 days)...")
        try:
            from fourier_seasonal import fit_fourier_seasonal
            weekly_fit = fit_fourier_seasonal(
                spread_daily_full, dates_dt, n_harmonics=3, period_days=7,
            )
            deseas_results["weekly_h3_r2"] = round(weekly_fit["r_squared"], 6)
            print(f"    3 harmonics: R^2 = {weekly_fit['r_squared']:.6f}")
        except Exception as e:
            deseas_results["weekly_error"] = str(e)

    results["deseasonalization"] = deseas_results

    # ------------------------------------------------------------------
    # Step 8: Funding rate analysis
    # ------------------------------------------------------------------
    print("\n=== Funding Rate Analysis ===")
    funding = analyze_funding_rates(raw_dir, sym_a, sym_b)
    results["funding"] = funding
    if funding.get("net_annualized_drag") is not None:
        print(f"  Net annualized funding drag: {funding['net_annualized_drag']:.4f} "
              f"({100*funding['net_annualized_drag']:.2f}%)")
    else:
        print("  Funding data not available")

    # ------------------------------------------------------------------
    # Step 9: Weekend effects
    # ------------------------------------------------------------------
    print("\n=== Weekend Effect Analysis ===")
    weekend = analyze_weekend_effect(bars, spread_5m)
    results["weekend_effect"] = weekend
    if "vol_ratio_we_wd" in weekend:
        print(f"  Vol ratio (weekend/weekday): {weekend['vol_ratio_we_wd']:.4f}")
        print(f"  Mean return diff p-value: {weekend['p_value_mean_diff']:.4f}")

    # ------------------------------------------------------------------
    # Step 10: Vol clustering from 5-min data
    # ------------------------------------------------------------------
    print("\n=== Volatility Clustering (AR(1) on log daily RV) ===")
    vol_clust = vol_clustering_from_5min(bars, spread_5m, bars_per_day)
    results["vol_clustering"] = vol_clust
    if "rho" in vol_clust and not np.isnan(vol_clust["rho"]):
        print(f"  AR(1) rho: {vol_clust['rho']:.4f}, halflife: {vol_clust['halflife']:.1f} days")
        print(f"  R^2: {vol_clust['r_squared']:.4f}")

    # ------------------------------------------------------------------
    # Step 11: Half-life and rolling ADF on daily spread
    # ------------------------------------------------------------------
    print("\n=== Half-life & Rolling ADF ===")
    hl = halflife_mean_reversion(spread_daily_full)
    results["halflife_daily"] = {
        k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v)
        for k, v in hl.items()
    }
    # Convert halflife from bars (=days) to days explicitly
    hl_days = hl.get("halflife_bars", np.nan)
    print(f"  Half-life: {hl_days:.1f} days" if np.isfinite(hl_days) else "  Half-life: N/A")

    radf = rolling_adf_fraction(spread_daily_full, window=90)
    results["rolling_adf_90d"] = {
        k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v)
        for k, v in radf.items()
    }
    frac5 = radf.get("fraction_5pct", np.nan)
    print(f"  Rolling ADF (90d window): {100*frac5:.1f}% reject at 5%"
          if np.isfinite(frac5) else "  Rolling ADF: N/A")

    # ------------------------------------------------------------------
    # Step 12: Hedge ratio summary
    # ------------------------------------------------------------------
    print("\n=== Hedge Ratio Summary ===")
    results["hedge_ratio"] = {
        "method": "returns_kalman",
        "delta": kalman_delta,
        "mean": round(float(np.mean(beta_5m)), 6),
        "std": round(float(np.std(beta_5m)), 6),
        "min": round(float(np.min(beta_5m)), 6),
        "max": round(float(np.max(beta_5m)), 6),
        "final": round(float(beta_5m[-1]), 6),
    }
    print(f"  Mean beta: {np.mean(beta_5m):.4f}, std: {np.std(beta_5m):.4f}")
    print(f"  Range: [{np.min(beta_5m):.4f}, {np.max(beta_5m):.4f}]")

    # Also run the level-based Kalman from screening_diagnostics for comparison
    try:
        lp1_daily = np.log(daily["close_a"].values.astype(np.float64))
        lp2_daily = np.log(daily["close_b"].values.astype(np.float64))
        kal_level = hedge_ratio_kalman(lp1_daily, lp2_daily, delta=kalman_delta)
        results["hedge_ratio_level_comparison"] = {
            "method": "levels_kalman",
            "mean": round(kal_level["mean"], 6),
            "std": round(kal_level["std"], 6),
            "range": [round(kal_level["range"][0], 6), round(kal_level["range"][1], 6)],
        }
        print(f"  Level-based Kalman (comparison): mean={kal_level['mean']:.4f}")
    except Exception as e:
        results["hedge_ratio_level_comparison"] = {"error": str(e)}

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Screening diagnostics for SOL/ETH crypto pair",
    )
    parser.add_argument("--config", default="config/crypto.yaml",
                        help="Path to crypto YAML config")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: results.root from config)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    out_dir = args.out_dir or config["results"]["root"]
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"Crypto Screening: {config['pair']['pair_name']}")
    print("=" * 70)

    results = run_crypto_screening(config, out_dir)

    # Save results
    out_path = os.path.join(out_dir, "screening_results.json")

    def _default_serializer(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return str(obj)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=_default_serializer)
    print(f"\nResults saved to {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()
