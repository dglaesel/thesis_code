#!/usr/bin/env python3
"""
Cointegration analysis for historical commodity spread pairs.

Runs Engle-Granger cointegration tests and estimates hedge ratios at
three granularities:
  1. Full sample (entire IS+OOS period)
  2. Yearly
  3. Monthly

Reports where cointegration fails (p > 0.05) and tracks hedge ratio
stability over time.

Spread definition (log-price):
  Z_t = log(P1_t) - beta * log(P2_t)
  where beta = OLS slope from regressing log(P1) on log(P2) (with intercept)

The Engle-Granger two-step procedure:
  Step 1: OLS  log(P1) = alpha + beta * log(P2) + epsilon
  Step 2: ADF test on residuals epsilon_t (MacKinnon critical values)

Usage:
  python scripts/historical_cointegration.py \
      --data-dir data/historical --out-dir results/historical
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
CBOT_DAY_HOURS = list(range(9, 13))   # 9,10,11,12
NYMEX_DAY_HOURS = list(range(8, 15))  # 8-14

PAIR_CONFIG = {
    "petroleum": {"exchange": "NYMEX", "leg_a": "HO", "leg_b": "RB"},
}

SIGNIFICANCE = 0.05


# ---------------------------------------------------------------------------
# Engle-Granger cointegration test
# ---------------------------------------------------------------------------
def engle_granger_test(p1: np.ndarray, p2: np.ndarray) -> dict:
    """Engle-Granger two-step cointegration test on log prices.

    Step 1: OLS  log(P1) = alpha + beta * log(P2) + epsilon
    Step 2: ADF test on residuals (MacKinnon critical values via statsmodels)

    Returns dict with hedge ratio (beta), intercept (alpha), ADF test
    statistic, p-value, and spread statistics.
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
    from statsmodels.tsa.stattools import coint, adfuller

    n = len(p1)
    if n < 30:
        return {
            "n_obs": n,
            "hedge_ratio": None,
            "intercept": None,
            "coint_stat": None,
            "coint_pvalue": None,
            "is_cointegrated": False,
            "adf_stat": None,
            "adf_pvalue": None,
            "spread_mean": None,
            "spread_std": None,
            "spread_skew": None,
            "spread_kurt": None,
            "r_squared": None,
            "reason": "insufficient_obs",
        }

    # Log prices
    lp1 = np.log(p1)
    lp2 = np.log(p2)

    # Step 1: OLS regression  log(P1) = alpha + beta * log(P2) + epsilon
    X = add_constant(lp2)
    model = OLS(lp1, X).fit()
    alpha = float(model.params[0])  # intercept
    beta = float(model.params[1])   # hedge ratio
    r2 = float(model.rsquared)

    # Spread (OLS residual) = log(P1) - beta * log(P2) - alpha
    spread = lp1 - beta * lp2 - alpha

    # Step 2: Engle-Granger cointegration test (ADF on residuals, MacKinnon CVs)
    coint_stat, coint_pval, crit_values = coint(lp1, lp2)

    # Also run standalone ADF on our OLS residuals for reporting
    adf_result = adfuller(spread, maxlag=int(np.ceil(12 * (n / 100) ** 0.25)))
    adf_stat = float(adf_result[0])
    adf_pval = float(adf_result[1])

    # Spread statistics
    from scipy.stats import skew, kurtosis
    sp_mean = float(spread.mean())
    sp_std = float(spread.std())
    sp_skew = float(skew(spread))
    sp_kurt = float(kurtosis(spread))  # excess kurtosis

    return {
        "n_obs": n,
        "hedge_ratio": round(beta, 6),
        "intercept": round(alpha, 4),
        "coint_stat": round(float(coint_stat), 4),
        "coint_pvalue": round(float(coint_pval), 6),
        "is_cointegrated": float(coint_pval) < SIGNIFICANCE,
        "adf_stat": round(adf_stat, 4),
        "adf_pvalue": round(adf_pval, 6),
        "spread_mean": round(sp_mean, 4),
        "spread_std": round(sp_std, 4),
        "spread_skew": round(sp_skew, 4),
        "spread_kurt": round(sp_kurt, 4),
        "r_squared": round(r2, 6),
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Load & prepare data
# ---------------------------------------------------------------------------
def load_day_session(data_dir: str, pair_name: str) -> pd.DataFrame:
    """Load hourly data and filter to day-session bars."""
    cfg = PAIR_CONFIG[pair_name]
    hourly_path = os.path.join(data_dir, pair_name, "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)

    hours = CBOT_DAY_HOURS if cfg["exchange"] == "CBOT" else NYMEX_DAY_HOURS
    day_mask = df["hour_ct"].dt.hour.isin(hours)
    day_df = df[day_mask].copy()

    day_df["date"] = day_df["hour_ct"].dt.date
    day_df["year"] = day_df["hour_ct"].dt.year
    day_df["month"] = day_df["hour_ct"].dt.strftime("%Y-%m")

    return day_df


# ---------------------------------------------------------------------------
# Run analysis at all granularities
# ---------------------------------------------------------------------------
def analyze_pair(data_dir: str, pair_name: str) -> dict:
    """Full cointegration analysis for one pair."""
    cfg = PAIR_CONFIG[pair_name]
    name_a, name_b = cfg["leg_a"], cfg["leg_b"]

    day_df = load_day_session(data_dir, pair_name)
    p1_all = day_df[f"close_{name_a}"].values
    p2_all = day_df[f"close_{name_b}"].values

    print(f"  Day-session bars: {len(day_df)}")
    print(f"  Date range: {day_df['date'].min()} to {day_df['date'].max()}")
    print(f"  {name_a} price range: [{p1_all.min():.2f}, {p1_all.max():.2f}]")
    print(f"  {name_b} price range: [{p2_all.min():.2f}, {p2_all.max():.2f}]")

    results = {
        "pair_name": pair_name,
        "exchange": cfg["exchange"],
        "leg_a": name_a,
        "leg_b": name_b,
        "spread_definition": f"log({name_a}) - beta * log({name_b}) (Engle-Granger OLS on log prices)",
        "significance_level": SIGNIFICANCE,
        "n_day_session_bars": len(day_df),
        "date_range": [str(day_df["date"].min()), str(day_df["date"].max())],
    }

    # --- 1. Full-sample test ---
    print(f"\n  --- Full sample ---")
    full = engle_granger_test(p1_all, p2_all)
    results["full_sample"] = full
    _print_result("Full sample", full)

    # --- 2. Yearly tests ---
    print(f"\n  --- Yearly ---")
    yearly_results = []
    yearly_failures = []
    for year in sorted(day_df["year"].unique()):
        mask = day_df["year"] == year
        p1_y = day_df.loc[mask, f"close_{name_a}"].values
        p2_y = day_df.loc[mask, f"close_{name_b}"].values
        res = engle_granger_test(p1_y, p2_y)
        res["year"] = int(year)
        yearly_results.append(res)
        _print_result(f"  {year}", res)
        if not res["is_cointegrated"]:
            yearly_failures.append(int(year))

    results["yearly"] = yearly_results
    results["yearly_failures"] = yearly_failures

    # --- 3. Monthly tests ---
    print(f"\n  --- Monthly (failures only) ---")
    monthly_results = []
    monthly_failures = []
    for month in sorted(day_df["month"].unique()):
        mask = day_df["month"] == month
        p1_m = day_df.loc[mask, f"close_{name_a}"].values
        p2_m = day_df.loc[mask, f"close_{name_b}"].values
        res = engle_granger_test(p1_m, p2_m)
        res["month"] = month
        monthly_results.append(res)
        if not res["is_cointegrated"]:
            monthly_failures.append(month)
            reason = res.get("reason") or f"p={res['coint_pvalue']}"
            print(f"    FAIL: {month}  (n={res['n_obs']}, {reason})")

    results["monthly"] = monthly_results
    results["monthly_failures"] = monthly_failures

    # --- Summary ---
    n_yearly = len(yearly_results)
    n_yearly_pass = sum(1 for r in yearly_results if r["is_cointegrated"])
    n_monthly = len(monthly_results)
    n_monthly_pass = sum(1 for r in monthly_results if r["is_cointegrated"])

    # Hedge ratio stability
    yearly_betas = [r["hedge_ratio"] for r in yearly_results if r["hedge_ratio"] is not None]
    monthly_betas = [r["hedge_ratio"] for r in monthly_results if r["hedge_ratio"] is not None]

    summary = {
        "full_sample_cointegrated": full["is_cointegrated"],
        "full_sample_hedge_ratio": full["hedge_ratio"],
        "full_sample_pvalue": full["coint_pvalue"],
        "yearly_pass": n_yearly_pass,
        "yearly_total": n_yearly,
        "yearly_pass_rate": round(n_yearly_pass / max(n_yearly, 1), 4),
        "yearly_failures": yearly_failures,
        "monthly_pass": n_monthly_pass,
        "monthly_total": n_monthly,
        "monthly_pass_rate": round(n_monthly_pass / max(n_monthly, 1), 4),
        "monthly_failures": monthly_failures,
        "hedge_ratio_yearly_mean": round(float(np.mean(yearly_betas)), 6) if yearly_betas else None,
        "hedge_ratio_yearly_std": round(float(np.std(yearly_betas)), 6) if yearly_betas else None,
        "hedge_ratio_yearly_range": [round(min(yearly_betas), 6), round(max(yearly_betas), 6)] if yearly_betas else None,
        "hedge_ratio_monthly_mean": round(float(np.mean(monthly_betas)), 6) if monthly_betas else None,
        "hedge_ratio_monthly_std": round(float(np.std(monthly_betas)), 6) if monthly_betas else None,
        "hedge_ratio_monthly_range": [round(min(monthly_betas), 6), round(max(monthly_betas), 6)] if monthly_betas else None,
    }
    results["summary"] = summary

    print(f"\n  === Summary ===")
    print(f"  Full sample: {'PASS' if full['is_cointegrated'] else 'FAIL'} "
          f"(p={full['coint_pvalue']}, beta={full['hedge_ratio']})")
    print(f"  Yearly:  {n_yearly_pass}/{n_yearly} pass "
          f"({summary['yearly_pass_rate']*100:.0f}%)")
    if yearly_failures:
        print(f"    Failures: {yearly_failures}")
    print(f"  Monthly: {n_monthly_pass}/{n_monthly} pass "
          f"({summary['monthly_pass_rate']*100:.0f}%)")
    if monthly_failures:
        print(f"    Failures ({len(monthly_failures)}): "
              f"{monthly_failures[:10]}{'...' if len(monthly_failures) > 10 else ''}")
    if yearly_betas:
        print(f"  Hedge ratio (yearly): {summary['hedge_ratio_yearly_mean']:.4f} "
              f"+/- {summary['hedge_ratio_yearly_std']:.4f} "
              f"[{summary['hedge_ratio_yearly_range'][0]:.4f}, "
              f"{summary['hedge_ratio_yearly_range'][1]:.4f}]")

    # --- Build CSV for easy plotting ---
    yearly_df = pd.DataFrame(yearly_results)
    monthly_df = pd.DataFrame(monthly_results)

    return results, yearly_df, monthly_df


def _print_result(label: str, res: dict):
    """Print one-line summary of a cointegration test result."""
    if res["hedge_ratio"] is None:
        print(f"  {label}: SKIP ({res.get('reason', 'n/a')})")
        return
    status = "PASS" if res["is_cointegrated"] else "FAIL"
    print(f"  {label}: {status}  beta={res['hedge_ratio']:.4f}  "
          f"alpha={res['intercept']:.2f}  "
          f"p={res['coint_pvalue']:.4f}  "
          f"ADF={res['adf_stat']:.2f}  "
          f"n={res['n_obs']}  "
          f"R2={res['r_squared']:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Cointegration analysis for historical commodity spreads"
    )
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--out-dir", default="results/historical")
    args = parser.parse_args()

    all_results = {}

    for pair_name, cfg in PAIR_CONFIG.items():
        print(f"\n{'='*60}")
        print(f"Cointegration Analysis: {pair_name} ({cfg['exchange']})")
        print(f"  {cfg['leg_a']} vs {cfg['leg_b']}")
        print(f"{'='*60}")

        hourly_path = os.path.join(args.data_dir, pair_name, "hourly.csv")
        if not os.path.exists(hourly_path):
            print(f"  SKIP: {hourly_path} not found")
            continue

        results, yearly_df, monthly_df = analyze_pair(args.data_dir, pair_name)
        all_results[pair_name] = results

        # Save per-pair outputs
        pair_out = os.path.join(args.out_dir, pair_name)
        os.makedirs(pair_out, exist_ok=True)

        json_path = os.path.join(pair_out, "cointegration.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Saved {json_path}")

        yearly_csv = os.path.join(pair_out, "cointegration_yearly.csv")
        yearly_df.to_csv(yearly_csv, index=False)
        print(f"  Saved {yearly_csv}")

        monthly_csv = os.path.join(pair_out, "cointegration_monthly.csv")
        monthly_df.to_csv(monthly_csv, index=False)
        print(f"  Saved {monthly_csv}")

    # Save combined summary
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "cointegration_summary.json")
    combined = {}
    for pair_name, res in all_results.items():
        combined[pair_name] = res["summary"]
    with open(summary_path, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
