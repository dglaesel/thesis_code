#!/usr/bin/env python3
"""Phase 0.3 diagnostics — STOP/GO gate for PCA equities experiment.

Compares mean-reversion properties of the PCA residual against the raw V/MA
Kalman spread. If the PCA residual is weaker on the key metrics, STOP.

Metrics computed (OOS 2021-2025):
  - ADF test (full OOS + rolling 126d)
  - Variance ratio VR(q) for q = 5, 10, 20
  - Half-life from AR(1)
  - Daily dZ lag-1 autocorrelation
  - PCA loading stability (cosine similarity between months)
  - Correlation between Z_PCA and raw V/MA spread

Decision rule:
  GO if dZ autocorrelation more negative than -0.103 OR VR(5) < 0.70
  STOP if both are weaker

Usage:
    python scripts/experimental/pca_equities/diagnostics.py [--pca-dir DIR] [--vma-spread-path PATH]
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
from scipy import stats


def adf_test(z, maxlag=None):
    """Augmented Dickey-Fuller test. Returns (adf_stat, p_value)."""
    from statsmodels.tsa.stattools import adfuller
    if maxlag is None:
        maxlag = int(np.sqrt(len(z)))
    result = adfuller(z, maxlag=maxlag)
    return float(result[0]), float(result[1])


def variance_ratio(z, q):
    """Variance ratio VR(q). < 1 = mean-reverting, > 1 = trending."""
    dz = np.diff(z)
    var_1 = np.var(dz)
    if var_1 < 1e-20:
        return float("nan")
    dz_q = z[q:] - z[:-q]
    var_q = np.var(dz_q) / q
    return float(var_q / var_1)


def half_life(z):
    """AR(1) half-life in days. Returns (ar1_coef, half_life_days)."""
    dz = np.diff(z)
    z_lag = z[:-1] - z.mean()
    if np.std(z_lag) < 1e-12:
        return 0.0, float("inf")
    beta = np.polyfit(z_lag, dz, 1)[0]
    if beta >= 0:
        return float(beta), float("inf")
    hl = -np.log(2) / beta
    return float(beta), float(hl)


def lag1_autocorrelation(z):
    """Lag-1 autocorrelation of dZ."""
    dz = np.diff(z)
    if len(dz) < 3:
        return float("nan")
    return float(np.corrcoef(dz[:-1], dz[1:])[0, 1])


def rolling_adf(z, window, step=21):
    """Rolling ADF test. Returns (n_tests, n_reject_5pct, median_p)."""
    p_vals = []
    for start in range(0, len(z) - window + 1, step):
        chunk = z[start : start + window]
        chunk = chunk[np.isfinite(chunk)]
        if len(chunk) < 30:
            continue
        _, p = adf_test(chunk, maxlag=int(np.sqrt(len(chunk))))
        p_vals.append(p)
    if not p_vals:
        return 0, 0, 1.0
    n_reject = sum(1 for p in p_vals if p < 0.05)
    return len(p_vals), n_reject, float(np.median(p_vals))


def analyze_spread(z, label):
    """Full diagnostic suite on a spread array. Returns dict."""
    result = {"label": label, "n": len(z)}

    # ADF
    adf_s, adf_p = adf_test(z)
    result["adf_stat"] = adf_s
    result["adf_pvalue"] = adf_p

    # Rolling ADF
    for w in [63, 126, 252]:
        if len(z) >= w + 30:
            n_t, n_r, med_p = rolling_adf(z, w)
            result[f"rolling_adf_{w}d_n_tests"] = n_t
            result[f"rolling_adf_{w}d_n_reject"] = n_r
            result[f"rolling_adf_{w}d_pct_reject"] = round(100 * n_r / n_t, 1) if n_t > 0 else 0
            result[f"rolling_adf_{w}d_median_p"] = med_p

    # Variance ratios
    for q in [5, 10, 20, 60]:
        if len(z) > q + 10:
            result[f"VR_{q}"] = variance_ratio(z, q)

    # Half-life
    ar1, hl = half_life(z)
    result["ar1_coef"] = ar1
    result["half_life_days"] = hl

    # Lag-1 autocorrelation of dZ
    result["dZ_lag1_autocorr"] = lag1_autocorrelation(z)

    # Distribution
    result["z_mean"] = float(z.mean())
    result["z_std"] = float(z.std())
    result["dz_skewness"] = float(stats.skew(np.diff(z)))
    result["dz_kurtosis"] = float(stats.kurtosis(np.diff(z)))

    return result


def print_comparison(results_list):
    """Pretty-print comparison table."""
    keys_order = [
        ("n", "N observations"),
        ("adf_stat", "ADF statistic"),
        ("adf_pvalue", "ADF p-value"),
        ("rolling_adf_126d_pct_reject", "Rolling ADF 126d (% reject)"),
        ("VR_5", "Variance ratio q=5"),
        ("VR_10", "Variance ratio q=10"),
        ("VR_20", "Variance ratio q=20"),
        ("ar1_coef", "AR(1) coefficient"),
        ("half_life_days", "Half-life (days)"),
        ("dZ_lag1_autocorr", "dZ lag-1 autocorrelation"),
        ("z_std", "Z std"),
        ("dz_skewness", "dZ skewness"),
        ("dz_kurtosis", "dZ excess kurtosis"),
    ]

    labels = [r["label"] for r in results_list]
    header = f"{'Metric':<35s}" + "".join(f"{l:>18s}" for l in labels)
    print(header)
    print("-" * len(header))

    for key, name in keys_order:
        row = f"{name:<35s}"
        for r in results_list:
            val = r.get(key, "N/A")
            if isinstance(val, float):
                if abs(val) > 100:
                    row += f"{val:>18.1f}"
                else:
                    row += f"{val:>18.4f}"
            else:
                row += f"{str(val):>18s}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pca-dir", default="results/experimental/pca_equities")
    parser.add_argument("--vma-eval-json", default=None,
                        help="Path to V/MA carryforward eval JSON (for extracting raw spread)")
    parser.add_argument("--vma-daily-csv", default=None,
                        help="Path to V/MA daily close CSV (alternative to eval JSON)")
    parser.add_argument("--oos-start", default="2021-01-01")
    parser.add_argument("--k-values", default="2,3,4,5")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.join(args.pca_dir, "diagnostics")
    os.makedirs(args.out_dir, exist_ok=True)

    k_values = [int(x) for x in args.k_values.split(",")]
    all_results = []

    # --- Load raw V/MA spread for comparison ---
    vma_z = None
    vma_dates = None

    if args.vma_daily_csv and os.path.exists(args.vma_daily_csv):
        vma = pd.read_csv(args.vma_daily_csv, parse_dates=["date"])
        # Simple log-price spread: log(V) - log(MA) (no Kalman, just raw)
        vma["Z_raw"] = np.log(vma["close_a"]) - np.log(vma["close_b"])
        oos_mask = vma["date"] >= args.oos_start
        vma_z = vma.loc[oos_mask, "Z_raw"].values
        vma_dates = vma.loc[oos_mask, "date"].values
        print(f"Loaded raw V/MA spread: {len(vma_z)} OOS days")
    elif args.vma_eval_json and os.path.exists(args.vma_eval_json):
        with open(args.vma_eval_json) as f:
            ev = json.load(f)
        rows = []
        for ep in ev["results"]:
            for day in ep.get("signature_day_log", []):
                rows.append({"date": day["date"], "Z": day["Z_start"]})
        zdf = pd.DataFrame(rows)
        zdf["date"] = pd.to_datetime(zdf["date"])
        zdf = zdf.sort_values("date").drop_duplicates("date", keep="first")
        vma_z = zdf["Z"].values
        vma_dates = zdf["date"].values
        print(f"Loaded V/MA eval spread: {len(vma_z)} OOS days")
    else:
        print("WARNING: No V/MA baseline spread provided. Comparison will use known values only.")

    if vma_z is not None:
        vma_result = analyze_spread(vma_z, "V/MA raw")
        all_results.append(vma_result)

    # --- Analyze each PCA residual ---
    for k in k_values:
        csv_path = os.path.join(args.pca_dir, f"pca_residual_k{k}.csv")
        if not os.path.exists(csv_path):
            print(f"WARNING: {csv_path} not found, skipping k={k}")
            continue

        df = pd.read_csv(csv_path, parse_dates=["date"])
        oos = df[df["date"] >= args.oos_start].copy()

        if len(oos) < 100:
            print(f"WARNING: Only {len(oos)} OOS rows for k={k}, skipping")
            continue

        z_pca = oos["Z_PCA"].values
        epsilon = oos["epsilon"].values

        # Diagnostics on the CUMULATED residual (the "spread" the policy trades)
        pca_result = analyze_spread(z_pca, f"PCA k={k} (Z)")

        # Diagnostics on the RAW residual (the daily innovation)
        eps_result = analyze_spread(epsilon, f"PCA k={k} (eps)")
        eps_result["note"] = "raw daily epsilon, NOT cumulated"

        # Additional PCA-specific metrics
        for r in [pca_result, eps_result]:
            r["oos_mean_evr"] = float(oos["explained_var_ratio_top_k"].mean())
            r["oos_mean_r2"] = float(oos["regression_r2"].mean())

        # Correlation with raw V/MA spread (if available)
        if vma_z is not None and vma_dates is not None:
            vma_df = pd.DataFrame({"date": vma_dates, "Z_vma": vma_z})
            merged = pd.merge(
                oos[["date", "Z_PCA"]],
                vma_df,
                on="date",
                how="inner",
            )
            if len(merged) > 30:
                corr = float(np.corrcoef(merged["Z_PCA"], merged["Z_vma"])[0, 1])
                pca_result["corr_with_vma"] = corr

        all_results.append(pca_result)
        all_results.append(eps_result)

    # --- Print comparison ---
    print(f"\n{'='*80}")
    print(f" DIAGNOSTIC COMPARISON (OOS {args.oos_start} onward)")
    print(f"{'='*80}\n")
    print_comparison(all_results)

    # --- STOP/GO decision ---
    print(f"\n{'='*80}")
    print(f" STOP/GO DECISION")
    print(f"{'='*80}\n")

    VMA_AUTOCORR = -0.103  # known from equities_cointegration_finding.md
    VMA_VR5 = 0.703

    best_k = None
    best_score = 0  # higher = better mean-reversion

    for r in all_results:
        # Only evaluate the cumulated Z series for STOP/GO, not raw epsilon
        if r["label"].startswith("PCA") and "(Z)" in r["label"]:
            autocorr = r.get("dZ_lag1_autocorr", 0)
            vr5 = r.get("VR_5", 1.0)

            autocorr_better = autocorr < VMA_AUTOCORR
            vr5_better = vr5 < VMA_VR5

            score = (1 if autocorr_better else 0) + (1 if vr5_better else 0)

            verdict = "GO" if score >= 1 else "STOP"
            print(f"  {r['label']:15s}  autocorr={autocorr:+.4f} ({'better' if autocorr_better else 'WORSE':>6s})  "
                  f"VR(5)={vr5:.3f} ({'better' if vr5_better else 'WORSE':>6s})  => {verdict}")

            if score > best_score:
                best_score = score
                best_k = r["label"]
            elif score == best_score and best_k is not None:
                # Tie-break: prefer more negative autocorrelation
                prev_best = next((x for x in all_results if x["label"] == best_k), {})
                if autocorr < prev_best.get("dZ_lag1_autocorr", 0):
                    best_k = r["label"]

    if best_k and best_score >= 1:
        print(f"\n  RECOMMENDATION: Use {best_k} (strongest mean-reversion)")
    else:
        print(f"\n  RECOMMENDATION: STOP — no PCA residual improves on raw V/MA")

    # --- Save ---
    out_path = os.path.join(args.out_dir, "comparison_table.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
