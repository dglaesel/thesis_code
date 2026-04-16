#!/usr/bin/env python3
"""Compute rolling PCA residual for V following Avellaneda & Lee (2010).

For each rolling 252-day window:
  1. Compute daily log-returns of all available basket stocks
  2. PCA on return correlation matrix, retain top k factors
  3. OLS-regress V's return on k factor scores
  4. Residual = V's return minus predicted (idiosyncratic return)
  5. Cumulate residuals to get Z_PCA

Produces one CSV per k value.

Usage:
    python scripts/experimental/pca_equities/compute_pca_residual.py [--data-dir DIR]
"""
import argparse
import os
import json
import numpy as np
import pandas as pd


def rolling_pca_residual(close_df, target="V", k=3, window=252, min_stocks=4):
    """Compute rolling PCA residual for target stock (Avellaneda & Lee 2010).

    PCA is computed on ALL available stocks INCLUDING the target.  The target's
    return is then regressed on the top-k factor scores to obtain the
    idiosyncratic residual.  This follows the standard Avellaneda & Lee
    methodology where factors represent the common market structure.

    Returns DataFrame with columns:
        date, epsilon, Z_PCA, explained_var_ratio_top_k, regression_r2,
        n_stocks, target_idx
    """
    all_tickers = list(close_df.columns)
    if target not in all_tickers:
        raise ValueError(f"Target {target} not in columns: {all_tickers}")

    # Forward-fill isolated NaNs in close prices (e.g. FISV has 1 gap),
    # then compute log-returns.  ffill(limit=1) avoids filling long gaps
    # (pre-IPO stretches stay NaN as intended).
    close_filled = close_df[all_tickers].ffill(limit=1)
    log_ret = np.log(close_filled / close_filled.shift(1))
    log_ret = log_ret.iloc[1:]  # drop first NaN row

    dates = log_ret.index
    results = []

    for end_idx in range(window, len(dates)):
        date = dates[end_idx]
        today_ret = log_ret.iloc[end_idx]

        # Target must be valid today
        if not np.isfinite(today_ret[target]):
            continue

        win = log_ret.iloc[end_idx - window : end_idx]

        # Only use stocks with full data in BOTH the window AND today's row
        available = [
            t for t in all_tickers
            if win[t].notna().all() and np.isfinite(today_ret[t])
        ]
        if target not in available or len(available) < min_stocks:
            continue

        # PCA on ALL available stocks (including target) — Avellaneda & Lee
        X_all = win[available].values      # (window, n_available)
        y = win[target].values             # (window,)
        target_col = available.index(target)

        # Standardize for correlation-matrix PCA
        X_mean = X_all.mean(axis=0)
        X_std = X_all.std(axis=0)
        X_std[X_std < 1e-12] = 1.0
        X_norm = (X_all - X_mean) / X_std

        # PCA via SVD on the full cross-section
        U, S, Vt = np.linalg.svd(X_norm, full_matrices=False)
        explained_var = (S ** 2) / (S ** 2).sum()
        k_use = min(k, len(S))
        evr_top_k = float(explained_var[:k_use].sum())

        # Factor return series: projection of all stocks onto top-k PCs
        factors_win = X_norm @ Vt[:k_use].T  # (window, k_use)

        # OLS: regress target's return on factor scores + intercept
        ones = np.ones((len(factors_win), 1))
        design = np.hstack([ones, factors_win])
        beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)

        y_hat_win = design @ beta
        ss_res = np.sum((y - y_hat_win) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # Today's residual: project today's full cross-section onto
        # the window's PCA basis, then apply the window's OLS coefficients
        x_today_all = np.array([today_ret[t] for t in available])
        x_today_norm = (x_today_all - X_mean) / X_std
        factors_today = x_today_norm @ Vt[:k_use].T  # (k_use,)
        design_today = np.concatenate([[1.0], factors_today])
        y_hat_today = design_today @ beta
        epsilon = float(today_ret[target]) - float(y_hat_today)

        # Final sanity check
        if not np.isfinite(epsilon):
            continue

        results.append({
            "date": date,
            "epsilon": epsilon,
            "explained_var_ratio_top_k": evr_top_k,
            "regression_r2": r2,
            "n_stocks": len(available),
        })

    df = pd.DataFrame(results)
    df["Z_PCA"] = df["epsilon"].cumsum()
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/equities/payment_basket")
    parser.add_argument("--out-dir", default="results/experimental/pca_equities")
    parser.add_argument("--k-values", default="2,3,4,5", help="Comma-separated k values")
    parser.add_argument("--window", type=int, default=252)
    args = parser.parse_args()

    close_path = os.path.join(args.data_dir, "daily_close.csv")
    if not os.path.exists(close_path):
        print(f"ERROR: {close_path} not found. Run download_basket.py first.")
        return

    close = pd.read_csv(close_path, index_col="date", parse_dates=True)
    print(f"Loaded {close_path}: {close.shape[0]} days, {close.shape[1]} tickers")

    os.makedirs(args.out_dir, exist_ok=True)
    k_values = [int(x) for x in args.k_values.split(",")]

    summary = {}
    for k in k_values:
        print(f"\n{'='*60}")
        print(f"  Computing PCA residual with k={k} factors")
        print(f"{'='*60}")

        df = rolling_pca_residual(close, target="V", k=k, window=args.window)

        out_path = os.path.join(args.out_dir, f"pca_residual_k{k}.csv")
        df.to_csv(out_path, index=False)

        # Summary stats
        oos = df[df["date"] >= "2021-01-01"]
        print(f"  Total rows: {len(df)}, OOS rows: {len(oos)}")
        print(f"  OOS Z_PCA range: [{oos['Z_PCA'].min():.4f}, {oos['Z_PCA'].max():.4f}]")
        print(f"  OOS mean explained var (top {k}): {oos['explained_var_ratio_top_k'].mean():.3f}")
        print(f"  OOS mean regression R2: {oos['regression_r2'].mean():.3f}")
        print(f"  Saved to {out_path}")

        summary[f"k={k}"] = {
            "n_total": len(df),
            "n_oos": len(oos),
            "oos_z_range": [float(oos["Z_PCA"].min()), float(oos["Z_PCA"].max())],
            "oos_mean_evr": float(oos["explained_var_ratio_top_k"].mean()),
            "oos_mean_r2": float(oos["regression_r2"].mean()),
        }

    summary_path = os.path.join(args.out_dir, "pca_computation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
