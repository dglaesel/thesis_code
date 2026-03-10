#!/usr/bin/env python3
"""
Full screening battery for equity pair candidates.

Runs comprehensive diagnostics on all 7 pairs using daily data:
  - H estimation (all estimators)
  - Cointegration battery
  - Hedge ratio analysis (OLS + Kalman)
  - Mean-reversion diagnostics
  - Volatility clustering

Usage:
    python scripts/equities_screening.py [--data-dir data/equities] [--out-dir results/equities]
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from screening_diagnostics import full_screening
from cointegration_battery import full_battery
from fourier_seasonal import deseasonalize


# ---------------------------------------------------------------------------
# Pair definitions (must match equities_download_yahoo.py)
# ---------------------------------------------------------------------------
PAIRS = {
    "XLE_VDE": ("XLE", "VDE"),
    "XLF_VFH": ("XLF", "VFH"),
    "QQQ_XLK": ("QQQ", "XLK"),
    "SPY_IVV": ("SPY", "IVV"),
    "KO_PEP":  ("KO", "PEP"),
    "V_MA":    ("V", "MA"),
    "XOM_CVX": ("XOM", "CVX"),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_pair(data_dir: str, pair_name: str) -> pd.DataFrame:
    """Load pair CSV, return DataFrame with date index and close_a, close_b."""
    csv_path = os.path.join(data_dir, pair_name, "daily.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing: {csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
    for col in ("close_a", "close_b"):
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {csv_path}")
    return df


def _ols_hedge_ratio(lp1: np.ndarray, lp2: np.ndarray) -> dict:
    """OLS regression: lp1 = alpha + beta * lp2 + eps. Returns dict."""
    n = len(lp1)
    X = np.column_stack([np.ones(n), lp2])
    coefs, _, _, _ = np.linalg.lstsq(X, lp1, rcond=None)
    alpha, beta = coefs
    resid = lp1 - X @ coefs
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "spread": resid,
    }


def _rolling_ols_beta(lp1: np.ndarray, lp2: np.ndarray,
                       window: int = 60) -> np.ndarray:
    """Rolling OLS hedge ratio (beta) with given window. Returns (n,) array with NaN fill."""
    n = len(lp1)
    betas = np.full(n, np.nan)
    for i in range(window, n):
        y = lp1[i - window : i]
        x = lp2[i - window : i]
        X = np.column_stack([np.ones(window), x])
        coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        betas[i] = coefs[1]
    return betas


def _kalman_beta(lp1: np.ndarray, lp2: np.ndarray) -> np.ndarray:
    """Kalman filter hedge ratio estimation. Returns (n,) array."""
    n = len(lp1)
    betas = np.zeros(n)

    # State: beta, measurement: lp1 = beta * lp2 + noise
    beta = 0.0
    P = 1.0
    Q = 1e-5   # process noise (small for slow-moving beta)
    R = 0.01   # measurement noise

    for i in range(n):
        # Predict
        beta_pred = beta
        P_pred = P + Q

        # Update
        H = lp2[i]
        y = lp1[i] - H * beta_pred
        S = H * P_pred * H + R
        K = P_pred * H / S

        beta = beta_pred + K * y
        P = (1 - K * H) * P_pred

        betas[i] = beta

    return betas


def _halflife_ols(spread: np.ndarray) -> float:
    """Estimate OU half-life from spread via AR(1) OLS.

    dZ_t = a + b * Z_{t-1} + eps  =>  half-life = -log(2) / log(1 + b)
    """
    z_lag = spread[:-1]
    dz = np.diff(spread)
    X = np.column_stack([np.ones(len(z_lag)), z_lag])
    coefs, _, _, _ = np.linalg.lstsq(X, dz, rcond=None)
    b = coefs[1]
    if b >= 0:
        return float("inf")  # not mean-reverting
    rho = 1 + b
    if rho <= 0:
        return 0.0
    return float(-np.log(2) / np.log(rho))


def _daily_rv(spread: np.ndarray) -> np.ndarray:
    """Daily squared return of spread as a realized variance proxy."""
    returns = np.diff(spread)
    return returns ** 2


def _vol_clustering_stat(spread: np.ndarray) -> float:
    """ARCH LM test proxy: autocorrelation of squared returns at lag 1."""
    returns = np.diff(spread)
    sq = returns ** 2
    if len(sq) < 10:
        return 0.0
    sq_dm = sq - sq.mean()
    var = float(np.sum(sq_dm ** 2))
    if var < 1e-30:
        return 0.0
    ac1 = float(np.sum(sq_dm[1:] * sq_dm[:-1]) / var)
    return ac1


def _serialize(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    return str(obj)


# ---------------------------------------------------------------------------
# Per-pair screening
# ---------------------------------------------------------------------------
def screen_pair(pair_name: str, df: pd.DataFrame,
                is_end: str = "2017-12-31") -> dict:
    """Run full screening on a single pair.

    Parameters
    ----------
    pair_name : e.g. "XLE_VDE"
    df : DataFrame with date index, close_a, close_b
    is_end : last date of in-sample period

    Returns
    -------
    dict with all screening results
    """
    dates = df.index
    p1 = df["close_a"].values.astype(np.float64)
    p2 = df["close_b"].values.astype(np.float64)

    # Log-prices
    lp1 = np.log(p1)
    lp2 = np.log(p2)

    # OLS hedge ratio and spread (full sample)
    ols = _ols_hedge_ratio(lp1, lp2)
    spread = ols["spread"]
    beta_full = ols["beta"]

    # Split IS / OOS
    is_mask = dates <= pd.Timestamp(is_end)
    oos_mask = ~is_mask
    n_is = int(is_mask.sum())
    n_oos = int(oos_mask.sum())

    results = {
        "pair": pair_name,
        "n_obs": len(df),
        "n_is": n_is,
        "n_oos": n_oos,
        "date_start": str(dates[0].date()),
        "date_end": str(dates[-1].date()),
        "is_end": is_end,
        "beta_full": float(beta_full),
    }

    # ----- 1. full_screening (H estimators + basic diagnostics) -----
    print(f"  Running full_screening ...")
    try:
        screening = full_screening(p1, p2)
        results["screening"] = screening
    except Exception as e:
        print(f"  WARNING: full_screening failed: {e}")
        results["screening"] = {"error": str(e)}

    # ----- 2. Cointegration battery (IS, OOS, full) -----
    print(f"  Running cointegration battery ...")
    for label, mask in [("full", slice(None)), ("IS", is_mask), ("OOS", oos_mask)]:
        try:
            lp1_sub = lp1[mask] if isinstance(mask, np.ndarray) else lp1[mask]
            lp2_sub = lp2[mask] if isinstance(mask, np.ndarray) else lp2[mask]
            sp_sub = spread[mask] if isinstance(mask, np.ndarray) else spread[mask]
            battery = full_battery(lp1_sub, lp2_sub, sp_sub)
            results[f"coint_{label}"] = battery
        except Exception as e:
            print(f"  WARNING: cointegration battery ({label}) failed: {e}")
            results[f"coint_{label}"] = {"error": str(e)}

    # ----- 3. Fourier deseasonalization -----
    print(f"  Running deseasonalization ...")
    try:
        deseas_results = deseasonalize(spread, dates)
        # Store R^2 for each harmonic count
        deseas_summary = {}
        for nh, res in deseas_results.items():
            fit = res.get("fit_result", {})
            deseas_summary[f"n_harmonics_{nh}"] = {
                "r_squared": fit.get("r_squared"),
                "error": fit.get("error"),
            }
        results["deseasonalization"] = deseas_summary
    except Exception as e:
        print(f"  WARNING: deseasonalization failed: {e}")
        results["deseasonalization"] = {"error": str(e)}

    # ----- 4. Hedge ratio analysis -----
    print(f"  Running hedge ratio analysis ...")
    rolling_beta = _rolling_ols_beta(lp1, lp2, window=60)
    kalman_beta = _kalman_beta(lp1, lp2)

    # Beta statistics (on non-NaN rolling portion)
    valid_rolling = rolling_beta[~np.isnan(rolling_beta)]
    results["hedge_ratio"] = {
        "ols_full": float(beta_full),
        "rolling_mean": float(np.mean(valid_rolling)) if len(valid_rolling) > 0 else None,
        "rolling_std": float(np.std(valid_rolling)) if len(valid_rolling) > 0 else None,
        "rolling_cv": (float(np.std(valid_rolling) / np.abs(np.mean(valid_rolling)))
                       if len(valid_rolling) > 0 and abs(np.mean(valid_rolling)) > 1e-10
                       else None),
        "kalman_final": float(kalman_beta[-1]),
        "kalman_mean": float(np.mean(kalman_beta[60:])),  # skip burn-in
        "kalman_std": float(np.std(kalman_beta[60:])),
        "corr_rolling_kalman": float(np.corrcoef(
            valid_rolling, kalman_beta[~np.isnan(rolling_beta)]
        )[0, 1]) if len(valid_rolling) > 0 else None,
    }

    # ----- 5. Mean-reversion diagnostics -----
    print(f"  Running mean-reversion diagnostics ...")
    halflife = _halflife_ols(spread)
    results["mean_reversion"] = {
        "halflife_days": round(halflife, 2) if halflife != float("inf") else None,
        "spread_mean": float(np.mean(spread)),
        "spread_std": float(np.std(spread)),
        "spread_skew": float(pd.Series(spread).skew()),
        "spread_kurt": float(pd.Series(spread).kurtosis()),
    }

    # Halflife on IS and OOS separately
    if n_is > 30:
        hl_is = _halflife_ols(spread[is_mask])
        results["mean_reversion"]["halflife_IS"] = (
            round(hl_is, 2) if hl_is != float("inf") else None
        )
    if n_oos > 30:
        hl_oos = _halflife_ols(spread[oos_mask])
        results["mean_reversion"]["halflife_OOS"] = (
            round(hl_oos, 2) if hl_oos != float("inf") else None
        )

    # ----- 6. Volatility clustering -----
    print(f"  Running volatility clustering analysis ...")
    rv = _daily_rv(spread)
    vol_clust = _vol_clustering_stat(spread)
    results["volatility"] = {
        "vol_clustering_ac1_sq": round(vol_clust, 4),
        "daily_rv_mean": float(np.mean(rv)),
        "daily_rv_std": float(np.std(rv)),
        "daily_rv_skew": float(pd.Series(rv).skew()),
    }

    return results


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def run_all_screening(data_dir: str, out_dir: str,
                      is_end: str = "2017-12-31") -> dict:
    """Run screening on all pairs. Returns aggregated results."""
    os.makedirs(out_dir, exist_ok=True)
    all_results = {}

    for pair_name in PAIRS:
        print(f"\n{'='*60}")
        print(f"SCREENING: {pair_name}")
        print(f"{'='*60}")

        try:
            df = _load_pair(data_dir, pair_name)
        except (FileNotFoundError, ValueError) as e:
            print(f"  SKIP: {e}")
            all_results[pair_name] = {"error": str(e)}
            continue

        results = screen_pair(pair_name, df, is_end=is_end)

        # Save per-pair results
        pair_out = os.path.join(out_dir, pair_name)
        os.makedirs(pair_out, exist_ok=True)
        json_path = os.path.join(pair_out, "screening_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=_serialize)
        print(f"  Saved: {json_path}")

        all_results[pair_name] = results

    # Save aggregate summary
    summary_path = os.path.join(out_dir, "screening_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=_serialize)
    print(f"\nAggregate summary: {summary_path}")

    # Print ranking table
    _print_summary_table(all_results)

    return all_results


def _print_summary_table(all_results: dict):
    """Print a quick summary ranking table."""
    print(f"\n{'='*80}")
    print("SCREENING SUMMARY")
    print(f"{'='*80}")
    header = (f"{'Pair':12s} {'N':>5s} {'EG p':>7s} {'HL':>6s} "
              f"{'Beta CV':>8s} {'ADF%':>6s} {'VolAC1':>7s}")
    print(header)
    print("-" * 80)

    for pair_name, res in sorted(all_results.items()):
        if "error" in res:
            print(f"{pair_name:12s}  FAILED: {res['error']}")
            continue

        n = res.get("n_obs", "?")

        # Engle-Granger p-value (full)
        eg_p = "N/A"
        coint = res.get("coint_full", {})
        eg = coint.get("engle_granger", {})
        if eg and eg.get("p_value") is not None:
            eg_p = f"{eg['p_value']:.4f}"

        # Half-life
        hl = res.get("mean_reversion", {}).get("halflife_days")
        hl_str = f"{hl:.1f}" if hl is not None else "inf"

        # Beta CV
        bcv = res.get("hedge_ratio", {}).get("rolling_cv")
        bcv_str = f"{bcv:.3f}" if bcv is not None else "N/A"

        # Rolling ADF fraction
        radf = coint.get("rolling_adf_fraction_5pct")
        radf_str = f"{radf:.1%}" if radf is not None else "N/A"

        # Volatility clustering
        vac = res.get("volatility", {}).get("vol_clustering_ac1_sq")
        vac_str = f"{vac:.3f}" if vac is not None else "N/A"

        print(f"{pair_name:12s} {n:5d} {eg_p:>7s} {hl_str:>6s} "
              f"{bcv_str:>8s} {radf_str:>6s} {vac_str:>7s}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Full screening battery for equity pair candidates."
    )
    parser.add_argument(
        "--data-dir", default="data/equities",
        help="Directory containing pair data (default: data/equities)",
    )
    parser.add_argument(
        "--out-dir", default="results/equities",
        help="Output directory for screening results (default: results/equities)",
    )
    parser.add_argument(
        "--is-end", default="2017-12-31",
        help="Last date of in-sample period (default: 2017-12-31)",
    )
    args = parser.parse_args()

    run_all_screening(args.data_dir, args.out_dir, is_end=args.is_end)


if __name__ == "__main__":
    main()
