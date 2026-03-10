"""Prepare crypto data: align bars, compute spreads, RV, funding rates.

Input:  raw CSVs from crypto_download_data.py
Output: data/crypto/processed/SOL_ETH/bars_5m.csv, daily_rv.csv, etc.

Usage:
    python scripts/crypto/crypto_prepare_data.py --config config/crypto.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from scripts.historical_bias_corrections import (
    kalman_update_incremental,
)

# Binance kline CSV columns (no header)
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "n_trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
]


def load_raw_klines(raw_dir: str, symbol: str) -> pd.DataFrame:
    """Load and concatenate all monthly kline CSVs for a symbol."""
    sym_dir = os.path.join(raw_dir, symbol)
    csvs = sorted(
        f for f in os.listdir(sym_dir)
        if f.endswith(".csv") and "funding" not in f and "CHECKSUM" not in f
    )
    if not csvs:
        raise FileNotFoundError(f"No kline CSVs in {sym_dir}")

    dfs = []
    for csv_file in csvs:
        path = os.path.join(sym_dir, csv_file)
        # Some months have a header row, some don't — peek first line
        with open(path, "r") as fh:
            first_line = fh.readline().strip()
        has_header = first_line.startswith("open_time")
        if has_header:
            df = pd.read_csv(path)
            df.columns = KLINE_COLS[:len(df.columns)]
        else:
            df = pd.read_csv(path, header=None, names=KLINE_COLS)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    # Coerce open_time to numeric (drops any residual header rows)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    df["timestamp"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(np.float64)

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def align_bars(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """Inner-join two symbol DataFrames on timestamp."""
    merged = pd.merge(
        df_a, df_b,
        on="timestamp", suffixes=("_a", "_b"),
        how="inner",
    )
    return merged.sort_values("timestamp").reset_index(drop=True)


def _kalman_update_returns(
    beta_prev: float, P_prev: float,
    dlp_a: float, dlp_b: float,
    delta: float, Ve: float,
    phi: float = 1.0,
    beta_prior: float = 1.0,
) -> tuple[float, float]:
    """Single Kalman step with mean-reverting state equation.

    State: beta_t = phi * beta_{t-1} + (1-phi) * beta_prior + w_t
    Obs:   dlp_a = beta_t * dlp_b + eps_t

    When phi=1.0 this reduces to the standard random-walk Kalman.
    For phi<1, beta is pulled toward beta_prior, providing a soft
    constraint that replaces hard clamping.
    """
    # Predict (mean-reverting state equation)
    beta_pred = phi * beta_prev + (1.0 - phi) * beta_prior
    P_pred = phi ** 2 * P_prev + delta
    # Update
    S = dlp_b * P_pred * dlp_b + Ve
    if abs(S) < 1e-30:
        return beta_pred, P_pred
    K = P_pred * dlp_b / S
    innovation = dlp_a - beta_pred * dlp_b
    beta_new = beta_pred + K * innovation
    P_new = (1.0 - K * dlp_b) * P_pred
    return float(beta_new), float(P_new)


def compute_kalman_hedge_and_spread(
    aligned: pd.DataFrame,
    kalman_delta: float = 1e-6,
    kalman_Ve: float = 1e-3,
    init_window: int = 2880,
    kalman_phi: float = 0.9999,
    kalman_beta_prior: float = 1.0,
) -> pd.DataFrame:
    """Compute Kalman hedge ratio and spread from aligned bar data.

    Runs the Kalman filter on LOG-RETURNS (not levels) to avoid the scale
    mismatch between SOL and ETH log-prices.  Uses a mean-reverting state
    equation: beta_t = phi*beta_{t-1} + (1-phi)*beta_prior + noise, which
    provides a soft anchor toward the economic prior without hard clamping.

    With phi=0.9999 at 5-min bars, the half-life of reversion to beta_prior
    is ~24 days.  Set phi=1.0 to recover the standard random-walk Kalman.
    """
    lp_a = np.log(aligned["close_a"].values)
    lp_b = np.log(aligned["close_b"].values)
    n = len(lp_a)

    beta = np.zeros(n)
    P = np.zeros(n)

    # OLS init on returns
    init_n = min(init_window, n)
    if init_n >= 20:
        dlp_a = np.diff(lp_a[:init_n])
        dlp_b = np.diff(lp_b[:init_n])
        denom = float(dlp_b @ dlp_b)
        beta[0] = float(dlp_b @ dlp_a / denom) if denom > 1e-30 else kalman_beta_prior
    else:
        beta[0] = kalman_beta_prior
    P[0] = 1.0

    # Kalman on returns with mean-reverting state
    for t in range(1, n):
        da = lp_a[t] - lp_a[t - 1]
        db = lp_b[t] - lp_b[t - 1]
        beta[t], P[t] = _kalman_update_returns(
            beta[t - 1], P[t - 1], da, db,
            kalman_delta, kalman_Ve, kalman_phi, kalman_beta_prior,
        )

    spread = lp_a - beta * lp_b

    aligned = aligned.copy()
    aligned["log_price_a"] = lp_a
    aligned["log_price_b"] = lp_b
    aligned["hedge_ratio"] = beta
    aligned["hedge_P"] = P
    aligned["spread"] = spread
    return aligned


def compute_bipower_variation(returns: np.ndarray) -> float:
    """Bipower variation: BPV = (pi/2) * sum(|r_i| * |r_{i-1}|)."""
    if len(returns) < 2:
        return 0.0
    abs_r = np.abs(returns)
    return float((np.pi / 2.0) * np.sum(abs_r[1:] * abs_r[:-1]))


def compute_windowed_rv(
    spread: np.ndarray,
    window_bars: int,
    step_bars: int = 1,
) -> np.ndarray:
    """Rolling realized variance over a sliding window."""
    n = len(spread)
    returns = np.diff(spread)
    if window_bars >= n:
        rv = np.sum(returns ** 2)
        return np.full(n, rv)

    rv_out = np.full(n, np.nan)
    for i in range(window_bars, n):
        window_ret = returns[i - window_bars:i]
        rv_out[i] = np.sum(window_ret ** 2)
    # Fill initial NaNs with first valid value
    first_valid = rv_out[window_bars] if window_bars < n else 0.0
    rv_out[:window_bars] = first_valid
    return rv_out


def compute_daily_rv(aligned: pd.DataFrame) -> pd.DataFrame:
    """Compute daily realized variance and bipower variation from 5-min returns."""
    df = aligned.copy()
    df["date"] = df["timestamp"].dt.date
    df["spread_ret"] = df["spread"].diff()

    daily_records = []
    for date, group in df.groupby("date"):
        rets = group["spread_ret"].dropna().values
        if len(rets) < 10:
            continue
        rv = float(np.sum(rets ** 2))
        bpv = compute_bipower_variation(rets)
        jump_fraction = max(0.0, 1.0 - bpv / rv) if rv > 1e-20 else 0.0
        daily_records.append({
            "date": date,
            "rv": rv,
            "bpv": bpv,
            "jump_fraction": jump_fraction,
            "n_bars": len(rets),
            "close_spread": float(group["spread"].iloc[-1]),
        })

    return pd.DataFrame(daily_records)


def load_funding_rates(raw_dir: str, symbol: str) -> pd.DataFrame:
    """Load and concatenate funding rate CSVs."""
    funding_dir = os.path.join(raw_dir, symbol, "funding")
    if not os.path.exists(funding_dir):
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    csvs = sorted(f for f in os.listdir(funding_dir) if f.endswith(".csv"))
    if not csvs:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    dfs = []
    for csv_file in csvs:
        path = os.path.join(funding_dir, csv_file)
        try:
            df = pd.read_csv(path)
            if "calc_time" in df.columns:
                df = df.rename(columns={"calc_time": "timestamp_ms"})
                # Try all known column name variants
                for col_name in ["funding_rate", "fundingRate", "lastFundingRate",
                                 "last_funding_rate"]:
                    if col_name in df.columns:
                        df["funding_rate"] = df[col_name].astype(float)
                        break
                else:
                    # Fallback: use third column
                    cols = df.columns.tolist()
                    if len(cols) >= 3:
                        df["funding_rate"] = pd.to_numeric(df[cols[2]], errors="coerce")
                    else:
                        continue
            elif len(df.columns) >= 3:
                cols = df.columns.tolist()
                df["timestamp_ms"] = pd.to_numeric(df[cols[0]], errors="coerce")
                df["funding_rate"] = pd.to_numeric(df[cols[2]], errors="coerce")
            else:
                continue
            if "timestamp_ms" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
                dfs.append(df[["timestamp", "funding_rate"]].dropna())
        except Exception as e:
            print(f"  Warning: could not parse {csv_file}: {e}")

    if not dfs:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    result = pd.concat(dfs, ignore_index=True)
    result = result.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)
    return result


def merge_funding(
    aligned: pd.DataFrame,
    funding_a: pd.DataFrame,
    funding_b: pd.DataFrame,
) -> pd.DataFrame:
    """Merge funding rates into aligned bars via forward-fill."""
    df = aligned.copy()

    for suffix, funding in [("_a", funding_a), ("_b", funding_b)]:
        col = f"funding_rate{suffix}"
        if funding.empty:
            df[col] = 0.0
            continue
        funding = funding.rename(columns={"funding_rate": col})
        df = pd.merge_asof(
            df.sort_values("timestamp"),
            funding.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        df[col] = df[col].fillna(0.0)

    df["net_funding"] = df["funding_rate_a"] - df["hedge_ratio"] * df["funding_rate_b"]
    return df


def detect_gaps(df: pd.DataFrame, max_gap_min: int = 15) -> pd.DataFrame:
    """Detect gaps larger than max_gap_min minutes."""
    ts = df["timestamp"].values
    diffs = np.diff(ts.astype(np.int64)) / 1e9 / 60  # minutes
    gaps = []
    for i, d in enumerate(diffs):
        if d > max_gap_min:
            gaps.append({
                "index": i,
                "start": str(df["timestamp"].iloc[i]),
                "end": str(df["timestamp"].iloc[i + 1]),
                "gap_minutes": float(d),
            })
    return pd.DataFrame(gaps)


def main():
    parser = argparse.ArgumentParser(description="Prepare crypto data")
    parser.add_argument("--config", default="config/crypto.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    raw_dir = config["data"]["raw_dir"]
    proc_dir = config["data"]["processed_dir"]
    sym_a = config["pair"]["asset_a"]
    sym_b = config["pair"]["asset_b"]
    kalman_delta = config["hedge"]["kalman_delta"]
    kalman_Ve = config["hedge"]["kalman_Ve"]
    kalman_phi = config["hedge"].get("kalman_phi", 1.0)
    kalman_beta_prior = config["hedge"].get("kalman_beta_prior", 1.0)

    os.makedirs(proc_dir, exist_ok=True)

    # 1. Load raw klines
    print(f"Loading {sym_a} klines...")
    df_a = load_raw_klines(raw_dir, sym_a)
    print(f"  {len(df_a)} bars, {df_a['timestamp'].min()} to {df_a['timestamp'].max()}")

    print(f"Loading {sym_b} klines...")
    df_b = load_raw_klines(raw_dir, sym_b)
    print(f"  {len(df_b)} bars, {df_b['timestamp'].min()} to {df_b['timestamp'].max()}")

    # 2. Align bars
    print("Aligning bars...")
    aligned = align_bars(df_a, df_b)
    print(f"  {len(aligned)} aligned bars")

    # 3. Compute Kalman hedge ratio and spread
    print("Computing Kalman hedge ratio and spread...")
    aligned = compute_kalman_hedge_and_spread(
        aligned, kalman_delta, kalman_Ve,
        kalman_phi=kalman_phi, kalman_beta_prior=kalman_beta_prior,
    )

    # 4. Load and merge funding rates
    print("Loading funding rates...")
    funding_a = load_funding_rates(raw_dir, sym_a)
    funding_b = load_funding_rates(raw_dir, sym_b)
    print(f"  {sym_a}: {len(funding_a)} records, {sym_b}: {len(funding_b)} records")
    aligned = merge_funding(aligned, funding_a, funding_b)

    # 5. Detect gaps
    print("Detecting gaps...")
    gaps = detect_gaps(aligned)
    print(f"  {len(gaps)} gaps > 15 min")

    # 6. Save aligned bars (clean up stale parquet if present)
    stale_parquet = os.path.join(proc_dir, "bars_5m.parquet")
    if os.path.exists(stale_parquet):
        os.remove(stale_parquet)
        print(f"  Removed stale {stale_parquet}")
    bars_path = os.path.join(proc_dir, config["data"]["bars_file"])
    print(f"Saving bars to {bars_path}...")
    aligned.to_csv(bars_path, index=False)

    # 7. Daily RV
    print("Computing daily RV...")
    daily_rv = compute_daily_rv(aligned)
    daily_rv_path = os.path.join(proc_dir, config["data"]["daily_rv_file"])
    daily_rv.to_csv(daily_rv_path, index=False)
    print(f"  {len(daily_rv)} days, mean RV={daily_rv['rv'].mean():.6f}")

    # 8. Windowed RV (6-hour = 72 bars)
    print("Computing windowed RV...")
    spread = aligned["spread"].values
    rv_6h = compute_windowed_rv(spread, window_bars=72)
    windowed = pd.DataFrame({
        "timestamp": aligned["timestamp"],
        "rv_6h": rv_6h,
    })
    for wb in config.get("windows_bars", [36, 144, 576]):
        windowed[f"rv_{wb}bar"] = compute_windowed_rv(spread, window_bars=wb)
    windowed_path = os.path.join(proc_dir, config["data"]["windowed_rv_file"])
    windowed.to_csv(windowed_path, index=False)

    # 9. Funding rates summary
    funding_path = os.path.join(proc_dir, config["data"]["funding_file"])
    funding_cols = ["timestamp", "funding_rate_a", "funding_rate_b", "net_funding"]
    existing = [c for c in funding_cols if c in aligned.columns]
    aligned[existing].to_csv(funding_path, index=False)

    # 10. Summary JSON
    summary = {
        "pair": config["pair"]["pair_name"],
        "n_bars": len(aligned),
        "start": str(aligned["timestamp"].iloc[0]),
        "end": str(aligned["timestamp"].iloc[-1]),
        "n_gaps": len(gaps),
        "n_days_rv": len(daily_rv),
        "mean_daily_rv": float(daily_rv["rv"].mean()),
        "mean_spread": float(spread.mean()),
        "std_spread": float(spread.std()),
        "mean_hedge_ratio": float(aligned["hedge_ratio"].mean()),
        "n_funding_a": len(funding_a),
        "n_funding_b": len(funding_b),
    }
    summary_path = os.path.join(proc_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSummary: {summary}")
    print("Done.")


if __name__ == "__main__":
    main()
