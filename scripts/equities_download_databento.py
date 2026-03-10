#!/usr/bin/env python3
"""
Download 1-min OHLCV bars from Databento for all 14 equity tickers.
Then run data quality analysis: gaps, coverage, trading hours, bar counts.

Dataset: XNAS.ITCH (cheapest, 2018-05-01 to present)
Schema:  ohlcv-1m
Cost:    ~$7.71 total (covered by $125 free credit)

Usage:
    DATABENTO_API_KEY=db-xxx python scripts/equities_download_databento.py

Output:
    data/equities/databento_1m/{TICKER}.csv      — raw 1-min bars
    results/equities/databento_quality_report.json — quality analysis
"""
from __future__ import annotations
import argparse, json, os, sys
import pandas as pd
import numpy as np


TICKERS = [
    "XLE", "VDE", "XLF", "VFH", "QQQ", "XLK", "SPY", "IVV",
    "KO", "PEP", "V", "MA", "XOM", "CVX",
]

PAIRS = {
    "XLE_VDE": ("XLE", "VDE"), "XLF_VFH": ("XLF", "VFH"),
    "QQQ_XLK": ("QQQ", "XLK"), "SPY_IVV": ("SPY", "IVV"),
    "KO_PEP": ("KO", "PEP"), "V_MA": ("V", "MA"),
    "XOM_CVX": ("XOM", "CVX"),
}

DATASET = "XNAS.ITCH"
SCHEMA = "ohlcv-1m"
START = "2018-05-01"
END = "2025-12-31"


def download_all(out_dir: str) -> dict:
    """Download 1-min bars for all tickers from Databento."""
    try:
        import databento as db
    except ImportError:
        print("ERROR: pip install databento")
        sys.exit(1)

    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: set DATABENTO_API_KEY environment variable")
        sys.exit(1)

    client = db.Historical(key=api_key)
    os.makedirs(out_dir, exist_ok=True)

    download_report = {}

    for ticker in TICKERS:
        csv_path = os.path.join(out_dir, f"{ticker}.csv")

        if os.path.exists(csv_path):
            n_existing = sum(1 for _ in open(csv_path)) - 1
            if n_existing > 100000:
                print(f"  {ticker}: SKIP (already exists, {n_existing:,} rows)")
                download_report[ticker] = {"status": "skipped", "rows": n_existing}
                continue

        print(f"  {ticker}: downloading from {DATASET} ({SCHEMA}, {START} to {END})...")
        try:
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=[ticker],
                schema=SCHEMA,
                stype_in="raw_symbol",
                start=START,
                end=END,
            )
            df = data.to_df()
            df = df.reset_index()

            # Standardize columns
            # Databento OHLCV columns: ts_event, open, high, low, close, volume
            if "ts_event" in df.columns:
                df = df.rename(columns={"ts_event": "timestamp"})

            df.to_csv(csv_path, index=False)
            print(f"  {ticker}: saved {len(df):,} rows to {csv_path}")
            download_report[ticker] = {"status": "ok", "rows": len(df)}

        except Exception as e:
            print(f"  {ticker}: ERROR - {e}")
            download_report[ticker] = {"status": "error", "error": str(e)}

    return download_report


def analyze_quality(data_dir: str, results_dir: str) -> dict:
    """Run data quality analysis on downloaded 1-min bars."""
    os.makedirs(results_dir, exist_ok=True)
    report = {"tickers": {}, "pairs": {}}

    print("\n" + "=" * 70)
    print("DATA QUALITY ANALYSIS")
    print("=" * 70)

    # --- Per-ticker analysis ---
    print(f"\n{'Ticker':<8s} {'Rows':>10s} {'Start':<12s} {'End':<12s} "
          f"{'TradDays':>9s} {'Bars/Day':>9s} {'Gaps>5m':>8s} {'NaN%':>6s}")
    print("-" * 80)

    ticker_dfs = {}
    for ticker in TICKERS:
        csv_path = os.path.join(data_dir, f"{ticker}.csv")
        if not os.path.exists(csv_path):
            print(f"  {ticker}: MISSING")
            continue

        df = pd.read_csv(csv_path)

        # Find timestamp column
        ts_col = None
        for candidate in ["timestamp", "ts_event", "ts_recv"]:
            if candidate in df.columns:
                ts_col = candidate
                break
        if ts_col is None:
            # Try first column
            ts_col = df.columns[0]

        df["ts"] = pd.to_datetime(df[ts_col], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)

        # Basic stats
        n_rows = len(df)
        start_date = df["ts"].iloc[0].strftime("%Y-%m-%d")
        end_date = df["ts"].iloc[-1].strftime("%Y-%m-%d")

        # Trading days
        df["date"] = df["ts"].dt.date
        n_trading_days = df["date"].nunique()
        bars_per_day = n_rows / max(n_trading_days, 1)

        # Gaps > 5 minutes (within same day)
        df["time_diff"] = df["ts"].diff().dt.total_seconds()
        intraday_mask = df["time_diff"] < 3600 * 16  # ignore overnight
        n_gaps = int((df.loc[intraday_mask, "time_diff"] > 300).sum())

        # NaN check
        price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
        nan_pct = df[price_cols].isna().any(axis=1).mean() * 100 if price_cols else 0

        print(f"{ticker:<8s} {n_rows:>10,} {start_date:<12s} {end_date:<12s} "
              f"{n_trading_days:>9,} {bars_per_day:>9.1f} {n_gaps:>8,} {nan_pct:>5.2f}%")

        # Trading hours distribution
        df["hour"] = df["ts"].dt.tz_convert("America/New_York").dt.hour
        hour_dist = df["hour"].value_counts().sort_index()
        # Regular hours: 9:30-16:00 = hours 9-15
        rth_mask = df["hour"].between(9, 15)
        n_rth = rth_mask.sum()
        rth_pct = n_rth / n_rows * 100

        # Bars per day during RTH only
        rth_per_day = n_rth / max(n_trading_days, 1)

        ticker_dfs[ticker] = df

        report["tickers"][ticker] = {
            "n_rows": n_rows,
            "start": start_date,
            "end": end_date,
            "n_trading_days": n_trading_days,
            "bars_per_day_total": round(bars_per_day, 1),
            "bars_per_day_rth": round(rth_per_day, 1),
            "n_gaps_gt_5min": n_gaps,
            "nan_pct": round(nan_pct, 4),
            "rth_pct": round(rth_pct, 2),
            "hour_distribution": {int(h): int(c) for h, c in hour_dist.items()},
        }

    # --- Per-pair analysis ---
    print(f"\n{'Pair':<10s} {'AlignedBars':>12s} {'AlignedDays':>12s} "
          f"{'RTH Bars':>10s} {'RTH/Day':>8s} {'Corr':>6s}")
    print("-" * 70)

    for pair_name, (ta, tb) in PAIRS.items():
        if ta not in ticker_dfs or tb not in ticker_dfs:
            print(f"{pair_name}: missing ticker data")
            continue

        dfa = ticker_dfs[ta][["ts", "close", "date", "hour"]].copy()
        dfb = ticker_dfs[tb][["ts", "close"]].copy()
        dfa = dfa.rename(columns={"close": "close_a"})
        dfb = dfb.rename(columns={"close": "close_b"})

        # Align on exact timestamp
        merged = pd.merge(dfa, dfb, on="ts", how="inner")
        n_aligned = len(merged)
        n_aligned_days = merged["date"].nunique()

        # RTH only
        rth = merged[merged["hour"].between(9, 15)]
        n_rth = len(rth)
        rth_per_day = n_rth / max(n_aligned_days, 1)

        # Log-price correlation
        lpa = np.log(merged["close_a"].values)
        lpb = np.log(merged["close_b"].values)
        corr = np.corrcoef(lpa, lpb)[0, 1]

        print(f"{pair_name:<10s} {n_aligned:>12,} {n_aligned_days:>12,} "
              f"{n_rth:>10,} {rth_per_day:>8.1f} {corr:>6.4f}")

        # Granularity analysis: what K gives what episode length?
        print(f"  Granularity options (RTH bars, {rth_per_day:.0f}/day):")
        for freq_name, agg_factor in [("1-min", 1), ("5-min", 5), ("15-min", 15),
                                       ("30-min", 30), ("hourly", 60)]:
            bars_day = rth_per_day / agg_factor
            if bars_day < 1:
                continue
            for K in [200, 300, 500, 750]:
                days_per_ep = K / bars_day
                total_days = n_aligned_days  # approximate OOS
                n_episodes = total_days / days_per_ep
                if n_episodes >= 5:
                    print(f"    {freq_name:>6s} K={K:>4d}: {bars_day:>5.1f} bars/day, "
                          f"{days_per_ep:>6.1f} days/ep, ~{n_episodes:>5.0f} episodes")

        report["pairs"][pair_name] = {
            "n_aligned_bars": n_aligned,
            "n_aligned_days": n_aligned_days,
            "n_rth_bars": n_rth,
            "rth_bars_per_day": round(rth_per_day, 1),
            "correlation": round(corr, 6),
        }

    # --- Aggregation feasibility summary ---
    print("\n" + "=" * 70)
    print("AGGREGATION FEASIBILITY (for pipeline K=500)")
    print("=" * 70)
    print(f"\n{'Pair':<10s} | {'5-min':^22s} | {'15-min':^22s} | {'hourly':^22s}")
    print(f"{'':10s} | {'bars/d  d/ep  #ep':^22s} | {'bars/d  d/ep  #ep':^22s} | {'bars/d  d/ep  #ep':^22s}")
    print("-" * 82)

    for pair_name in PAIRS:
        pi = report["pairs"].get(pair_name, {})
        rth_pd = pi.get("rth_bars_per_day", 0)
        n_days = pi.get("n_aligned_days", 0)
        parts = [pair_name.ljust(10)]
        for agg in [5, 15, 60]:
            bpd = rth_pd / agg
            if bpd > 0:
                dep = 500 / bpd
                nep = n_days / dep
                parts.append(f"{bpd:>5.1f}  {dep:>5.1f}  {nep:>4.0f}")
            else:
                parts.append(f"{'N/A':^22s}")
        print(" | ".join(parts))

    print("\nTarget: ~50-100 episodes for statistical significance")
    print("Petroleum reference: hourly, 7 bars/day, K=500, ~71 days/ep, ~89 episodes")

    # Save report
    report_path = os.path.join(results_dir, "databento_quality_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Download + analyze Databento equity data")
    parser.add_argument("--out-dir", default="data/equities/databento_1m",
                        help="Directory for raw 1-min CSVs")
    parser.add_argument("--results-dir", default="results/equities",
                        help="Directory for quality report")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download, only run quality analysis")
    args = parser.parse_args()

    if not args.skip_download:
        print("=" * 70)
        print("DOWNLOADING FROM DATABENTO")
        print(f"  Dataset: {DATASET}")
        print(f"  Schema:  {SCHEMA}")
        print(f"  Period:  {START} to {END}")
        print(f"  Tickers: {len(TICKERS)}")
        print(f"  Est. cost: ~$7.71 (covered by free credit)")
        print("=" * 70)
        download_all(args.out_dir)

    analyze_quality(args.out_dir, args.results_dir)


if __name__ == "__main__":
    main()
