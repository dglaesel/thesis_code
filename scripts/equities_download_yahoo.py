#!/usr/bin/env python3
"""
Download daily adjusted close data for equity pair candidates from Yahoo Finance.

7 pairs, 2015-01-01 to 2025-12-31:
  Wave 1 ETFs: XLE/VDE, XLF/VFH, QQQ/XLK, SPY/IVV
  Wave 2 Stocks: KO/PEP, V/MA, XOM/CVX

Usage:
    python scripts/equities_download_yahoo.py [--out-dir data/equities]
"""
from __future__ import annotations
import argparse, os, sys, json, time
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance not installed. Run: pip install yfinance")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Pair definitions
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

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"
MAX_GAP_BUSINESS_DAYS = 5


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _download_ticker(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted close for a single ticker. Returns Series indexed by date."""
    print(f"  Downloading {ticker} ...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    # yfinance may return MultiIndex columns when downloading single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if "Close" not in df.columns:
        raise ValueError(f"No 'Close' column for {ticker}. Columns: {list(df.columns)}")

    series = df["Close"].dropna()
    series.index = pd.DatetimeIndex(series.index).normalize()
    series.name = ticker
    return series


def _validate_pair(close_a: pd.Series, close_b: pd.Series,
                   pair_name: str) -> dict:
    """Validate aligned pair data. Returns validation report dict."""
    report = {
        "pair": pair_name,
        "ticker_a": close_a.name,
        "ticker_b": close_b.name,
        "n_obs": len(close_a),
        "date_start": str(close_a.index[0].date()),
        "date_end": str(close_a.index[-1].date()),
        "warnings": [],
    }

    # Check for non-positive prices
    if (close_a <= 0).any():
        report["warnings"].append(f"{close_a.name}: {(close_a <= 0).sum()} non-positive prices")
    if (close_b <= 0).any():
        report["warnings"].append(f"{close_b.name}: {(close_b <= 0).sum()} non-positive prices")

    # Check for gaps > MAX_GAP_BUSINESS_DAYS
    date_diffs = pd.Series(close_a.index).diff().dt.days.dropna()
    max_gap = int(date_diffs.max()) if len(date_diffs) > 0 else 0
    report["max_gap_calendar_days"] = max_gap

    # Convert calendar gap to approximate business days (rough: gap * 5/7)
    max_gap_bdays = max_gap * 5 / 7
    report["max_gap_approx_bdays"] = round(max_gap_bdays, 1)
    if max_gap_bdays > MAX_GAP_BUSINESS_DAYS:
        report["warnings"].append(
            f"Max gap ~{max_gap_bdays:.1f} business days "
            f"({max_gap} calendar days) exceeds threshold {MAX_GAP_BUSINESS_DAYS}"
        )

    # Missing percentage relative to expected business days
    idx = close_a.index
    expected_bdays = pd.bdate_range(idx[0], idx[-1])
    missing = len(expected_bdays) - len(idx)
    missing_pct = 100.0 * missing / len(expected_bdays) if len(expected_bdays) > 0 else 0.0
    report["expected_bdays"] = len(expected_bdays)
    report["missing_days"] = int(missing)
    report["missing_pct"] = round(missing_pct, 3)

    report["valid"] = len(report["warnings"]) == 0
    return report


# ---------------------------------------------------------------------------
# Main download logic
# ---------------------------------------------------------------------------
def download_all_pairs(out_dir: str, start: str = START_DATE,
                       end: str = END_DATE) -> dict:
    """Download and save all pairs. Returns full download report."""
    os.makedirs(out_dir, exist_ok=True)
    full_report = {"pairs": {}, "download_time": None}
    t0 = time.time()

    for pair_name, (ticker_a, ticker_b) in PAIRS.items():
        print(f"\n{'='*60}")
        print(f"Pair: {pair_name} ({ticker_a} / {ticker_b})")
        print(f"{'='*60}")

        try:
            # Download both tickers
            series_a = _download_ticker(ticker_a, start, end)
            time.sleep(1.0)  # rate limit
            series_b = _download_ticker(ticker_b, start, end)
            time.sleep(1.0)  # rate limit

            # Align dates (inner join)
            aligned = pd.DataFrame({
                "close_a": series_a,
                "close_b": series_b,
            }).dropna()

            if len(aligned) == 0:
                print(f"  WARNING: No overlapping dates for {pair_name}")
                full_report["pairs"][pair_name] = {
                    "error": "no_overlapping_dates",
                    "n_obs_a": len(series_a),
                    "n_obs_b": len(series_b),
                }
                continue

            print(f"  Aligned: {len(aligned)} observations "
                  f"({aligned.index[0].date()} to {aligned.index[-1].date()})")

            # Validate
            report = _validate_pair(
                aligned["close_a"].rename(ticker_a),
                aligned["close_b"].rename(ticker_b),
                pair_name,
            )
            full_report["pairs"][pair_name] = report

            if report["warnings"]:
                for w in report["warnings"]:
                    print(f"  WARNING: {w}")
            else:
                print(f"  Validation: OK")

            # Save CSV
            pair_dir = os.path.join(out_dir, pair_name)
            os.makedirs(pair_dir, exist_ok=True)
            csv_path = os.path.join(pair_dir, "daily.csv")

            save_df = aligned.copy()
            save_df.index.name = "date"
            save_df.to_csv(csv_path, float_format="%.6f")
            print(f"  Saved: {csv_path} ({len(save_df)} rows)")

        except Exception as e:
            print(f"  ERROR: {e}")
            full_report["pairs"][pair_name] = {"error": str(e)}

    elapsed = time.time() - t0
    full_report["download_time"] = f"{elapsed:.1f}s"
    full_report["start_date"] = start
    full_report["end_date"] = end
    full_report["n_pairs"] = len(PAIRS)

    # Save report
    report_path = os.path.join(out_dir, "download_report.json")
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2, default=str)
    print(f"\nReport saved: {report_path}")

    # Summary
    print(f"\n{'='*60}")
    print("DOWNLOAD SUMMARY")
    print(f"{'='*60}")
    for pname, pinfo in full_report["pairs"].items():
        if "error" in pinfo:
            print(f"  {pname:12s}: FAILED ({pinfo['error']})")
        else:
            print(f"  {pname:12s}: {pinfo['n_obs']:5d} obs, "
                  f"missing {pinfo['missing_pct']:.1f}%, "
                  f"max gap ~{pinfo['max_gap_approx_bdays']:.0f} bdays"
                  f"{'  [WARN]' if pinfo['warnings'] else ''}")
    print(f"\nTotal time: {elapsed:.1f}s")

    return full_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Download daily adjusted close data for equity pairs from Yahoo Finance."
    )
    parser.add_argument(
        "--out-dir", default="data/equities",
        help="Output directory for pair data (default: data/equities)",
    )
    parser.add_argument(
        "--start", default=START_DATE,
        help=f"Start date (default: {START_DATE})",
    )
    parser.add_argument(
        "--end", default=END_DATE,
        help=f"End date (default: {END_DATE})",
    )
    args = parser.parse_args()

    download_all_pairs(args.out_dir, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
