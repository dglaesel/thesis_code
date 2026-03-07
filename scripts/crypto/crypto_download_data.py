"""Download Binance USDT-M perpetual futures data: 5-minute klines + funding rates.

Sources (free, no API key):
  - Monthly klines:  data.binance.vision/data/futures/um/monthly/klines/{SYMBOL}/5m/
  - Monthly funding: data.binance.vision/data/futures/um/monthly/fundingRate/{SYMBOL}/

Usage:
    python scripts/crypto/crypto_download_data.py --config config/crypto.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

BASE_URL = "https://data.binance.vision/data/futures/um/monthly"


def _month_range(start_ym: str, end_ym: str) -> list[str]:
    """Generate YYYY-MM strings from start to end inclusive."""
    sy, sm = int(start_ym[:4]), int(start_ym[5:7])
    ey, em = int(end_ym[:4]), int(end_ym[5:7])
    months = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _download_file(url: str, dest: str, retries: int = 3) -> bool:
    """Download URL to dest with retry + exponential backoff. Returns True on success."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"  Retry {attempt + 1}/{retries} after {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"  FAILED: {url} — {e}")
                return False
    return False


def download_monthly_klines(
    symbol: str, start_ym: str, end_ym: str, out_dir: str, retries: int = 3,
) -> dict:
    """Download monthly 5m kline ZIPs for a symbol."""
    months = _month_range(start_ym, end_ym)
    sym_dir = os.path.join(out_dir, symbol)
    os.makedirs(sym_dir, exist_ok=True)
    results = {"downloaded": 0, "skipped": 0, "failed": 0, "months": []}
    for ym in months:
        fname = f"{symbol}-5m-{ym}.zip"
        dest = os.path.join(sym_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            results["skipped"] += 1
            continue
        url = f"{BASE_URL}/klines/{symbol}/5m/{fname}"
        print(f"  Downloading {fname}...")
        if _download_file(url, dest, retries):
            results["downloaded"] += 1
            results["months"].append(ym)
        else:
            results["failed"] += 1
    return results


def download_monthly_funding(
    symbol: str, start_ym: str, end_ym: str, out_dir: str, retries: int = 3,
) -> dict:
    """Download monthly funding rate ZIPs for a symbol."""
    months = _month_range(start_ym, end_ym)
    sym_dir = os.path.join(out_dir, symbol, "funding")
    os.makedirs(sym_dir, exist_ok=True)
    results = {"downloaded": 0, "skipped": 0, "failed": 0}
    for ym in months:
        fname = f"{symbol}-fundingRate-{ym}.zip"
        dest = os.path.join(sym_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 100:
            results["skipped"] += 1
            continue
        url = f"{BASE_URL}/fundingRate/{symbol}/{fname}"
        print(f"  Downloading funding {fname}...")
        if _download_file(url, dest, retries):
            results["downloaded"] += 1
        else:
            results["failed"] += 1
    return results


def extract_all_zips(raw_dir: str) -> int:
    """Extract all ZIPs in raw_dir tree. Returns count extracted."""
    count = 0
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if not f.endswith(".zip"):
                continue
            zip_path = os.path.join(root, f)
            csv_name = f.replace(".zip", ".csv")
            csv_path = os.path.join(root, csv_name)
            if os.path.exists(csv_path):
                continue
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(root)
                count += 1
            except zipfile.BadZipFile:
                print(f"  Bad ZIP: {zip_path}")
    return count


def verify_data(raw_dir: str) -> dict:
    """Quick verification: count CSVs, date range, total bars."""
    import csv as csv_mod
    summary = {}
    for symbol_dir in sorted(Path(raw_dir).iterdir()):
        if not symbol_dir.is_dir():
            continue
        sym = symbol_dir.name
        csvs = sorted(symbol_dir.glob("*.csv"))
        if not csvs:
            summary[sym] = {"n_csvs": 0, "total_rows": 0}
            continue
        total_rows = 0
        first_ts = None
        last_ts = None
        for csv_path in csvs:
            if "funding" in str(csv_path):
                continue
            try:
                with open(csv_path, "r") as fh:
                    reader = csv_mod.reader(fh)
                    rows = list(reader)
                    if rows:
                        total_rows += len(rows)
                        ts_first = int(rows[0][0])
                        ts_last = int(rows[-1][0])
                        if first_ts is None or ts_first < first_ts:
                            first_ts = ts_first
                        if last_ts is None or ts_last > last_ts:
                            last_ts = ts_last
            except Exception:
                pass
        from datetime import datetime, timezone
        summary[sym] = {
            "n_csvs": len(csvs),
            "total_rows": total_rows,
            "first_date": datetime.fromtimestamp(first_ts / 1000, tz=timezone.utc).isoformat() if first_ts else None,
            "last_date": datetime.fromtimestamp(last_ts / 1000, tz=timezone.utc).isoformat() if last_ts else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Download Binance crypto futures data")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument("--symbols", nargs="*", default=None,
                        help="Override symbols (default: from config)")
    parser.add_argument("--skip-funding", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    raw_dir = config["data"]["raw_dir"]
    start_ym = config["dates"]["download_start"]
    end_ym = config["dates"]["download_end"]
    symbols = args.symbols or [config["pair"]["asset_a"], config["pair"]["asset_b"]]

    if args.verify_only:
        summary = verify_data(raw_dir)
        for sym, info in summary.items():
            print(f"{sym}: {info}")
        return

    print(f"=== Downloading {symbols} klines from {start_ym} to {end_ym} ===")
    for sym in symbols:
        print(f"\n--- {sym} klines ---")
        res = download_monthly_klines(sym, start_ym, end_ym, raw_dir)
        print(f"  Downloaded: {res['downloaded']}, Skipped: {res['skipped']}, Failed: {res['failed']}")

    if not args.skip_funding:
        print(f"\n=== Downloading funding rates ===")
        for sym in symbols:
            print(f"\n--- {sym} funding ---")
            res = download_monthly_funding(sym, start_ym, end_ym, raw_dir)
            print(f"  Downloaded: {res['downloaded']}, Skipped: {res['skipped']}, Failed: {res['failed']}")

    print(f"\n=== Extracting ZIPs ===")
    n = extract_all_zips(raw_dir)
    print(f"  Extracted {n} new files")

    print(f"\n=== Verification ===")
    summary = verify_data(raw_dir)
    for sym, info in summary.items():
        print(f"  {sym}: {info}")

    print("\nDone.")


if __name__ == "__main__":
    main()
