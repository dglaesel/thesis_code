#!/usr/bin/env python3
"""
Check Databento cost and data availability for intraday equity data.

Uses FREE metadata endpoints only -- no data download costs.

Checks datasets: DBEQ.BASIC (aggregated), XNAS.ITCH (Nasdaq), ARCX.PILLAR (NYSE Arca)
For each of 14 tickers, checks 1-min and 5-min bar costs.

Usage:
    python scripts/equities_databento_cost.py [--out-dir results/equities]

Requires: DATABENTO_API_KEY environment variable
"""
from __future__ import annotations
import argparse, json, os, sys


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TICKERS = [
    "XLE", "VDE", "XLF", "VFH", "QQQ", "XLK", "SPY", "IVV",
    "KO", "PEP", "V", "MA", "XOM", "CVX",
]

DATASETS = [
    "DBEQ.BASIC",    # Aggregated equities (cheapest, delayed)
    "XNAS.ITCH",     # Nasdaq TotalView ITCH
    "ARCX.PILLAR",   # NYSE Arca (ETFs trade here)
]

SCHEMAS = ["ohlcv-1m", "ohlcv-1h", "ohlcv-1d"]

# Per-dataset start dates (from metadata queries)
DATASET_STARTS = {
    "DBEQ.BASIC":  "2023-03-28",
    "XNAS.ITCH":   "2018-05-01",
    "ARCX.PILLAR":  "2018-05-01",
}
FALLBACK_START = "2018-05-01"
END = "2025-12-31"


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------
def check_databento_costs(out_dir: str) -> dict:
    """Query Databento metadata for cost and availability of equity tickers."""

    try:
        import databento as db
    except ImportError:
        print("ERROR: databento not installed. Run: pip install databento")
        print("       Also set DATABENTO_API_KEY environment variable.")
        sys.exit(1)

    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: DATABENTO_API_KEY environment variable not set.")
        print("       Get a free key at https://databento.com")
        sys.exit(1)

    client = db.Historical(key=api_key)

    report = {
        "tickers": TICKERS,
        "datasets_checked": DATASETS,
        "schemas": SCHEMAS,
        "date_ranges": {ds: {"start": DATASET_STARTS.get(ds, FALLBACK_START), "end": END}
                        for ds in DATASETS},
        "dataset_details": {},
        "per_ticker": {},
        "summary": {},
    }

    # ----- 1. Check dataset availability -----
    print("Checking dataset availability ...")
    try:
        available_datasets = client.metadata.list_datasets()
        available_names = [d if isinstance(d, str) else getattr(d, "dataset", str(d))
                           for d in available_datasets]
    except Exception as e:
        print(f"  WARNING: Could not list datasets: {e}")
        available_names = []

    for ds in DATASETS:
        is_available = ds in available_names
        report["dataset_details"][ds] = {"available": is_available}

        if is_available:
            try:
                ds_range = client.metadata.get_dataset_range(dataset=ds)
                report["dataset_details"][ds]["range"] = {
                    "start": str(getattr(ds_range, "start", None)),
                    "end": str(getattr(ds_range, "end", None)),
                }
                print(f"  {ds}: available, range {ds_range}")
            except Exception as e:
                report["dataset_details"][ds]["range"] = {"error": str(e)}
                print(f"  {ds}: available, range query failed: {e}")
        else:
            print(f"  {ds}: NOT available in account")

    # ----- 2. Per-ticker cost and record count -----
    print(f"\nQuerying per-ticker costs ({len(TICKERS)} tickers x "
          f"{len(DATASETS)} datasets x {len(SCHEMAS)} schemas) ...")

    dataset_totals = {ds: {s: 0.0 for s in SCHEMAS} for ds in DATASETS}

    for ticker in TICKERS:
        report["per_ticker"][ticker] = {}

        for ds in DATASETS:
            ds_info = report["dataset_details"].get(ds, {})
            if not ds_info.get("available", False):
                report["per_ticker"][ticker][ds] = {
                    "error": "dataset_not_available"
                }
                continue

            ds_start = DATASET_STARTS.get(ds, FALLBACK_START)

            ticker_ds = {}
            for schema in SCHEMAS:
                entry = {"cost": None, "record_count": None}

                # Cost query
                try:
                    cost = client.metadata.get_cost(
                        dataset=ds,
                        symbols=[ticker],
                        schema=schema,
                        stype_in="raw_symbol",
                        start=ds_start,
                        end=END,
                    )
                    cost_val = float(cost) if not hasattr(cost, "total") else float(cost.total)
                    entry["cost"] = round(cost_val, 4)
                    dataset_totals[ds][schema] += cost_val
                except Exception as e:
                    entry["cost_error"] = str(e)

                # Record count query
                try:
                    count = client.metadata.get_record_count(
                        dataset=ds,
                        symbols=[ticker],
                        schema=schema,
                        stype_in="raw_symbol",
                        start=ds_start,
                        end=END,
                    )
                    count_val = int(count) if not hasattr(count, "total") else int(count.total)
                    entry["record_count"] = count_val
                except Exception as e:
                    entry["count_error"] = str(e)

                ticker_ds[schema] = entry

            report["per_ticker"][ticker][ds] = ticker_ds
            _print_ticker_status(ticker, ds, ticker_ds)

    # ----- 3. Summary -----
    print(f"\n{'='*70}")
    print("COST SUMMARY")
    print(f"{'='*70}")

    cheapest_ds = None
    cheapest_total = float("inf")

    for ds in DATASETS:
        ds_info = report["dataset_details"].get(ds, {})
        if not ds_info.get("available", False):
            print(f"  {ds:20s}: not available")
            continue

        total_1m = dataset_totals[ds].get("ohlcv-1m", 0.0)
        total_1h = dataset_totals[ds].get("ohlcv-1h", 0.0)
        total_1d = dataset_totals[ds].get("ohlcv-1d", 0.0)
        ds_start = DATASET_STARTS.get(ds, FALLBACK_START)
        print(f"  {ds:20s}: 1m=${total_1m:8.2f}  1h=${total_1h:8.2f}  "
              f"1d=${total_1d:8.2f}  (from {ds_start})")

        report["summary"][ds] = {
            "start": ds_start,
            "total_cost_1m": round(total_1m, 2),
            "total_cost_1h": round(total_1h, 2),
            "total_cost_1d": round(total_1d, 2),
        }

        # Find cheapest 1m source
        if 0 < total_1m < cheapest_total:
            cheapest_total = total_1m
            cheapest_ds = ds

    if cheapest_ds:
        report["summary"]["cheapest_dataset"] = cheapest_ds
        report["summary"]["cheapest_total"] = round(cheapest_total, 2)
        print(f"\n  Cheapest: {cheapest_ds} (${cheapest_total:.2f})")

    return report


def _print_ticker_status(ticker: str, ds: str, ticker_ds: dict):
    """Print one-line status for a ticker/dataset combo."""
    parts = []
    for schema in SCHEMAS:
        entry = ticker_ds.get(schema, {})
        cost = entry.get("cost")
        count = entry.get("record_count")
        if cost is not None:
            parts.append(f"{schema}=${cost:.2f}")
            if count is not None:
                parts.append(f"({count:,} records)")
        elif "cost_error" in entry:
            parts.append(f"{schema}=ERR")
        else:
            parts.append(f"{schema}=N/A")
    print(f"  {ticker:6s} @ {ds:15s}: {' | '.join(parts)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Check Databento cost and availability for intraday equity data."
    )
    parser.add_argument(
        "--out-dir", default="results/equities",
        help="Output directory (default: results/equities)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    report = check_databento_costs(args.out_dir)

    # Save JSON
    out_path = os.path.join(args.out_dir, "databento_cost_breakdown.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
