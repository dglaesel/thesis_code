#!/usr/bin/env python3
"""
Backward ratio adjustment for futures continuous series.

Removes roll jumps from raw 1-min Databento CSVs by applying multiplicative
backward ratio adjustment. The most recent contract is untouched; older
contracts are scaled so prices are continuous across roll boundaries.

Usage:
    python scripts/backward_ratio_adjust.py \
        --raw-dir data/historical/raw \
        --out-dir data/historical_adjusted/raw
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Loading (mirrors prepare_historical_data.py)
# ---------------------------------------------------------------------------
def load_databento_1min(path: str) -> pd.DataFrame:
    """Load a Databento ohlcv-1m CSV, parse timestamps as UTC."""
    df = pd.read_csv(
        path,
        usecols=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"],
        parse_dates=["ts_event"],
    )
    if df["ts_event"].dt.tz is None:
        df["ts_event"] = df["ts_event"].dt.tz_localize("UTC")
    df = df.sort_values("ts_event").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Core adjustment logic
# ---------------------------------------------------------------------------
def adjust_commodity(raw_path: str, out_path: str) -> dict:
    """
    Apply backward ratio adjustment to one commodity.

    Returns a report dict with roll statistics.
    """
    commodity = os.path.basename(raw_path).replace("_1m.csv", "")
    print(f"\n{'='*60}")
    print(f"Backward ratio adjustment: {commodity}")
    print(f"{'='*60}")

    # --- Load ---
    print(f"  Loading {raw_path}...")
    df = load_databento_1min(raw_path)
    n_rows = len(df)
    print(f"  Loaded {n_rows:,} rows")
    print(f"  Date range: {df['ts_event'].iloc[0]} -> {df['ts_event'].iloc[-1]}")

    # --- Detect rolls ---
    # A roll occurs where instrument_id changes
    df["is_roll"] = df["instrument_id"] != df["instrument_id"].shift(1)
    df.loc[df.index[0], "is_roll"] = False
    roll_indices = df.index[df["is_roll"]].tolist()
    n_rolls = len(roll_indices)
    print(f"  Detected {n_rolls} contract rolls")

    if n_rolls == 0:
        print("  No rolls detected -- copying file unchanged.")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.drop(columns=["is_roll"]).to_csv(out_path, index=False)
        return {
            "commodity": commodity,
            "n_rows": n_rows,
            "n_rolls": 0,
            "rolls": [],
            "date_range_start": str(df["ts_event"].iloc[0]),
            "date_range_end": str(df["ts_event"].iloc[-1]),
        }

    # --- Compute per-roll ratios ---
    # At each roll boundary t_roll:
    #   ratio = close[t_roll] / close[t_roll - 1]
    # This is (new contract first bar close) / (old contract last bar close)
    roll_info = []
    for idx in roll_indices:
        if idx == 0:
            # Edge case: first row is a roll -- skip (no prior bar)
            continue
        new_close = df.loc[idx, "close"]
        old_close = df.loc[idx - 1, "close"]
        if old_close == 0 or np.isnan(old_close):
            print(f"  WARNING: old_close=0 or NaN at index {idx}, skipping roll")
            continue
        ratio = new_close / old_close
        ts = df.loc[idx, "ts_event"]
        old_id = df.loc[idx - 1, "instrument_id"]
        new_id = df.loc[idx, "instrument_id"]
        roll_info.append({
            "roll_index": int(idx),
            "timestamp": str(ts),
            "old_instrument_id": int(old_id),
            "new_instrument_id": int(new_id),
            "old_close": float(old_close),
            "new_close": float(new_close),
            "ratio": float(ratio),
            "log_ratio": float(np.log(ratio)),
        })
        print(f"  Roll #{len(roll_info):3d} at {str(ts)[:19]}  "
              f"id {old_id}->{new_id}  "
              f"ratio={ratio:.6f}  log_ratio={np.log(ratio):+.6f}")

    if len(roll_info) == 0:
        print("  No valid rolls -- copying file unchanged.")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.drop(columns=["is_roll"]).to_csv(out_path, index=False)
        return {
            "commodity": commodity,
            "n_rows": n_rows,
            "n_rolls": 0,
            "rolls": [],
            "date_range_start": str(df["ts_event"].iloc[0]),
            "date_range_end": str(df["ts_event"].iloc[-1]),
        }

    # --- Build cumulative adjustment factors ---
    # The most recent (last) contract segment has factor = 1.0.
    # Going backward through rolls, each older segment's factor is the
    # product of all subsequent roll ratios (so older prices are scaled
    # to match the current contract level).
    #
    # If ratio > 1 at a roll, the new contract trades higher than the old.
    # We need to multiply the old contract prices by this ratio to eliminate
    # the upward jump. For multiple rolls, we accumulate multiplicatively.
    #
    # Segments: [0, roll_1), [roll_1, roll_2), ..., [roll_n, end]
    #           factor_0      factor_1              factor_n = 1.0
    #
    # factor for segment before roll k = product of ratios from roll k onward
    roll_indices_valid = [r["roll_index"] for r in roll_info]
    ratios = [r["ratio"] for r in roll_info]

    # Cumulative product from right: factor for segment ending just before
    # roll k is product(ratios[k:])
    # Number of segments = n_valid_rolls + 1
    # Segment boundaries: [0, roll_0), [roll_0, roll_1), ..., [roll_{n-1}, end]
    n_valid = len(roll_indices_valid)
    cum_factors = np.ones(n_valid + 1)  # one per segment
    # Last segment (most recent contract): factor = 1.0
    # Second-to-last segment: factor = 1.0 / ratio[-1]
    #   Wait -- let me think more carefully.
    #
    # At roll k, new_close / old_close = ratio_k.
    # To make old_close continuous with new_close, we want:
    #   adjusted_old_close = old_close * ratio_k = new_close
    # For the segment before roll k, ALL prices get multiplied by
    #   product(ratio_j for j >= k)  (all subsequent ratios including k)
    #
    # Segment index 0: before first roll -> factor = product(all ratios)
    # Segment index i: between roll i-1 and roll i -> factor = product(ratios[i:])
    # Segment index n: after last roll -> factor = 1.0

    for i in range(n_valid - 1, -1, -1):
        cum_factors[i] = cum_factors[i + 1] * ratios[i]

    # Store cumulative factors in roll_info for the report
    for i, r in enumerate(roll_info):
        r["cumulative_factor"] = float(cum_factors[i])

    print(f"\n  Cumulative factor range: [{cum_factors.min():.6f}, {cum_factors.max():.6f}]")
    print(f"  Factor for oldest segment: {cum_factors[0]:.6f}")

    # --- Apply adjustment factors ---
    print(f"\n  Applying adjustment factors to OHLC prices...")
    ohlc_cols = ["open", "high", "low", "close"]
    factor_col = np.ones(n_rows, dtype=np.float64)

    # Build segment boundaries
    # Segment 0: rows [0, roll_indices_valid[0])
    # Segment k: rows [roll_indices_valid[k-1], roll_indices_valid[k])
    # Segment n: rows [roll_indices_valid[-1], end)
    boundaries = [0] + roll_indices_valid + [n_rows]
    for seg_idx in range(len(boundaries) - 1):
        start = boundaries[seg_idx]
        end = boundaries[seg_idx + 1]
        factor_col[start:end] = cum_factors[seg_idx]
        if seg_idx % 5 == 0 or seg_idx == len(boundaries) - 2:
            print(f"    Segment {seg_idx:3d}: rows [{start:>8,}, {end:>8,})  "
                  f"factor={cum_factors[seg_idx]:.6f}")

    # Apply to OHLC (volume unchanged)
    for col in ohlc_cols:
        df[col] = df[col].values * factor_col

    # Verify: check that roll jumps are removed
    print(f"\n  Verifying roll-jump removal...")
    max_residual = 0.0
    for r in roll_info:
        idx = r["roll_index"]
        adj_new = df.loc[idx, "close"]
        adj_old = df.loc[idx - 1, "close"]
        residual = abs(adj_new / adj_old - 1.0) if adj_old != 0 else float("inf")
        max_residual = max(max_residual, residual)
    print(f"  Max residual roll jump (should be near 0 from ratio, "
          f"nonzero from intrabar movement): {max_residual:.6f}")

    # --- Save ---
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df = df.drop(columns=["is_roll"])
    print(f"\n  Saving adjusted data to {out_path}...")
    out_df.to_csv(out_path, index=False)
    print(f"  Done. {len(out_df):,} rows written.")

    # --- Report ---
    report = {
        "commodity": commodity,
        "n_rows": n_rows,
        "n_rolls": n_valid,
        "cumulative_factor_oldest": float(cum_factors[0]),
        "cumulative_factor_range": [float(cum_factors.min()), float(cum_factors.max())],
        "mean_abs_log_ratio": float(np.mean(np.abs([r["log_ratio"] for r in roll_info]))),
        "max_abs_log_ratio": float(np.max(np.abs([r["log_ratio"] for r in roll_info]))),
        "date_range_start": str(df["ts_event"].iloc[0]),
        "date_range_end": str(df["ts_event"].iloc[-1]),
        "rolls": roll_info,
    }
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Backward ratio adjustment for futures 1-min CSVs"
    )
    parser.add_argument(
        "--raw-dir",
        default="data/historical/raw",
        help="Directory containing raw *_1m.csv files (default: data/historical/raw)",
    )
    parser.add_argument(
        "--out-dir",
        default="data/historical_adjusted/raw",
        help="Output directory for adjusted CSVs (default: data/historical_adjusted/raw)",
    )
    parser.add_argument(
        "--commodities",
        default="HO,RB",
        help="Comma-separated commodity tickers (default: HO,RB)",
    )
    args = parser.parse_args()

    commodities = [c.strip() for c in args.commodities.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    all_reports = {}
    for commodity in commodities:
        raw_path = os.path.join(args.raw_dir, f"{commodity}_1m.csv")
        if not os.path.exists(raw_path):
            print(f"ERROR: Raw file not found: {raw_path}", file=sys.stderr)
            sys.exit(1)

        out_path = os.path.join(args.out_dir, f"{commodity}_1m.csv")
        report = adjust_commodity(raw_path, out_path)
        all_reports[commodity] = report

    # --- Save combined report ---
    report_path = os.path.join(args.out_dir, "adjustment_report.json")
    with open(report_path, "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
    print(f"\n{'='*60}")
    print(f"Adjustment complete. Report saved to {report_path}")

    # Print summary
    for commodity, r in all_reports.items():
        print(f"\n  {commodity}: {r['n_rolls']} rolls, "
              f"cumulative factor range "
              f"[{r.get('cumulative_factor_range', [1, 1])[0]:.4f}, "
              f"{r.get('cumulative_factor_range', [1, 1])[1]:.4f}]")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
