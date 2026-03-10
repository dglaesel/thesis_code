#!/usr/bin/env python3
"""
Verification plots for backward ratio adjustment.

Generates diagnostic plots comparing raw vs adjusted data to verify
the ratio adjustment was applied correctly. Designed for HPC (Agg backend).

Usage:
    python scripts/verify_ratio_adjustment.py \
        --raw-dir data/historical/raw \
        --adj-dir data/historical_adjusted \
        --out-dir data/historical_adjusted/verification
"""
from __future__ import annotations
import argparse, os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


COMMODITIES = ["HO", "RB"]


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_1min(path: str) -> pd.DataFrame:
    """Load a 1-min CSV (raw or adjusted), parse timestamps."""
    df = pd.read_csv(
        path,
        usecols=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"],
        parse_dates=["ts_event"],
    )
    if df["ts_event"].dt.tz is None:
        df["ts_event"] = df["ts_event"].dt.tz_localize("UTC")
    df = df.sort_values("ts_event").reset_index(drop=True)
    return df


def detect_roll_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Return timestamps where instrument_id changes."""
    is_roll = df["instrument_id"] != df["instrument_id"].shift(1)
    is_roll.iloc[0] = False
    return df.loc[is_roll, "ts_event"].tolist()


def load_adjustment_report(adj_dir: str) -> dict:
    """Load the adjustment_report.json produced by backward_ratio_adjust.py."""
    report_path = os.path.join(adj_dir, "raw", "adjustment_report.json")
    if not os.path.exists(report_path):
        # Try adj_dir directly
        report_path = os.path.join(adj_dir, "adjustment_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Plot 1: Price overlay (raw vs adjusted log-close)
# ---------------------------------------------------------------------------
def plot_price_overlay(
    raw_data: dict[str, pd.DataFrame],
    adj_data: dict[str, pd.DataFrame],
    roll_dates: dict[str, list],
    out_dir: str,
):
    """Raw vs adjusted log(close) overlay with roll date markers."""
    for commodity in COMMODITIES:
        print(f"  Plotting price overlay for {commodity}...")
        raw = raw_data[commodity]
        adj = adj_data[commodity]
        rolls = roll_dates[commodity]

        # Downsample to hourly for plotting (1-min is too dense)
        raw_h = raw.set_index("ts_event")["close"].resample("1h").last().dropna()
        adj_h = adj.set_index("ts_event")["close"].resample("1h").last().dropna()

        fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

        # Raw
        ax = axes[0]
        ax.plot(raw_h.index, np.log(raw_h.values), color="red", linewidth=0.5,
                alpha=0.8, label="Raw log(close)")
        for rd in rolls:
            ax.axvline(rd, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_ylabel("log(close)")
        ax.set_title(f"{commodity} -- Raw prices (log scale)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

        # Adjusted
        ax = axes[1]
        ax.plot(adj_h.index, np.log(adj_h.values), color="blue", linewidth=0.5,
                alpha=0.8, label="Adjusted log(close)")
        for rd in rolls:
            ax.axvline(rd, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_ylabel("log(close)")
        ax.set_title(f"{commodity} -- Adjusted prices (log scale)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        fig.suptitle(f"{commodity} Backward Ratio Adjustment: Raw vs Adjusted",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(out_dir, f"{commodity}_price_overlay.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved {path}")


# ---------------------------------------------------------------------------
# Plot 2: Roll-day |dZ| histogram
# ---------------------------------------------------------------------------
def plot_roll_day_dz_histogram(
    raw_data: dict[str, pd.DataFrame],
    adj_data: dict[str, pd.DataFrame],
    roll_dates: dict[str, list],
    out_dir: str,
) -> dict:
    """
    |dZ| histograms at roll days: before vs after adjustment.
    Z = log(HO) - beta*log(RB), beta from OLS on full-sample adjusted log-prices.
    Returns stats for the verification summary.
    """
    print("  Plotting roll-day |dZ| histogram...")

    # Build daily close series for both commodities (raw and adjusted)
    def daily_close(df):
        return df.set_index("ts_event")["close"].resample("1D").last().dropna()

    raw_ho_d = daily_close(raw_data["HO"])
    raw_rb_d = daily_close(raw_data["RB"])
    adj_ho_d = daily_close(adj_data["HO"])
    adj_rb_d = daily_close(adj_data["RB"])

    # Align
    raw_idx = raw_ho_d.index.intersection(raw_rb_d.index)
    adj_idx = adj_ho_d.index.intersection(adj_rb_d.index)

    raw_ho_d = raw_ho_d.loc[raw_idx]
    raw_rb_d = raw_rb_d.loc[raw_idx]
    adj_ho_d = adj_ho_d.loc[adj_idx]
    adj_rb_d = adj_rb_d.loc[adj_idx]

    # OLS beta on adjusted full-sample log-prices
    log_ho_adj = np.log(adj_ho_d.values)
    log_rb_adj = np.log(adj_rb_d.values)
    beta_adj = np.polyfit(log_rb_adj, log_ho_adj, 1)[0]
    print(f"    OLS beta (adjusted): {beta_adj:.4f}")

    # Compute spreads
    z_raw = np.log(raw_ho_d.values) - beta_adj * np.log(raw_rb_d.values)
    z_adj = np.log(adj_ho_d.values) - beta_adj * np.log(adj_rb_d.values)

    dz_raw = np.abs(np.diff(z_raw))
    dz_adj = np.abs(np.diff(z_adj))

    # Identify roll days (union of both commodities, mapped to daily)
    all_roll_dates = set()
    for commodity in COMMODITIES:
        for rd in roll_dates[commodity]:
            all_roll_dates.add(rd.date() if hasattr(rd, 'date') else pd.Timestamp(rd).date())

    # Find indices of roll days in the daily series
    daily_dates = raw_idx.date  # or adj_idx.date
    roll_mask = np.array([d in all_roll_dates for d in daily_dates[1:]])  # shifted by 1 for diff

    if roll_mask.sum() == 0:
        print("    WARNING: No roll days found in daily series -- skipping histogram")
        return {}

    dz_raw_roll = dz_raw[roll_mask]
    dz_adj_roll = dz_adj[roll_mask]
    dz_raw_nonroll = dz_raw[~roll_mask]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0, max(dz_raw_roll.max(), dz_adj_roll.max()) * 1.2, 40)
    ax.hist(dz_raw_roll, bins=bins, alpha=0.6, color="red", label="Raw |dZ| at roll days",
            edgecolor="darkred")
    ax.hist(dz_adj_roll, bins=bins, alpha=0.6, color="blue", label="Adjusted |dZ| at roll days",
            edgecolor="darkblue")
    # Reference: non-roll day distribution (median line)
    median_nonroll = np.median(dz_raw_nonroll) if len(dz_raw_nonroll) > 0 else 0
    ax.axvline(median_nonroll, color="green", linestyle="--", linewidth=2,
               label=f"Median |dZ| non-roll days ({median_nonroll:.4f})")
    ax.set_xlabel("|dZ| (spread change)")
    ax.set_ylabel("Count")
    ax.set_title(f"Roll-Day Spread Jumps: Raw vs Adjusted\n"
                 f"(Z = log(HO) - {beta_adj:.3f}*log(RB), {roll_mask.sum()} roll days)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(out_dir, "roll_day_dZ_histogram.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path}")

    # Stats
    mean_raw = float(np.mean(dz_raw_roll))
    mean_adj = float(np.mean(dz_adj_roll))
    reduction_pct = (1.0 - mean_adj / mean_raw) * 100 if mean_raw > 0 else 0.0
    print(f"    Mean |dZ| raw at rolls:  {mean_raw:.6f}")
    print(f"    Mean |dZ| adj at rolls:  {mean_adj:.6f}")
    print(f"    Reduction: {reduction_pct:.1f}%")

    return {
        "beta_ols": float(beta_adj),
        "n_roll_days": int(roll_mask.sum()),
        "mean_dz_raw_roll": mean_raw,
        "mean_dz_adj_roll": mean_adj,
        "reduction_pct": float(reduction_pct),
        "median_dz_nonroll": float(median_nonroll),
    }


# ---------------------------------------------------------------------------
# Plot 3: Roll zoom panels
# ---------------------------------------------------------------------------
def plot_roll_zooms(
    raw_data: dict[str, pd.DataFrame],
    adj_data: dict[str, pd.DataFrame],
    report: dict,
    out_dir: str,
    n_zooms: int = 4,
):
    """Zoom around selected roll dates (largest adjustment ratios)."""
    for commodity in COMMODITIES:
        print(f"  Plotting roll zoom panels for {commodity}...")
        if commodity not in report or not report[commodity].get("rolls"):
            print(f"    No roll info in report for {commodity}, skipping")
            continue

        rolls = report[commodity]["rolls"]
        # Sort by |log_ratio| descending and pick top n_zooms
        rolls_sorted = sorted(rolls, key=lambda r: abs(r["log_ratio"]), reverse=True)
        selected = rolls_sorted[:n_zooms]

        if len(selected) == 0:
            continue

        raw = raw_data[commodity]
        adj = adj_data[commodity]

        n_panels = len(selected)
        fig, axes = plt.subplots(n_panels, 1, figsize=(14, 4 * n_panels))
        if n_panels == 1:
            axes = [axes]

        for i, roll in enumerate(selected):
            ax = axes[i]
            roll_ts = pd.Timestamp(roll["timestamp"])
            # Window: +/- 5 days
            t_start = roll_ts - pd.Timedelta(days=5)
            t_end = roll_ts + pd.Timedelta(days=5)

            raw_window = raw[(raw["ts_event"] >= t_start) & (raw["ts_event"] <= t_end)]
            adj_window = adj[(adj["ts_event"] >= t_start) & (adj["ts_event"] <= t_end)]

            # Downsample to 15-min for clarity
            if len(raw_window) > 0:
                raw_15m = raw_window.set_index("ts_event")["close"].resample("15min").last().dropna()
                ax.plot(raw_15m.index, raw_15m.values, color="red", linewidth=1.0,
                        alpha=0.8, label="Raw")
            if len(adj_window) > 0:
                adj_15m = adj_window.set_index("ts_event")["close"].resample("15min").last().dropna()
                ax.plot(adj_15m.index, adj_15m.values, color="blue", linewidth=1.0,
                        alpha=0.8, label="Adjusted")

            ax.axvline(roll_ts, color="black", linestyle="--", linewidth=1.5,
                       label=f"Roll (ratio={roll['ratio']:.4f})")
            ax.set_ylabel("Close price")
            ax.set_title(f"Roll #{i+1}: {str(roll_ts)[:19]}  "
                         f"id {roll['old_instrument_id']}->{roll['new_instrument_id']}  "
                         f"ratio={roll['ratio']:.6f}  cum_factor={roll['cumulative_factor']:.6f}")
            ax.legend(loc="upper left", fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

        fig.suptitle(f"{commodity} -- Roll Zoom (top {n_panels} by |log_ratio|)",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(out_dir, f"{commodity}_roll_zoom.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved {path}")


# ---------------------------------------------------------------------------
# Plot 4: Cumulative adjustment factor time series
# ---------------------------------------------------------------------------
def plot_cumulative_adjustment(
    raw_data: dict[str, pd.DataFrame],
    report: dict,
    out_dir: str,
):
    """Cumulative adjustment ratio time series for both commodities."""
    print("  Plotting cumulative adjustment factor time series...")

    fig, axes = plt.subplots(len(COMMODITIES), 1, figsize=(16, 5 * len(COMMODITIES)),
                             sharex=True)
    if len(COMMODITIES) == 1:
        axes = [axes]

    for ax_idx, commodity in enumerate(COMMODITIES):
        ax = axes[ax_idx]
        if commodity not in report or not report[commodity].get("rolls"):
            ax.text(0.5, 0.5, f"No roll data for {commodity}", transform=ax.transAxes,
                    ha="center")
            continue

        raw = raw_data[commodity]
        rolls = report[commodity]["rolls"]
        n_rows = len(raw)

        # Build factor time series (same logic as backward_ratio_adjust.py)
        roll_indices = [r["roll_index"] for r in rolls]
        cum_factors_list = [r["cumulative_factor"] for r in rolls]
        # Add factor=1.0 for the last segment
        boundaries = [0] + roll_indices + [n_rows]
        factors_per_segment = cum_factors_list + [1.0]

        factor_ts = np.ones(n_rows)
        for seg_idx in range(len(boundaries) - 1):
            start = boundaries[seg_idx]
            end = boundaries[seg_idx + 1]
            factor_ts[start:end] = factors_per_segment[seg_idx]

        # Downsample to daily for plotting
        ts_series = raw["ts_event"]
        factor_df = pd.DataFrame({"ts": ts_series, "factor": factor_ts})
        factor_daily = factor_df.set_index("ts")["factor"].resample("1D").last().dropna()

        ax.plot(factor_daily.index, factor_daily.values, color="darkgreen", linewidth=1.0)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_ylabel("Cumulative adjustment factor")
        ax.set_title(f"{commodity} -- Cumulative Backward Ratio Adjustment Factor "
                     f"({len(rolls)} rolls)")
        ax.grid(True, alpha=0.3)

        # Annotate range
        fmin, fmax = factor_daily.min(), factor_daily.max()
        ax.annotate(f"Range: [{fmin:.4f}, {fmax:.4f}]",
                    xy=(0.02, 0.95), xycoords="axes fraction",
                    fontsize=10, verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle("Cumulative Backward Ratio Adjustment Factors",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "cumulative_adjustment.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path}")


# ---------------------------------------------------------------------------
# Plot 5: Spread comparison (raw vs adjusted)
# ---------------------------------------------------------------------------
def plot_spread_comparison(
    raw_data: dict[str, pd.DataFrame],
    adj_data: dict[str, pd.DataFrame],
    out_dir: str,
):
    """Z_raw vs Z_adjusted spread comparison, full series."""
    print("  Plotting spread comparison...")

    # Build daily close for both
    def daily_close(df):
        return df.set_index("ts_event")["close"].resample("1D").last().dropna()

    raw_ho = daily_close(raw_data["HO"])
    raw_rb = daily_close(raw_data["RB"])
    adj_ho = daily_close(adj_data["HO"])
    adj_rb = daily_close(adj_data["RB"])

    # Align
    raw_idx = raw_ho.index.intersection(raw_rb.index)
    adj_idx = adj_ho.index.intersection(adj_rb.index)

    # OLS beta from adjusted series
    log_adj_ho = np.log(adj_ho.loc[adj_idx].values)
    log_adj_rb = np.log(adj_rb.loc[adj_idx].values)
    beta = np.polyfit(log_adj_rb, log_adj_ho, 1)[0]

    z_raw = np.log(raw_ho.loc[raw_idx].values) - beta * np.log(raw_rb.loc[raw_idx].values)
    z_adj = np.log(adj_ho.loc[adj_idx].values) - beta * np.log(adj_rb.loc[adj_idx].values)

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    ax = axes[0]
    ax.plot(raw_idx, z_raw, color="red", linewidth=0.5, alpha=0.8)
    ax.set_ylabel("Z (spread)")
    ax.set_title(f"Raw Spread: Z = log(HO) - {beta:.3f}*log(RB)")
    ax.grid(True, alpha=0.3)
    # Annotate stats
    ax.annotate(f"std={np.nanstd(z_raw):.4f}, range=[{np.nanmin(z_raw):.3f}, {np.nanmax(z_raw):.3f}]",
                xy=(0.02, 0.95), xycoords="axes fraction", fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    ax = axes[1]
    ax.plot(adj_idx, z_adj, color="blue", linewidth=0.5, alpha=0.8)
    ax.set_ylabel("Z (spread)")
    ax.set_title(f"Adjusted Spread: Z = log(HO) - {beta:.3f}*log(RB)")
    ax.grid(True, alpha=0.3)
    ax.annotate(f"std={np.nanstd(z_adj):.4f}, range=[{np.nanmin(z_adj):.3f}, {np.nanmax(z_adj):.3f}]",
                xy=(0.02, 0.95), xycoords="axes fraction", fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle(f"Spread Comparison: Raw vs Backward-Ratio-Adjusted (beta={beta:.3f})",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "spread_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path}")

    return {
        "beta_ols": float(beta),
        "z_raw_std": float(np.nanstd(z_raw)),
        "z_adj_std": float(np.nanstd(z_adj)),
        "z_raw_range": [float(np.nanmin(z_raw)), float(np.nanmax(z_raw))],
        "z_adj_range": [float(np.nanmin(z_adj)), float(np.nanmax(z_adj))],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Verification plots for backward ratio adjustment"
    )
    parser.add_argument(
        "--raw-dir",
        default="data/historical/raw",
        help="Directory containing raw *_1m.csv files (default: data/historical/raw)",
    )
    parser.add_argument(
        "--adj-dir",
        default="data/historical_adjusted",
        help="Directory containing adjusted data (default: data/historical_adjusted)",
    )
    parser.add_argument(
        "--out-dir",
        default="data/historical_adjusted/verification",
        help="Output directory for plots (default: data/historical_adjusted/verification)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- Load adjustment report ---
    report = load_adjustment_report(args.adj_dir)
    if not report:
        print("WARNING: No adjustment_report.json found. Roll zoom and "
              "cumulative plots will be limited.", file=sys.stderr)

    # --- Load raw and adjusted data ---
    raw_data = {}
    adj_data = {}
    roll_dates = {}

    for commodity in COMMODITIES:
        print(f"\nLoading {commodity}...")
        raw_path = os.path.join(args.raw_dir, f"{commodity}_1m.csv")
        adj_path = os.path.join(args.adj_dir, "raw", f"{commodity}_1m.csv")

        if not os.path.exists(raw_path):
            print(f"  ERROR: Raw file not found: {raw_path}", file=sys.stderr)
            sys.exit(1)
        if not os.path.exists(adj_path):
            print(f"  ERROR: Adjusted file not found: {adj_path}", file=sys.stderr)
            sys.exit(1)

        raw_data[commodity] = load_1min(raw_path)
        adj_data[commodity] = load_1min(adj_path)
        roll_dates[commodity] = detect_roll_dates(raw_data[commodity])

        print(f"  Raw:      {len(raw_data[commodity]):,} rows")
        print(f"  Adjusted: {len(adj_data[commodity]):,} rows")
        print(f"  Rolls:    {len(roll_dates[commodity])}")

    # --- Generate plots ---
    print(f"\n{'='*60}")
    print("Generating verification plots...")
    print(f"{'='*60}")

    # Plot 1: Price overlay
    plot_price_overlay(raw_data, adj_data, roll_dates, args.out_dir)

    # Plot 2: Roll-day |dZ| histogram
    dz_stats = plot_roll_day_dz_histogram(raw_data, adj_data, roll_dates, args.out_dir)

    # Plot 3: Roll zoom panels
    if report:
        plot_roll_zooms(raw_data, adj_data, report, args.out_dir, n_zooms=4)
    else:
        print("  Skipping roll zoom (no adjustment report)")

    # Plot 4: Cumulative adjustment factor
    if report:
        plot_cumulative_adjustment(raw_data, report, args.out_dir)
    else:
        print("  Skipping cumulative adjustment plot (no adjustment report)")

    # Plot 5: Spread comparison
    spread_stats = plot_spread_comparison(raw_data, adj_data, args.out_dir)

    # --- Verification summary ---
    summary = {"commodities": {}}
    for commodity in COMMODITIES:
        c_summary = {
            "n_rolls": len(roll_dates[commodity]),
            "n_rows_raw": len(raw_data[commodity]),
            "n_rows_adjusted": len(adj_data[commodity]),
        }
        if commodity in report and report[commodity].get("rolls"):
            rolls = report[commodity]["rolls"]
            ratios = [r["ratio"] for r in rolls]
            log_ratios = [r["log_ratio"] for r in rolls]
            c_summary["max_ratio"] = float(max(ratios))
            c_summary["min_ratio"] = float(min(ratios))
            c_summary["mean_abs_log_ratio"] = float(np.mean(np.abs(log_ratios)))
            c_summary["cumulative_factor_oldest"] = report[commodity].get(
                "cumulative_factor_oldest", None)
        summary["commodities"][commodity] = c_summary

    if dz_stats:
        summary["roll_day_dz"] = dz_stats
    if spread_stats:
        summary["spread_comparison"] = spread_stats

    # Max daily jump reduction
    if dz_stats and "mean_dz_raw_roll" in dz_stats and "mean_dz_adj_roll" in dz_stats:
        summary["max_daily_jump_reduction"] = {
            "mean_raw": dz_stats["mean_dz_raw_roll"],
            "mean_adjusted": dz_stats["mean_dz_adj_roll"],
            "reduction_pct": dz_stats["reduction_pct"],
        }

    summary_path = os.path.join(args.out_dir, "verification_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"Verification complete. Summary saved to {summary_path}")
    print(f"Plots saved to {args.out_dir}/")
    print(f"{'='*60}")

    # Print key stats
    for commodity, cs in summary.get("commodities", {}).items():
        print(f"\n  {commodity}: {cs['n_rolls']} rolls")
        if "max_ratio" in cs:
            print(f"    max_ratio={cs['max_ratio']:.6f}, "
                  f"min_ratio={cs['min_ratio']:.6f}, "
                  f"mean_|log_ratio|={cs['mean_abs_log_ratio']:.6f}")
    if "roll_day_dz" in summary:
        dz = summary["roll_day_dz"]
        print(f"\n  Roll-day |dZ|: raw={dz['mean_dz_raw_roll']:.6f}, "
              f"adj={dz['mean_dz_adj_roll']:.6f}, "
              f"reduction={dz['reduction_pct']:.1f}%")


if __name__ == "__main__":
    main()
