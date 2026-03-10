#!/usr/bin/env python3
"""
Seasonal decomposition + extended cointegration for adjusted petroleum data.

Steps:
  1. Load adjusted hourly data -> compute spread Z_adj with rolling Kalman beta
  2. Fit Fourier seasonal (2 and 3 harmonics)
  3. Compute Z_deseas = Z_adj - seasonal
  4. Run full cointegration battery on 3 variants x 3 periods
  5. Output comparison table + JSON

Usage:
    python scripts/petroleum_seasonal_cointegration.py \
        --data-dir data/historical_adjusted \
        --results-dir results/historical_adjusted \
        --out-dir results/historical_adjusted/petroleum
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from historical_bias_corrections import kalman_hedge_ratio
from fourier_seasonal import deseasonalize
from cointegration_battery import full_battery

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CT = "America/Chicago"
NYMEX_DAY_HOURS = list(range(8, 15))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_hourly_data(data_dir: str) -> pd.DataFrame:
    """Load adjusted hourly CSV and add CT time columns."""
    hourly_path = os.path.join(data_dir, "petroleum", "hourly.csv")
    df = pd.read_csv(hourly_path)
    df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
    df["hour_ct"] = df["hour_bin"].dt.tz_convert(CT)
    df["date"] = df["hour_ct"].dt.date
    df["hour"] = df["hour_ct"].dt.hour
    df["is_day"] = df["hour"].isin(NYMEX_DAY_HOURS)
    return df


def _extract_day_session(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to NYMEX day-session bars only."""
    return df.loc[df["is_day"]].copy()


def _daily_close(day_df: pd.DataFrame) -> pd.DataFrame:
    """Subsample to daily: last bar per date."""
    daily = day_df.groupby("date").last().reset_index()
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


def _make_json_serializable(obj):
    """Recursively convert numpy types to Python natives for JSON."""
    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 8)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is np.nan or (isinstance(obj, float) and np.isnan(obj)):
        return None
    return obj


def _format_battery_row(label: str, battery: dict) -> dict:
    """Extract a compact summary row from a full_battery result."""
    row = {"variant": label}

    # ADF
    adf = battery.get("adf", {})
    row["adf_stat"] = adf.get("stat")
    row["adf_p"] = adf.get("p_value")
    row["adf_reject"] = adf.get("reject_5pct")

    # KPSS
    kpss = battery.get("kpss", {})
    row["kpss_stat"] = kpss.get("stat")
    row["kpss_p"] = kpss.get("p_value")
    row["kpss_reject"] = kpss.get("reject_5pct")

    # KSS
    kss = battery.get("kss", {})
    row["kss_stat"] = kss.get("t_stat")
    row["kss_reject"] = kss.get("reject_5pct")

    # Engle-Granger
    eg = battery.get("engle_granger", {})
    row["eg_stat"] = eg.get("stat")
    row["eg_p"] = eg.get("p_value")
    row["eg_reject"] = eg.get("reject_5pct")

    # Johansen
    joh = battery.get("johansen", {})
    row["joh_n_coint"] = joh.get("n_cointegrating")

    # Phillips-Ouliaris
    po = battery.get("phillips_ouliaris", {})
    row["po_stat"] = po.get("stat")
    row["po_reject"] = po.get("reject_5pct")

    # FCVAR
    fcvar = battery.get("fcvar", {})
    row["fcvar_d"] = fcvar.get("d_hat")
    row["fcvar_H"] = fcvar.get("H_implied")
    row["fcvar_frac_coint"] = fcvar.get("is_fractionally_cointegrated")

    # Terasvirta
    ter = battery.get("terasvirta", {})
    row["terasvirta_F"] = ter.get("F_stat")
    row["terasvirta_p"] = ter.get("p_value")
    row["terasvirta_rec"] = ter.get("recommendation")

    # Rolling ADF
    row["rolling_adf_5pct"] = battery.get("rolling_adf_fraction_5pct")
    row["rolling_adf_10pct"] = battery.get("rolling_adf_fraction_10pct")

    return row


def _build_markdown_table(rows: list[dict]) -> str:
    """Build a markdown comparison table from summary rows."""
    if not rows:
        return "(no results)\n"

    # Columns to show
    cols = [
        ("variant", "Variant", ""),
        ("adf_stat", "ADF stat", ".3f"),
        ("adf_p", "ADF p", ".4f"),
        ("kpss_stat", "KPSS stat", ".3f"),
        ("kss_stat", "KSS stat", ".3f"),
        ("kss_reject", "KSS rej.", ""),
        ("eg_stat", "EG stat", ".3f"),
        ("eg_p", "EG p", ".4f"),
        ("joh_n_coint", "Joh. r", ""),
        ("po_stat", "PO stat", ".3f"),
        ("po_reject", "PO rej.", ""),
        ("fcvar_d", "d_GPH", ".3f"),
        ("fcvar_H", "H_GPH", ".3f"),
        ("terasvirta_rec", "Terasvirta", ""),
        ("rolling_adf_5pct", "Roll ADF%", ".1%"),
    ]

    def _fmt(val, fmt_spec):
        if val is None:
            return "--"
        if fmt_spec == "":
            return str(val)
        try:
            return format(val, fmt_spec)
        except (ValueError, TypeError):
            return str(val)

    # Header
    header = "| " + " | ".join(c[1] for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]

    for row in rows:
        vals = "| " + " | ".join(_fmt(row.get(c[0]), c[2]) for c in cols) + " |"
        lines.append(vals)

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def run_analysis(
    data_dir: str,
    results_dir: str,
    out_dir: str,
    split_date: str = "2022-01-01",
) -> dict:
    """Run seasonal decomposition + cointegration battery.

    Parameters
    ----------
    data_dir : directory containing petroleum/hourly.csv
    results_dir : base results directory (unused currently, kept for consistency)
    out_dir : output directory for JSON + markdown
    split_date : IS/OOS cutoff date string (YYYY-MM-DD)

    Returns
    -------
    dict with all battery results keyed by (variant, period).
    """
    print("  Loading adjusted hourly data...")
    df = _load_hourly_data(data_dir)
    day_df = _extract_day_session(df)
    print(f"    {len(day_df)} day-session bars, "
          f"{day_df['date'].nunique()} unique dates")

    # --- Kalman hedge ratio on hourly data ---
    print("  Computing Kalman hedge ratio on hourly bars...")
    lp1_hourly = np.log(day_df["close_HO"].values.astype(np.float64))
    lp2_hourly = np.log(day_df["close_RB"].values.astype(np.float64))
    beta_hourly, _ = kalman_hedge_ratio(lp1_hourly, lp2_hourly)

    # Spread Z_adj on hourly data
    Z_adj_hourly = lp1_hourly - beta_hourly * lp2_hourly

    # --- Daily close for cointegration tests ---
    daily = _daily_close(day_df)
    dates_daily = pd.to_datetime(daily["date"].astype(str))
    n_daily = len(daily)
    print(f"    {n_daily} daily close observations")

    # Log-prices and Kalman beta at daily close
    lp1_daily = np.log(daily["close_HO"].values.astype(np.float64))
    lp2_daily = np.log(daily["close_RB"].values.astype(np.float64))
    beta_daily, _ = kalman_hedge_ratio(lp1_daily, lp2_daily)

    Z_adj_daily = lp1_daily - beta_daily * lp2_daily

    # --- Fourier seasonal decomposition on daily spread ---
    print("  Fitting Fourier seasonal (2 and 3 harmonics) on daily spread...")
    deseas_results = deseasonalize(Z_adj_daily, dates_daily, n_harmonics_list=[2, 3])

    Z_deseas_2h = deseas_results[2]["spread_deseas"]
    Z_deseas_3h = deseas_results[3]["spread_deseas"]

    r2_2h = deseas_results[2]["fit_result"].get("r_squared", None)
    r2_3h = deseas_results[3]["fit_result"].get("r_squared", None)
    print(f"    2-harmonic R^2: {r2_2h:.4f}" if r2_2h is not None else "    2-harmonic: failed")
    print(f"    3-harmonic R^2: {r2_3h:.4f}" if r2_3h is not None else "    3-harmonic: failed")

    # --- Define periods ---
    split_dt = pd.Timestamp(split_date)
    is_mask = dates_daily < split_dt
    oos_mask = dates_daily >= split_dt

    periods = {
        "full": np.ones(n_daily, dtype=bool),
        "IS": is_mask.values,
        "OOS": oos_mask.values,
    }

    # --- Define variants ---
    variants = {
        "Z_adj": Z_adj_daily,
    }
    if Z_deseas_2h is not None:
        variants["Z_deseas_2h"] = Z_deseas_2h
    if Z_deseas_3h is not None:
        variants["Z_deseas_3h"] = Z_deseas_3h

    # --- Run batteries ---
    all_results = {}
    summary_rows = []

    for period_name, mask in periods.items():
        idx = np.where(mask)[0]
        n_period = len(idx)
        if n_period < 50:
            print(f"  Skipping period {period_name}: only {n_period} obs")
            continue

        lp1_p = lp1_daily[idx]
        lp2_p = lp2_daily[idx]

        print(f"\n  --- Period: {period_name} ({n_period} obs) ---")

        for var_name, z_full in variants.items():
            z_p = z_full[idx]
            label = f"{var_name} / {period_name}"
            print(f"    Running battery: {label}")

            try:
                battery = full_battery(lp1_p, lp2_p, z_p, z_daily=z_p)
            except Exception as e:
                print(f"      ERROR: {e}")
                battery = {"error": str(e)}

            key = f"{var_name}__{period_name}"
            all_results[key] = battery
            summary_rows.append(_format_battery_row(label, battery))

    # --- Seasonal fit metadata ---
    seasonal_meta = {
        "2_harmonics": {
            "r_squared": round(r2_2h, 6) if r2_2h is not None else None,
            "coefficients": deseas_results[2]["fit_result"].get("coefficients", np.array([])).tolist()
                if deseas_results[2]["fit_result"].get("coefficients") is not None else None,
        },
        "3_harmonics": {
            "r_squared": round(r2_3h, 6) if r2_3h is not None else None,
            "coefficients": deseas_results[3]["fit_result"].get("coefficients", np.array([])).tolist()
                if deseas_results[3]["fit_result"].get("coefficients") is not None else None,
        },
    }

    # --- Save outputs ---
    os.makedirs(out_dir, exist_ok=True)

    # JSON
    output = {
        "metadata": {
            "data_dir": data_dir,
            "split_date": split_date,
            "n_daily": n_daily,
            "n_IS": int(is_mask.sum()),
            "n_OOS": int(oos_mask.sum()),
            "date_range": [str(dates_daily.iloc[0].date()), str(dates_daily.iloc[-1].date())],
        },
        "seasonal_fit": seasonal_meta,
        "batteries": _make_json_serializable(all_results),
    }

    json_path = os.path.join(out_dir, "seasonal_cointegration.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved {json_path}")

    # Markdown
    md_lines = [
        "# Seasonal Cointegration Analysis — Adjusted Petroleum Data\n",
        f"Split date: {split_date}  |  "
        f"IS: {int(is_mask.sum())} obs  |  OOS: {int(oos_mask.sum())} obs  |  "
        f"Full: {n_daily} obs\n",
        f"Fourier seasonal R^2:  2-harmonic = {r2_2h:.4f}  |  3-harmonic = {r2_3h:.4f}\n"
        if r2_2h is not None and r2_3h is not None else "",
        "## Comparison Table\n",
        _build_markdown_table(summary_rows),
        "\n## Interpretation\n",
        "- **ADF/KPSS**: stationarity of spread. ADF reject + KPSS non-reject = stationary.\n",
        "- **KSS**: nonlinear (ESTAR) unit root test. Rejection supports mean-reversion.\n",
        "- **EG/PO/Johansen**: cointegration tests on log-price levels.\n",
        "- **d_GPH / H_GPH**: fractional integration parameter; 0 < d < 0.5 = fractional cointegration.\n",
        "- **Terasvirta**: ESTAR vs LSTAR vs linear.\n",
        "- **Roll ADF%**: fraction of 252-day rolling windows rejecting unit root at 5%.\n",
    ]
    md_path = os.path.join(out_dir, "seasonal_cointegration_summary.md")
    with open(md_path, "w") as f:
        f.writelines(md_lines)
    print(f"  Saved {md_path}")

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Seasonal decomposition + cointegration battery (adjusted petroleum)"
    )
    parser.add_argument("--data-dir", default="data/historical_adjusted")
    parser.add_argument("--results-dir", default="results/historical_adjusted")
    parser.add_argument("--out-dir", default="results/historical_adjusted/petroleum")
    parser.add_argument("--split-date", default="2022-01-01",
                        help="IS/OOS split date (YYYY-MM-DD)")
    args = parser.parse_args()

    print("=" * 60)
    print("Seasonal Decomposition + Extended Cointegration")
    print("=" * 60)
    t0 = time.perf_counter()

    run_analysis(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        split_date=args.split_date,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n  Analysis completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
