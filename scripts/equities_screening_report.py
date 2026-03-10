#!/usr/bin/env python3
"""
Generate equity pair screening report with PDF output.

Aggregates all screening results, transaction costs, and Databento costs
into a comprehensive report for pair selection.

Usage:
    python scripts/equities_screening_report.py \
        --results-dir results/equities \
        --out-dir results/equities
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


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

# Composite score weights
WEIGHTS = {
    "coint_strength": 0.25,     # ADF p-value (lower = better)
    "beta_stability": 0.15,     # 1/CV of rolling beta (higher = better)
    "halflife": 0.15,           # optimal range 10-60 days
    "hurst_distance": 0.15,     # prefer H < 0.5
    "rolling_adf_frac": 0.15,   # fraction of windows rejecting ADF
    "vol_clustering": 0.05,     # autocorrelation of squared returns
    "transaction_cost": 0.10,   # prefer lower c
}

PETROLEUM_C = 0.00015


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_json(path: str) -> dict | None:
    """Load JSON file, return None if missing."""
    if not os.path.exists(path):
        print(f"  WARNING: Missing {path}")
        return None
    with open(path) as f:
        return json.load(f)


def load_all_data(results_dir: str) -> dict:
    """Load all screening results, transaction costs, and Databento costs."""
    data = {"screening": {}, "transaction_costs": None, "databento_costs": None}

    # Per-pair screening results
    for pair_name in PAIRS:
        path = os.path.join(results_dir, pair_name, "screening_results.json")
        result = _load_json(path)
        if result is not None:
            data["screening"][pair_name] = result

    # Transaction costs
    data["transaction_costs"] = _load_json(
        os.path.join(results_dir, "transaction_cost_analysis.json")
    )

    # Databento costs
    data["databento_costs"] = _load_json(
        os.path.join(results_dir, "databento_cost_breakdown.json")
    )

    return data


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------
def _score_coint(p_value: float | None) -> float:
    """Score cointegration strength: lower p-value = higher score."""
    if p_value is None:
        return 0.0
    # Map [0, 0.10] -> [1, 0], clamp outside
    return max(0.0, min(1.0, 1.0 - p_value / 0.10))


def _score_beta_stability(cv: float | None) -> float:
    """Score beta stability: lower CV = higher score."""
    if cv is None or cv <= 0:
        return 0.0
    # 1/cv normalized: CV=0.05 -> score=1, CV=0.5 -> score=0.1
    raw = 1.0 / cv
    return min(1.0, raw / 20.0)  # normalize so CV=0.05 gives 1.0


def _score_halflife(hl: float | None) -> float:
    """Score halflife: optimal range 10-60 days."""
    if hl is None or hl <= 0:
        return 0.0
    # Triangular scoring: peak at 30, decay toward 0 and 120
    if hl < 10:
        return max(0.0, hl / 10.0)
    elif hl <= 30:
        return 0.5 + 0.5 * (hl - 10) / 20.0
    elif hl <= 60:
        return 1.0 - 0.5 * (hl - 30) / 30.0
    elif hl <= 120:
        return 0.5 * (1.0 - (hl - 60) / 60.0)
    else:
        return 0.0


def _score_hurst(H: float | None) -> float:
    """Score Hurst distance from 0.5: prefer H < 0.5 (anti-persistent)."""
    if H is None:
        return 0.0
    # Score = 1 - 2*|H - 0.5|, bonus for H < 0.5
    dist = abs(H - 0.5)
    base = max(0.0, 1.0 - 2.0 * dist)
    if H < 0.5:
        base = min(1.0, base + 0.2)  # bonus for anti-persistence
    return base


def _score_rolling_adf(frac: float | None) -> float:
    """Score rolling ADF rejection fraction (higher = better)."""
    if frac is None:
        return 0.0
    return min(1.0, frac)


def _score_vol_clustering(ac1: float | None) -> float:
    """Score vol clustering: higher AC1 of sq returns = more ARCH effects = higher score."""
    if ac1 is None:
        return 0.0
    return min(1.0, max(0.0, ac1))


def _score_transaction_cost(c: float | None) -> float:
    """Score transaction cost: lower = better. Normalized relative to petroleum."""
    if c is None:
        return 0.0
    ratio = c / PETROLEUM_C
    # ratio=1 -> score=1, ratio=10 -> score=0.1
    return min(1.0, max(0.0, 1.0 / ratio))


def compute_composite_scores(data: dict) -> pd.DataFrame:
    """Compute composite ranking scores for all pairs."""
    rows = []

    for pair_name in PAIRS:
        scr = data["screening"].get(pair_name, {})
        tc = data["transaction_costs"]

        # Extract raw metrics
        coint = scr.get("coint_full", {})
        eg = coint.get("engle_granger", {})
        p_val = eg.get("p_value") if isinstance(eg, dict) else None

        hr = scr.get("hedge_ratio", {})
        beta_cv = hr.get("rolling_cv") if isinstance(hr, dict) else None

        mr = scr.get("mean_reversion", {})
        halflife = mr.get("halflife_days") if isinstance(mr, dict) else None

        # H from screening (use GPH/FCVAR d_hat + 0.5 as proxy)
        fcvar = coint.get("fcvar", {})
        H_implied = fcvar.get("H_implied") if isinstance(fcvar, dict) else None

        radf_frac = coint.get("rolling_adf_fraction_5pct")

        vol = scr.get("volatility", {})
        vol_ac1 = vol.get("vol_clustering_ac1_sq") if isinstance(vol, dict) else None

        c_val = None
        if tc and pair_name in tc:
            c_val = tc[pair_name].get("c_per_trade")

        # Compute sub-scores
        scores = {
            "coint_strength": _score_coint(p_val),
            "beta_stability": _score_beta_stability(beta_cv),
            "halflife": _score_halflife(halflife),
            "hurst_distance": _score_hurst(H_implied),
            "rolling_adf_frac": _score_rolling_adf(radf_frac),
            "vol_clustering": _score_vol_clustering(vol_ac1),
            "transaction_cost": _score_transaction_cost(c_val),
        }

        composite = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)

        rows.append({
            "Pair": pair_name,
            "Coint p": p_val,
            "Beta CV": beta_cv,
            "Halflife": halflife,
            "H (GPH)": H_implied,
            "ADF%": radf_frac,
            "Vol AC1": vol_ac1,
            "c": c_val,
            "Score": round(composite, 3),
            **{f"s_{k}": round(v, 3) for k, v in scores.items()},
        })

    df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# PDF Generation
# ---------------------------------------------------------------------------
def _fig_suptitle(fig, title: str):
    """Add a consistent suptitle to a figure."""
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)


def _page_ranking_table(pdf: PdfPages, ranking: pd.DataFrame, data: dict):
    """Page 1: Ranking table."""
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    _fig_suptitle(fig, "Equity Pair Screening: Composite Ranking")

    # Format table data
    display_cols = ["Pair", "Coint p", "Beta CV", "Halflife", "H (GPH)",
                    "ADF%", "Vol AC1", "c", "Score"]
    table_data = []
    for _, row in ranking.iterrows():
        formatted = []
        for col in display_cols:
            val = row[col]
            if val is None:
                formatted.append("N/A")
            elif col == "Coint p":
                formatted.append(f"{val:.4f}")
            elif col == "Beta CV":
                formatted.append(f"{val:.3f}")
            elif col == "Halflife":
                formatted.append(f"{val:.1f}")
            elif col == "H (GPH)":
                formatted.append(f"{val:.3f}")
            elif col == "ADF%":
                formatted.append(f"{val:.1%}")
            elif col == "Vol AC1":
                formatted.append(f"{val:.3f}")
            elif col == "c":
                formatted.append(f"{val:.6f}")
            elif col == "Score":
                formatted.append(f"{val:.3f}")
            else:
                formatted.append(str(val))
        table_data.append(formatted)

    table = ax.table(
        cellText=table_data,
        colLabels=display_cols,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    # Color header
    for j in range(len(display_cols)):
        table[0, j].set_facecolor("#4472C4")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Color rows by rank
    colors = ["#E2EFDA", "#F2F2F2"]
    for i in range(len(table_data)):
        for j in range(len(display_cols)):
            table[i + 1, j].set_facecolor(colors[i % 2])

    # Add weight explanation
    weight_text = "Weights: " + ", ".join(
        f"{k}={v:.0%}" for k, v in WEIGHTS.items()
    )
    ax.text(0.5, 0.08, weight_text, transform=ax.transAxes,
            ha="center", fontsize=8, style="italic")

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def _page_pair_summary(pdf: PdfPages, pair_name: str, scr: dict,
                        data_dir: str | None):
    """Per-pair one-page summary with 2x2 subplot grid."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    _fig_suptitle(fig, f"Pair Summary: {pair_name}")

    tickers = PAIRS.get(pair_name, (pair_name.split("_")[0], pair_name.split("_")[1]))

    # Try to load raw data for plotting
    spread = None
    dates = None
    if data_dir:
        csv_path = os.path.join(data_dir, pair_name, "daily.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
            lp1 = np.log(df["close_a"].values)
            lp2 = np.log(df["close_b"].values)
            n = len(lp1)
            X = np.column_stack([np.ones(n), lp2])
            coefs, _, _, _ = np.linalg.lstsq(X, lp1, rcond=None)
            spread = lp1 - X @ coefs
            dates = df.index

    # ----- Top-left: Spread time series -----
    ax = axes[0, 0]
    if spread is not None and dates is not None:
        ax.plot(dates, spread, linewidth=0.6, color="steelblue")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        # IS/OOS split
        is_end = scr.get("is_end", "2017-12-31")
        ax.axvline(pd.Timestamp(is_end), color="red", linewidth=1.0,
                   linestyle="--", label=f"IS/OOS split ({is_end})")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_title("Spread (log-price residual)", fontsize=10)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Spread", fontsize=10)
    ax.grid(True, alpha=0.3)

    # ----- Top-right: Beta evolution -----
    ax = axes[0, 1]
    if spread is not None and dates is not None:
        lp1_arr = np.log(pd.read_csv(
            os.path.join(data_dir, pair_name, "daily.csv"),
            parse_dates=["date"], index_col="date"
        )["close_a"].values)
        lp2_arr = np.log(pd.read_csv(
            os.path.join(data_dir, pair_name, "daily.csv"),
            parse_dates=["date"], index_col="date"
        )["close_b"].values)

        # Rolling OLS (60-day)
        window = 60
        n = len(lp1_arr)
        betas_rolling = np.full(n, np.nan)
        for i in range(window, n):
            y = lp1_arr[i - window : i]
            x = lp2_arr[i - window : i]
            Xm = np.column_stack([np.ones(window), x])
            c, _, _, _ = np.linalg.lstsq(Xm, y, rcond=None)
            betas_rolling[i] = c[1]

        ax.plot(dates, betas_rolling, linewidth=0.7, color="steelblue",
                label="Rolling OLS (60d)", alpha=0.8)

        # Kalman
        beta_k = 0.0
        P = 1.0
        Q = 1e-5
        R = 0.01
        betas_kalman = np.zeros(n)
        for i in range(n):
            beta_pred = beta_k
            P_pred = P + Q
            H_val = lp2_arr[i]
            y_innov = lp1_arr[i] - H_val * beta_pred
            S = H_val * P_pred * H_val + R
            K = P_pred * H_val / S
            beta_k = beta_pred + K * y_innov
            P = (1 - K * H_val) * P_pred
            betas_kalman[i] = beta_k

        ax.plot(dates, betas_kalman, linewidth=0.7, color="orangered",
                label="Kalman", alpha=0.8)
        ax.legend(fontsize=7, loc="best")
        ax.set_title("Hedge ratio (beta) evolution", fontsize=10)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Hedge ratio", fontsize=10)
    ax.grid(True, alpha=0.3)

    # ----- Bottom-left: H estimator comparison -----
    ax = axes[1, 0]
    screening = scr.get("screening", {})
    h_estimates = {}

    # Try to extract H from various sources
    coint = scr.get("coint_full", {})
    fcvar = coint.get("fcvar", {})
    if isinstance(fcvar, dict) and fcvar.get("H_implied") is not None:
        h_estimates["GPH"] = fcvar["H_implied"]

    # If screening has H estimators, extract them
    if isinstance(screening, dict):
        for key in ["H_dfa", "H_rs", "H_variogram", "H_whittle", "H_gph"]:
            if key in screening and screening[key] is not None:
                h_estimates[key.replace("H_", "").upper()] = screening[key]

    if h_estimates:
        names = list(h_estimates.keys())
        vals = list(h_estimates.values())
        colors = ["#4472C4" if v < 0.5 else "#ED7D31" for v in vals]
        bars = ax.bar(names, vals, color=colors)
        ax.axhline(0.5, color="red", linewidth=1.0, linestyle="--", label="H=0.5")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=7)
    else:
        ax.text(0.5, 0.5, "No H estimates available",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Hurst exponent estimates", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    # ----- Bottom-right: Rolling ADF p-values -----
    ax = axes[1, 1]
    if spread is not None and dates is not None:
        from statsmodels.tsa.stattools import adfuller
        window = 252
        n_spread = len(spread)
        if n_spread >= window + 10:
            step = max(1, (n_spread - window) // 200)  # ~200 points for speed
            p_vals = []
            p_dates = []
            for i in range(0, n_spread - window + 1, step):
                chunk = spread[i : i + window]
                if np.any(~np.isfinite(chunk)):
                    continue
                try:
                    result = adfuller(chunk, autolag="AIC")
                    p_vals.append(result[1])
                    p_dates.append(dates[i + window - 1])
                except Exception:
                    continue

            if p_vals:
                ax.plot(p_dates, p_vals, linewidth=0.7, color="steelblue")
                ax.axhline(0.05, color="red", linewidth=1.0, linestyle="--",
                           label="p=0.05")
                ax.axhline(0.10, color="orange", linewidth=0.8, linestyle=":",
                           label="p=0.10")
                ax.set_ylim(0, 1)
                ax.legend(fontsize=7, loc="upper right")
                frac_below = sum(1 for p in p_vals if p < 0.05) / len(p_vals)
                ax.text(0.02, 0.95, f"Reject@5%: {frac_below:.0%}",
                        transform=ax.transAxes, fontsize=8, va="top")
            else:
                ax.text(0.5, 0.5, "Insufficient data",
                        ha="center", va="center", transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, f"Need {window}+ obs",
                    ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Rolling ADF p-values (252-day window)", fontsize=10)
    ax.grid(True, alpha=0.3)

    # ----- Text box with key stats -----
    stats_lines = []
    mr = scr.get("mean_reversion", {})
    hr = scr.get("hedge_ratio", {})
    if isinstance(mr, dict):
        stats_lines.append(f"Halflife: {mr.get('halflife_days', 'N/A')} days")
    if isinstance(hr, dict):
        stats_lines.append(f"Beta OLS: {hr.get('ols_full', 'N/A'):.4f}, "
                          f"CV: {hr.get('rolling_cv', 'N/A')}")
    eg = coint.get("engle_granger", {})
    if isinstance(eg, dict) and eg.get("p_value") is not None:
        stats_lines.append(f"EG coint p: {eg['p_value']:.4f}")

    if stats_lines:
        fig.text(0.5, 0.01, "  |  ".join(stats_lines),
                 ha="center", fontsize=8, style="italic")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def _page_transaction_costs(pdf: PdfPages, tc_data: dict | None):
    """Page 9: Transaction cost analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))
    _fig_suptitle(fig, "Transaction Cost Analysis")

    if tc_data is None:
        for ax in axes:
            ax.text(0.5, 0.5, "No transaction cost data",
                    ha="center", va="center", transform=ax.transAxes)
        pdf.savefig(fig)
        plt.close(fig)
        return

    # Left: Table
    ax = axes[0]
    ax.axis("off")

    table_data = []
    for pair_name in PAIRS:
        if pair_name not in tc_data:
            continue
        r = tc_data[pair_name]
        table_data.append([
            pair_name,
            r.get("pair_type", "?"),
            f"{r.get('c_per_trade', 0):.6f}",
            f"{r.get('c_per_trade_bps', 0):.1f}",
            f"{r.get('holding_cost_annual_pct', 0):.2f}%",
            f"{r.get('ratio_to_petroleum', 0):.1f}x",
        ])

    if table_data:
        col_labels = ["Pair", "Type", "c (per-$)", "c (bps)", "Hold/yr", "vs Petro"]
        table = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.1, 1.6)
        for j in range(len(col_labels)):
            table[0, j].set_facecolor("#4472C4")
            table[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title("Cost Breakdown", fontsize=11, pad=20)

    # Right: Bar chart comparison
    ax = axes[1]
    pair_names = [p for p in PAIRS if p in tc_data]
    c_values = [tc_data[p]["c_per_trade_bps"] for p in pair_names]

    x = np.arange(len(pair_names))
    bars = ax.bar(x, c_values, color="#4472C4", alpha=0.8, label="Equity pairs")
    ax.axhline(PETROLEUM_C * 1e4, color="red", linewidth=2,
               linestyle="--", label=f"Petroleum ({PETROLEUM_C*1e4:.1f} bps)")
    ax.set_xticks(x)
    ax.set_xticklabels(pair_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Transaction cost (bps)")
    ax.set_title("Equity c vs Petroleum c", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


def _page_databento_costs(pdf: PdfPages, db_data: dict | None):
    """Page 10: Databento cost & availability."""
    fig, ax = plt.subplots(figsize=(11, 8.5))
    _fig_suptitle(fig, "Databento Intraday Data: Cost & Availability")
    ax.axis("off")

    if db_data is None:
        ax.text(0.5, 0.5, "No Databento cost data available.\n"
                "Run equities_databento_cost.py first.",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)
        return

    # Build table from per_ticker data
    per_ticker = db_data.get("per_ticker", {})
    datasets = db_data.get("datasets_checked", [])

    table_data = []
    for ticker in db_data.get("tickers", []):
        ticker_info = per_ticker.get(ticker, {})
        row = [ticker]
        for ds in datasets:
            ds_info = ticker_info.get(ds, {})
            if isinstance(ds_info, dict) and "error" not in ds_info:
                for schema in ["ohlcv-1m", "ohlcv-5m"]:
                    entry = ds_info.get(schema, {})
                    cost = entry.get("cost")
                    row.append(f"${cost:.2f}" if cost is not None else "N/A")
            else:
                row.extend(["N/A", "N/A"])
        table_data.append(row)

    # Column headers
    col_labels = ["Ticker"]
    for ds in datasets:
        col_labels.extend([f"{ds}\n1m", f"{ds}\n5m"])

    if table_data:
        table = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1.0, 1.3)
        for j in range(len(col_labels)):
            table[0, j].set_facecolor("#4472C4")
            table[0, j].set_text_props(color="white", fontweight="bold", fontsize=6)

    # Summary text
    summary = db_data.get("summary", {})
    summary_lines = []
    for ds, ds_summary in summary.items():
        if isinstance(ds_summary, dict):
            t1m = ds_summary.get("total_cost_1m", "N/A")
            t5m = ds_summary.get("total_cost_5m", "N/A")
            summary_lines.append(f"{ds}: 1m total=${t1m}, 5m total=${t5m}")
    cheapest = summary.get("cheapest_dataset")
    cheapest_cost = summary.get("cheapest_total")
    if cheapest:
        summary_lines.append(f"Cheapest: {cheapest} (${cheapest_cost})")

    if summary_lines:
        fig.text(0.5, 0.05, "\n".join(summary_lines),
                 ha="center", fontsize=9, style="italic",
                 bbox=dict(boxstyle="round", facecolor="#E2EFDA", alpha=0.8))

    fig.tight_layout(rect=[0, 0.10, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


def _page_recommendation(pdf: PdfPages, ranking: pd.DataFrame, data: dict):
    """Page 11: Recommendation."""
    fig, ax = plt.subplots(figsize=(11, 8.5))
    _fig_suptitle(fig, "Recommendation: Top Pairs for Phase 3")
    ax.axis("off")

    lines = []
    lines.append("COMPOSITE RANKING (top 3):")
    lines.append("-" * 60)

    for i, (_, row) in enumerate(ranking.head(3).iterrows()):
        pair = row["Pair"]
        score = row["Score"]
        lines.append(f"\n  {i+1}. {pair} (score: {score:.3f})")

        # Justification
        reasons = []
        if row.get("Coint p") is not None and row["Coint p"] < 0.05:
            reasons.append(f"cointegrated (p={row['Coint p']:.4f})")
        elif row.get("Coint p") is not None:
            reasons.append(f"weak cointegration (p={row['Coint p']:.4f})")

        if row.get("Halflife") is not None:
            reasons.append(f"halflife={row['Halflife']:.0f}d")

        if row.get("H (GPH)") is not None:
            H = row["H (GPH)"]
            if H < 0.5:
                reasons.append(f"anti-persistent (H={H:.3f})")
            else:
                reasons.append(f"persistent (H={H:.3f})")

        if row.get("Beta CV") is not None:
            reasons.append(f"beta CV={row['Beta CV']:.3f}")

        if row.get("ADF%") is not None:
            reasons.append(f"rolling ADF reject={row['ADF%']:.0%}")

        if row.get("c") is not None:
            reasons.append(f"c={row['c']:.6f} ({row['c']/PETROLEUM_C:.1f}x petroleum)")

        lines.append("     " + ", ".join(reasons))

    # Data scarcity flags
    lines.append("\n\n" + "=" * 60)
    lines.append("DATA SCARCITY FLAGS:")
    lines.append("-" * 60)

    missing_screening = [p for p in PAIRS if p not in data["screening"]]
    if missing_screening:
        lines.append(f"  Missing screening: {', '.join(missing_screening)}")

    if data["transaction_costs"] is None:
        lines.append("  Missing: transaction cost analysis")

    if data["databento_costs"] is None:
        lines.append("  Missing: Databento cost breakdown (intraday data pricing)")
    else:
        db_summary = data["databento_costs"].get("summary", {})
        cheapest = db_summary.get("cheapest_dataset")
        cheapest_cost = db_summary.get("cheapest_total")
        if cheapest:
            lines.append(f"  Databento cheapest: {cheapest} (${cheapest_cost})")

    if not missing_screening and data["transaction_costs"] is not None:
        lines.append("  All data sources available.")

    # Selection criteria note
    lines.append("\n\n" + "=" * 60)
    lines.append("SELECTION CRITERIA:")
    lines.append("-" * 60)
    lines.append("  1. Strong cointegration (EG p < 0.05, ideally across IS/OOS)")
    lines.append("  2. Stable hedge ratio (low CV of rolling beta)")
    lines.append("  3. Reasonable halflife (10-60 trading days)")
    lines.append("  4. Anti-persistent or near-0.5 Hurst exponent")
    lines.append("  5. High fraction of rolling ADF rejections")
    lines.append("  6. Manageable transaction costs relative to spread alpha")

    text = "\n".join(lines)
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            fontsize=10, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#F5F5F5", alpha=0.8))

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def write_markdown_report(ranking: pd.DataFrame, data: dict, out_path: str):
    """Write markdown version of the screening report."""
    lines = []
    lines.append("# Equity Pair Screening Report\n")

    # Ranking table
    lines.append("## Composite Ranking\n")
    lines.append("| Rank | Pair | Coint p | Beta CV | Halflife | H (GPH) | ADF% | c | Score |")
    lines.append("|------|------|---------|---------|----------|---------|------|---|-------|")

    for i, (_, row) in enumerate(ranking.iterrows()):
        def _fmt(val, fmt_str):
            return f"{val:{fmt_str}}" if val is not None else "N/A"

        lines.append(
            f"| {i+1} | {row['Pair']} | "
            f"{_fmt(row.get('Coint p'), '.4f')} | "
            f"{_fmt(row.get('Beta CV'), '.3f')} | "
            f"{_fmt(row.get('Halflife'), '.1f')} | "
            f"{_fmt(row.get('H (GPH)'), '.3f')} | "
            f"{_fmt(row.get('ADF%'), '.1%') if row.get('ADF%') is not None else 'N/A'} | "
            f"{_fmt(row.get('c'), '.6f')} | "
            f"{row['Score']:.3f} |"
        )

    # Transaction costs
    lines.append("\n## Transaction Costs\n")
    tc = data.get("transaction_costs")
    if tc:
        lines.append("| Pair | Type | c (bps) | vs Petroleum |")
        lines.append("|------|------|---------|--------------|")
        for pair_name in PAIRS:
            if pair_name in tc:
                r = tc[pair_name]
                lines.append(
                    f"| {pair_name} | {r.get('pair_type', '?')} | "
                    f"{r.get('c_per_trade_bps', 0):.1f} | "
                    f"{r.get('ratio_to_petroleum', 0):.1f}x |"
                )
    else:
        lines.append("*No transaction cost data available.*\n")

    # Recommendation
    lines.append("\n## Recommendation\n")
    top3 = ranking.head(3)
    for i, (_, row) in enumerate(top3.iterrows()):
        lines.append(f"{i+1}. **{row['Pair']}** (score: {row['Score']:.3f})")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Markdown report: {out_path}")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def generate_report(results_dir: str, out_dir: str, data_dir: str | None = None):
    """Generate full screening report."""
    os.makedirs(out_dir, exist_ok=True)

    print("Loading data ...")
    data = load_all_data(results_dir)

    n_screening = len(data["screening"])
    print(f"  Screening results: {n_screening}/{len(PAIRS)} pairs")
    print(f"  Transaction costs: {'yes' if data['transaction_costs'] else 'no'}")
    print(f"  Databento costs:   {'yes' if data['databento_costs'] else 'no'}")

    if n_screening == 0:
        print("ERROR: No screening results found. Run equities_screening.py first.")
        sys.exit(1)

    # Compute rankings
    print("\nComputing composite scores ...")
    ranking = compute_composite_scores(data)
    print(ranking[["Pair", "Score"]].to_string(index=False))

    # Infer data_dir from results_dir if not provided
    if data_dir is None:
        data_dir = os.path.join(
            os.path.dirname(results_dir.rstrip("/\\")),
            "data", "equities"
        )
        if not os.path.isdir(data_dir):
            data_dir = None

    # Generate PDF
    pdf_path = os.path.join(out_dir, "screening_report.pdf")
    print(f"\nGenerating PDF: {pdf_path}")

    with PdfPages(pdf_path) as pdf:
        # Page 1: Ranking table
        _page_ranking_table(pdf, ranking, data)

        # Pages 2-8: Per-pair summaries
        for pair_name in PAIRS:
            if pair_name in data["screening"]:
                _page_pair_summary(pdf, pair_name, data["screening"][pair_name],
                                   data_dir)

        # Page 9: Transaction costs
        _page_transaction_costs(pdf, data.get("transaction_costs"))

        # Page 10: Databento costs
        _page_databento_costs(pdf, data.get("databento_costs"))

        # Page 11: Recommendation
        _page_recommendation(pdf, ranking, data)

    print(f"PDF saved: {pdf_path}")

    # Markdown report
    md_path = os.path.join(out_dir, "screening_report.md")
    write_markdown_report(ranking, data, md_path)

    return ranking


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate equity pair screening report with PDF output."
    )
    parser.add_argument(
        "--results-dir", default="results/equities",
        help="Directory with screening/cost results (default: results/equities)",
    )
    parser.add_argument(
        "--out-dir", default="results/equities",
        help="Output directory for report (default: results/equities)",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Directory with raw pair CSVs (default: inferred from results-dir)",
    )
    args = parser.parse_args()

    generate_report(args.results_dir, args.out_dir, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
