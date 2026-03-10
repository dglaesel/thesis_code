#!/usr/bin/env python3
"""
Generate PDF report from all completed local results:
  1. Equity transaction cost analysis (7 pairs)
  2. Crypto SOL/ETH screening results
  3. Crypto audit summary
  4. Data download summary
  5. HPC submission checklist

Usage:
    python scripts/local_results_report.py
"""
from __future__ import annotations
import json, os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "results", "local_results_report.pdf")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def page_title(fig, title):
    fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.94, "Local Results Summary — 2026-03-09",
             ha="center", va="top", fontsize=9, color="gray")


# ── Page 1: Transaction Cost Analysis ─────────────────────────────────────────
def page_transaction_costs(pdf):
    tc = load_json(os.path.join(ROOT, "results", "equities", "transaction_cost_analysis.json"))

    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Equity/ETF Transaction Cost Analysis")

    pairs = list(tc.keys())
    c_vals = [tc[p]["c_per_trade_bps"] for p in pairs]
    types = [tc[p]["pair_type"] for p in pairs]
    ratios = [tc[p]["ratio_to_petroleum"] for p in pairs]
    hold = [tc[p]["holding_cost_annual_pct"] for p in pairs]

    # Bar chart
    ax1 = fig.add_axes([0.08, 0.52, 0.55, 0.35])
    colors = ["#2196F3" if t == "ETF" else "#FF9800" for t in types]
    bars = ax1.bar(range(len(pairs)), c_vals, color=colors)
    ax1.axhline(1.5, color="red", linestyle="--", linewidth=1.5, label="Petroleum (1.5 bps)")
    ax1.set_xticks(range(len(pairs)))
    ax1.set_xticklabels(pairs, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("c (bps per trade)")
    ax1.set_title("Per-Trade Cost by Pair", fontsize=10)
    ax1.legend(fontsize=8)
    for i, v in enumerate(c_vals):
        ax1.text(i, v + 0.15, f"{v:.1f}", ha="center", fontsize=7)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#2196F3", label="ETF"),
                       Patch(facecolor="#FF9800", label="Stock")]
    ax1.legend(handles=legend_elements + [plt.Line2D([0],[0], color="red", ls="--", label="Petroleum c")],
               fontsize=7, loc="upper left")

    # Summary table
    ax2 = fig.add_axes([0.68, 0.52, 0.30, 0.35])
    ax2.axis("off")
    ax2.set_title("Summary", fontsize=10, fontweight="bold")
    summary_text = (
        f"Min c:     {min(c_vals):.2f} bps (SPY/IVV)\n"
        f"Max c:     {max(c_vals):.2f} bps (KO/PEP)\n"
        f"Mean c:    {np.mean(c_vals):.2f} bps\n"
        f"Petroleum: 1.50 bps\n\n"
        f"Avg ratio: {np.mean(ratios):.1f}x petroleum\n"
        f"Hold cost: {hold[0]:.1f}%/yr (all pairs)\n\n"
        f"Methodology:\n"
        f"  IB tiered commission\n"
        f"  + bid-ask half-spread\n"
        f"  + slippage (0.5-1 bps)\n"
        f"  + SEC fee (~negligible)\n\n"
        f"Holding costs:\n"
        f"  Margin: 6% on Reg-T 50%\n"
        f"  Short borrow: 0.3%/yr GC"
    )
    ax2.text(0, 0.95, summary_text, transform=ax2.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    # Detail table
    ax3 = fig.add_axes([0.05, 0.05, 0.90, 0.40])
    ax3.axis("off")
    ax3.set_title("Per-Pair Cost Breakdown", fontsize=10, fontweight="bold")

    col_labels = ["Pair", "Type", "c (bps)", "vs Petro", "Hold/yr",
                  "Comm A", "Spread A", "Comm B", "Spread B"]
    table_data = []
    for p in pairs:
        r = tc[p]
        ta, tb = r["tickers"]
        la, lb = r["legs"][ta], r["legs"][tb]
        table_data.append([
            p, r["pair_type"],
            f"{r['c_per_trade_bps']:.2f}",
            f"{r['ratio_to_petroleum']:.1f}x",
            f"{r['holding_cost_annual_pct']:.1f}%",
            f"{la['commission_per_dollar']*1e4:.2f} bps",
            f"{la['half_spread_per_dollar']*1e4:.2f} bps",
            f"{lb['commission_per_dollar']*1e4:.2f} bps",
            f"{lb['half_spread_per_dollar']*1e4:.2f} bps",
        ])

    table = ax3.table(cellText=table_data, colLabels=col_labels,
                      loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.4)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E0E0E0")
            cell.set_text_props(fontweight="bold")

    pdf.savefig(fig)
    plt.close(fig)


# ── Page 2: Crypto Screening - Overview ───────────────────────────────────────
def page_crypto_overview(pdf):
    cs = load_json(os.path.join(ROOT, "results", "crypto", "SOL_ETH", "screening_results.json"))

    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Crypto Screening: SOL/ETH (Binance 5-min)")

    # Data overview box
    ax1 = fig.add_axes([0.05, 0.72, 0.42, 0.18])
    ax1.axis("off")
    ax1.set_title("Data Overview", fontsize=10, fontweight="bold")
    overview = (
        f"Bars (5-min):  {cs['n_bars_5m']:,}\n"
        f"Daily obs:     {cs['n_days']:,}\n"
        f"IS period:     {cs['n_days_is']} days (Oct 2020 - Dec 2022)\n"
        f"OOS period:    {cs['n_days_oos']} days (Jan 2023 - Feb 2026)\n"
        f"Bars/day:      {cs['bars_per_day']}"
    )
    ax1.text(0, 0.95, overview, transform=ax1.transAxes, fontsize=9,
             verticalalignment="top", fontfamily="monospace")

    # Hedge ratio box
    ax2 = fig.add_axes([0.53, 0.72, 0.42, 0.18])
    ax2.axis("off")
    ax2.set_title("Hedge Ratio (Returns-based Kalman)", fontsize=10, fontweight="bold")
    hr = cs["hedge_ratio"]
    hr_text = (
        f"Method:    {hr['method']}\n"
        f"Delta:     {hr['delta']}\n"
        f"Mean:      {hr['mean']:.4f}\n"
        f"Std:       {hr['std']:.4f}\n"
        f"Range:     [{hr['min']:.3f}, {hr['max']:.3f}]\n"
        f"Final:     {hr['final']:.4f}"
    )
    ax2.text(0, 0.95, hr_text, transform=ax2.transAxes, fontsize=9,
             verticalalignment="top", fontfamily="monospace")

    # Hurst estimation comparison
    ax3 = fig.add_axes([0.08, 0.38, 0.40, 0.28])
    estimators = ["log_qv", "seg_sig_w100", "whittle", "dfa", "rs", "variogram", "gph"]
    labels_short = ["LogQV", "SegSig", "Whittle", "DFA", "R/S", "Vario", "GPH"]
    h_full = [cs["hurst_full"].get(e, None) for e in estimators]
    h_is = [cs["hurst_is"].get(e, None) for e in estimators]
    h_oos = [cs["hurst_oos"].get(e, None) for e in estimators]

    x = np.arange(len(estimators))
    w = 0.25
    ax3.bar(x - w, h_full, w, label="Full", color="#2196F3", alpha=0.8)
    ax3.bar(x, h_is, w, label="IS", color="#4CAF50", alpha=0.8)
    ax3.bar(x + w, h_oos, w, label="OOS", color="#FF9800", alpha=0.8)
    ax3.axhline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels_short, fontsize=7, rotation=30)
    ax3.set_ylabel("H estimate")
    ax3.set_title("Hurst Exponent by Estimator", fontsize=10)
    ax3.legend(fontsize=7)
    ax3.set_ylim(-0.2, 1.1)
    ax3.text(6.5, 0.52, "H=0.5 (Brownian)", fontsize=6, color="red", ha="right")

    # Recommended H summary
    ax4 = fig.add_axes([0.55, 0.38, 0.40, 0.28])
    ax4.axis("off")
    ax4.set_title("Hurst Summary", fontsize=10, fontweight="bold")
    h_summary = (
        f"Recommended H (median of DFA,Whittle,Vario):\n"
        f"  Full:  {cs['hurst_full']['recommended_H']:.4f}\n"
        f"  IS:    {cs['hurst_is']['recommended_H']:.4f}\n"
        f"  OOS:   {cs['hurst_oos']['recommended_H']:.4f}\n\n"
        f"Interpretation:\n"
        f"  H < 0.5 = anti-persistent (mean-reverting)\n"
        f"  Strong anti-persistence across all periods\n"
        f"  DFA most reliable at daily granularity\n\n"
        f"Note: LogQV and SegSig clip at 0.05 (lower bound)\n"
        f"  These estimators were calibrated on petroleum\n"
        f"  spread scales, unreliable for crypto."
    )
    ax4.text(0, 0.95, h_summary, transform=ax4.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    # Key metrics summary
    ax5 = fig.add_axes([0.05, 0.04, 0.90, 0.28])
    ax5.axis("off")
    ax5.set_title("Key Metrics", fontsize=10, fontweight="bold")

    hl = cs["halflife_daily"]
    radf = cs["rolling_adf_90d"]
    vc = cs["vol_clustering"]
    fund = cs.get("funding", {})
    we = cs.get("weekend_effect", {})

    metrics_text = (
        f"{'Metric':<35s} {'Value':<20s} {'Assessment':<30s}\n"
        f"{'='*85}\n"
        f"{'Half-life (daily)':<35s} {hl['halflife_days']:.1f} days{'':>10s} {'Good (fast reversion)' if hl['halflife_days'] < 30 else 'Slow'}\n"
        f"{'Rolling ADF (90d, 5% reject)':<35s} {radf['fraction_5pct']*100:.1f}%{'':>13s} {'Excellent' if radf['fraction_5pct'] > 0.3 else 'Weak'}\n"
        f"{'Rolling ADF (90d, 10% reject)':<35s} {radf['fraction_10pct']*100:.1f}%{'':>13s} {'Excellent' if radf['fraction_10pct'] > 0.5 else 'Moderate'}\n"
        f"{'Vol clustering AR(1) rho':<35s} {vc['rho']:.4f}{'':>14s} {'Low persistence' if vc['rho'] < 0.5 else 'Persistent'}\n"
        f"{'Net funding drag (annualized)':<35s} {fund.get('net_annualized_drag',0)*100:.1f}%{'':>13s} {'Significant headwind'}\n"
        f"{'Weekend vol ratio':<35s} {we.get('vol_ratio_we_wd',0):.3f}{'':>14s} {'Lower vol weekends'}\n"
        f"{'Weekend mean return p-value':<35s} {we.get('p_value_mean_diff',1):.4f}{'':>13s} {'No significant effect'}\n"
    )
    ax5.text(0, 0.95, metrics_text, transform=ax5.transAxes, fontsize=7.5,
             verticalalignment="top", fontfamily="monospace")

    pdf.savefig(fig)
    plt.close(fig)


# ── Page 3: Crypto Cointegration Battery ──────────────────────────────────────
def page_crypto_cointegration(pdf):
    cs = load_json(os.path.join(ROOT, "results", "crypto", "SOL_ETH", "screening_results.json"))

    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Crypto SOL/ETH: Cointegration Battery")

    tests = ["adf", "kpss", "kss", "engle_granger", "johansen", "phillips_ouliaris", "fcvar", "terasvirta"]
    test_labels = ["ADF", "KPSS", "KSS", "Engle-Granger", "Johansen", "Phillips-Ouliaris", "FCVAR (GPH)", "Terasvirta"]

    periods = ["full", "is", "oos"]
    period_labels = ["Full (1989d)", "IS (817d)", "OOS (1155d)"]

    # Build table
    ax = fig.add_axes([0.05, 0.30, 0.90, 0.60])
    ax.axis("off")

    col_labels = ["Test"] + [f"{pl}\nStat" for pl in period_labels] + [f"{pl}\np-value" for pl in period_labels] + [f"{pl}\nReject 5%?" for pl in period_labels]

    table_data = []
    for test, label in zip(tests, test_labels):
        row = [label]
        for period in periods:
            key = f"cointegration_{period}"
            t = cs[key].get(test, {})
            if test == "johansen":
                stat_val = f"{t.get('trace_stats', [0])[0]:.2f}" if "trace_stats" in t else "N/A"
                row.append(stat_val)
            elif test == "terasvirta":
                row.append(f"{t.get('F_stat', 'N/A'):.3f}" if isinstance(t.get("F_stat"), (int, float)) else "N/A")
            elif test == "fcvar":
                row.append(f"d={t.get('d_hat', 'N/A'):.3f}" if isinstance(t.get("d_hat"), (int, float)) else "N/A")
            else:
                stat = t.get("stat", t.get("t_stat", "N/A"))
                row.append(f"{stat:.4f}" if isinstance(stat, (int, float)) else "N/A")

        for period in periods:
            key = f"cointegration_{period}"
            t = cs[key].get(test, {})
            pval = t.get("p_value", "N/A")
            if pval is None:
                row.append("N/A")
            elif isinstance(pval, (int, float)):
                row.append(f"{pval:.4f}" if pval > 0.0001 else f"{pval:.1e}")
            else:
                row.append(str(pval))

        for period in periods:
            key = f"cointegration_{period}"
            t = cs[key].get(test, {})
            if test == "johansen":
                nc = t.get("n_cointegrating", 0)
                row.append(f"Yes ({nc})" if nc > 0 else "No")
            elif test == "kpss":
                rej = t.get("reject_5pct", None)
                # KPSS: reject means NOT stationary
                row.append("No (non-stat)" if rej else "Yes (stat)")
            elif test == "fcvar":
                row.append("Yes" if t.get("is_fractionally_cointegrated", False) else "No")
            elif test == "terasvirta":
                rec = t.get("recommendation", "N/A")
                row.append(rec)
            else:
                rej = t.get("reject_5pct", None)
                row.append("Yes" if rej else "No")

        table_data.append(row)

    # Add rolling ADF row
    for period in periods:
        key = f"cointegration_{period}"
    radf_row = ["Rolling ADF (90d)"]
    for period in periods:
        key = f"cointegration_{period}"
        frac = cs[key].get("rolling_adf_fraction_5pct", "N/A")
        radf_row.append(f"{frac*100:.1f}%" if isinstance(frac, (int, float)) else "N/A")
    for _ in periods:
        radf_row.append("-")
    for period in periods:
        key = f"cointegration_{period}"
        frac = cs[key].get("rolling_adf_fraction_5pct", 0)
        radf_row.append("Strong" if frac > 0.5 else "Moderate" if frac > 0.2 else "Weak")
    table_data.append(radf_row)

    table = ax.table(cellText=table_data, colLabels=col_labels,
                     loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1.0, 1.6)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E0E0E0")
            cell.set_text_props(fontweight="bold", fontsize=6)
        elif col >= 7:  # Reject columns
            text = cell.get_text().get_text()
            if text.startswith("Yes"):
                cell.set_facecolor("#C8E6C9")
            elif text == "No" or text.startswith("No"):
                cell.set_facecolor("#FFCDD2")
            elif text in ("Strong", "Excellent"):
                cell.set_facecolor("#C8E6C9")
            elif text == "ESTAR":
                cell.set_facecolor("#C8E6C9")

    # Interpretation
    ax2 = fig.add_axes([0.05, 0.04, 0.90, 0.22])
    ax2.axis("off")
    ax2.set_title("Interpretation", fontsize=10, fontweight="bold")
    interp = (
        "Key findings for SOL/ETH cointegration:\n\n"
        "  + ADF strongly rejects unit root in all periods (p < 0.001) -- spread is stationary\n"
        "  + KSS (nonlinear unit root) rejects in full + IS -- supports ESTAR dynamics\n"
        "  + Johansen trace test: 2 cointegrating vectors (full + IS), 0 in OOS\n"
        "  + Terasvirta: ESTAR dynamics confirmed (p < 1e-6 in full/IS), weakens in OOS\n"
        "  + Rolling ADF: 85-98% rejection rate -- much stronger than petroleum (9.6%)\n\n"
        "  - Engle-Granger fails to reject (p > 0.15) -- OLS-based test less powerful for nonlinear spread\n"
        "  - Phillips-Ouliaris also fails -- same OLS limitation\n"
        "  - FCVAR: d ~ 0.98 (near unit root), not fractionally cointegrated\n"
        "  - OOS weakening: Johansen drops to 0 vectors, KSS/Terasvirta lose significance\n\n"
        "  Overall: Strong linear cointegration (ADF), clear nonlinear dynamics (ESTAR),\n"
        "  but OOS evidence weakens. The 13.1% funding drag is a material headwind.\n"
        "  Compare to petroleum: crypto has MUCH stronger cointegration but higher costs."
    )
    ax2.text(0, 0.95, interp, transform=ax2.transAxes, fontsize=7,
             verticalalignment="top", fontfamily="monospace")

    pdf.savefig(fig)
    plt.close(fig)


# ── Page 4: Crypto Audit Summary ─────────────────────────────────────────────
def page_crypto_audit(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Crypto Pipeline Audit Summary (STOP 3)")

    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    ax.axis("off")

    audit_text = """
Scripts audited: 7 (crypto_prepare_data, crypto_calibrate, crypto_cointegration,
                    crypto_backtest, crypto_walk_forward, crypto_regime_detector,
                    crypto_precompute)

ISSUES FOUND:

  1. [MODERATE] Missing V upper clamp in crypto_backtest.py (line 84)
     V = 1/Y with Y >= 1e-12 allows V up to 1e12.
     Can cause NaN in spread simulation (sqrt(V) * dB).
     Fix: V = np.minimum(V, 1e6) after line 84.

  2. [MINOR] Missing H clipping in crypto_backtest.py (line 99)
     H from calibration used directly in fBm covariance.
     Edge values H=0 or H=1 degenerate the covariance matrix.
     Calibration clips to [0.01, 0.99] so low risk.
     Fix: H = float(np.clip(cal_record.get("H", 0.5), 0.01, 0.99))

  3. [MINOR] No Q-max position limit in crypto_walk_forward.py
     Petroleum pipeline supports --q-max for position limits.
     Crypto has no equivalent; positions bounded only by v_bar.
     Fix: add --q-max CLI flag + clamp in rollout.

  4. [COSMETIC] Duplicated helpers between crypto_precompute.py and crypto_walk_forward.py
     build_walk_forward_windows, build_crypto_params, build_vol_params are identical copies.
     Fix: extract to shared crypto_utils.py module.

  5. [COSMETIC] Return type annotation mismatch in crypto_cointegration.py
     rolling_cointegration says list[dict], returns tuple[list[dict], list[dict]].
     Fix: update annotation.

ALL OTHER CHECKS PASSED:
  - Kalman delta=5e-4, returns-based hedge                          OK
  - Andrews median-unbiased kappa0 + Kendall fallback               OK
  - kappa0 clamp [0.5, 100], Feller reported                       OK
  - Variogram H preferred over log-QV (correct for crypto scale)    OK
  - CIR exact simulation (non-central chi-squared)                  OK
  - Reciprocal Y=1/V for 3/2 model                                 OK
  - Johansen det_order=0, subsample strategies correct              OK
  - Overlay integration (rho_gate, streamlined, crypto_regime)      OK
  - Causal evaluation (only data before window_start)               OK
  - SLURM single-window mode for array jobs                         OK

RECOMMENDATION: Fix issue #1 (V clamp) before HPC submission.
Issues #2-3 are nice-to-have. Issues #4-5 are cosmetic.
"""
    ax.text(0, 0.98, audit_text, transform=ax.transAxes, fontsize=8.5,
            verticalalignment="top", fontfamily="monospace")

    pdf.savefig(fig)
    plt.close(fig)


# ── Page 5: Databento Cost & Availability ─────────────────────────────────────
def page_databento(pdf):
    db_path = os.path.join(ROOT, "results", "equities", "databento_cost_breakdown.json")
    if not os.path.exists(db_path):
        return  # skip if not run yet

    db = load_json(db_path)

    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Databento Intraday Data: Cost & Availability")

    # Dataset availability
    ax1 = fig.add_axes([0.05, 0.72, 0.90, 0.18])
    ax1.axis("off")
    ax1.set_title("Dataset Availability (ohlcv-1m)", fontsize=10, fontweight="bold")

    avail_text = (
        f"{'Dataset':<20s} {'Start':<15s} {'End':<15s} {'Total Cost':<15s} {'Per Ticker':<15s}\n"
        f"{'='*80}\n"
    )
    for ds_name in ["XNAS.ITCH", "ARCX.PILLAR", "DBEQ.BASIC"]:
        ds = db.get(ds_name, {})
        start = ds.get("start", "?")
        total = ds.get("total_cost_1m", 0)
        n_tickers = len(ds.get("tickers", {}))
        per_t = total / max(n_tickers, 1)
        avail_text += f"{ds_name:<20s} {start:<15s} {'2025-12-31':<15s} ${total:<13.2f} ${per_t:<13.2f}\n"

    avail_text += (
        f"\n"
        f"CRITICAL: No dataset has data before 2018-05-01.\n"
        f"  Your IS period (2015-2017) has NO intraday coverage on Databento.\n"
        f"  Options: (a) Use Yahoo daily for IS, Databento intraday for OOS only\n"
        f"           (b) Shift IS to 2018-2021, OOS to 2022-2025"
    )
    ax1.text(0, 0.95, avail_text, transform=ax1.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    # Per-ticker cost table (XNAS.ITCH = cheapest)
    ax2 = fig.add_axes([0.05, 0.10, 0.55, 0.55])
    ax2.axis("off")
    ax2.set_title("Per-Ticker Cost: XNAS.ITCH (cheapest, from 2018-05)", fontsize=9, fontweight="bold")

    xnas = db.get("XNAS.ITCH", {}).get("tickers", {})
    col_labels = ["Ticker", "Cost ($)", "Records", "Records/day"]
    table_data = []
    trading_days = 252 * 7.5  # ~7.5 years
    for t in ["XLE","VDE","XLF","VFH","QQQ","XLK","SPY","IVV","KO","PEP","V","MA","XOM","CVX"]:
        info = xnas.get(t, {})
        cost = info.get("cost", 0)
        records = info.get("records", 0)
        per_day = int(records / trading_days) if records and trading_days else 0
        table_data.append([t, f"${cost:.4f}", f"{records:,}", f"{per_day:,}"])

    table = ax2.table(cellText=table_data, colLabels=col_labels,
                      loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.4)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E0E0E0")
            cell.set_text_props(fontweight="bold")

    # Recommendation
    ax3 = fig.add_axes([0.62, 0.10, 0.35, 0.55])
    ax3.axis("off")
    ax3.set_title("Recommendation", fontsize=10, fontweight="bold")

    rec_text = (
        "XNAS.ITCH is cheapest:\n"
        "  $7.71 total for all 14 tickers\n"
        "  7.5 years of 1-min bars\n\n"
        "ARCX.PILLAR backup:\n"
        "  $8.46 total\n"
        "  More records (ETFs trade\n"
        "  primarily on Arca)\n\n"
        "Both datasets together:\n"
        "  ~$16 for comprehensive\n"
        "  intraday coverage\n\n"
        "Records per ticker:\n"
        "  ~800K-1.5M 1-min bars\n"
        "  ~850 bars/trading day\n"
        "  (includes pre/post market)\n\n"
        "5-min bars:\n"
        "  Not available natively.\n"
        "  Aggregate from 1-min\n"
        "  locally after download.\n\n"
        "DECISION AT STOP 1:\n"
        "  Buy XNAS.ITCH ($7.71)?\n"
        "  Or both datasets ($16)?"
    )
    ax3.text(0, 0.95, rec_text, transform=ax3.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    pdf.savefig(fig)
    plt.close(fig)


# ── Page 6: Data Download Summary + HPC Checklist ────────────────────────────
def page_hpc_checklist(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    page_title(fig, "Data Summary & HPC Submission Checklist")

    # Data downloads
    ax1 = fig.add_axes([0.05, 0.55, 0.90, 0.35])
    ax1.axis("off")
    ax1.set_title("Completed Data Downloads", fontsize=10, fontweight="bold")

    dl_text = """
EQUITY DATA (Yahoo Finance, daily adjusted close, 2015-01-02 to 2025-12-30):
  Pair         Observations   Missing%   Max Gap    Status
  XLE_VDE      2,765          3.6%       ~3 bdays   OK
  XLF_VFH      2,765          3.6%       ~3 bdays   OK
  QQQ_XLK      2,765          3.6%       ~3 bdays   OK
  SPY_IVV      2,765          3.6%       ~3 bdays   OK
  KO_PEP       2,765          3.6%       ~3 bdays   OK
  V_MA         2,765          3.6%       ~3 bdays   OK
  XOM_CVX      2,765          3.6%       ~3 bdays   OK

CRYPTO DATA (Binance 5-min klines, already processed):
  SOL/ETH      572,748 bars   1,989 days (Sep 2020 - Feb 2026)   OK
  Funding      6,058 SOL / 6,021 ETH records                     OK

PETROLEUM DATA (already on HPC):
  HO 1-min     ~2.2M rows     2015-2025                          On HPC
  RB 1-min     ~2.1M rows     2015-2025                          On HPC
"""
    ax1.text(0, 0.95, dl_text, transform=ax1.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    # HPC checklist
    ax2 = fig.add_axes([0.05, 0.05, 0.90, 0.45])
    ax2.axis("off")
    ax2.set_title("HPC Submission Plan", fontsize=10, fontweight="bold")

    checklist = """
STEP 1: Git push (you do this manually)
  git add scripts/ results/crypto/audit_report.md
  git commit -m "Add screening + pipeline scripts"
  git push

STEP 2: Git pull on HPC
  ssh ma_dglaesel@uc3.scc.kit.edu
  cd /pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical
  git pull

STEP 3: SCP data (equity daily CSVs ~1MB, crypto processed ~200MB)
  scp -r data/equities/ ma_dglaesel@uc3.scc.kit.edu:.../thesis-empirical/data/equities/
  scp -r data/crypto/processed/ ma_dglaesel@uc3.scc.kit.edu:.../thesis-empirical/data/crypto/processed/

STEP 4: Submit (all independent, run in parallel)
  sbatch scripts/slurm/petroleum_adjusted_full_pipeline.sbatch   # ~4h  -> STOP 2 + STOP 4
  sbatch scripts/slurm/equities_screening.sbatch                 # ~15m -> STOP 1
  sbatch scripts/slurm/crypto_pipeline.sbatch                    # ~2h  -> STOP 3

STEP 5: Download results when done
  Each sbatch auto-tars results and prints the scp download command.
  Check with: squeue -u ma_dglaesel

NOTE: Petroleum raw data already on HPC from previous work. No re-upload needed.
NOTE: Do NOT run equities_databento_cost.py without confirmation (requires API key + may incur cost).
"""
    ax2.text(0, 0.95, checklist, transform=ax2.transAxes, fontsize=8,
             verticalalignment="top", fontfamily="monospace")

    pdf.savefig(fig)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with PdfPages(OUT_PATH) as pdf:
        page_transaction_costs(pdf)
        page_crypto_overview(pdf)
        page_crypto_cointegration(pdf)
        page_crypto_audit(pdf)
        page_databento(pdf)
        page_hpc_checklist(pdf)

    print(f"PDF saved: {OUT_PATH}")
    print(f"  6 pages: transaction costs, crypto overview, crypto cointegration,")
    print(f"           crypto audit, Databento costs, HPC checklist")


if __name__ == "__main__":
    main()
