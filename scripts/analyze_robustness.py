#!/usr/bin/env python3
"""Comprehensive analysis of Phase 2 robustness experiment results.

Handles both robustness variants:
  - low_kappa  (kappa0=2.5, baseline=5.0)
  - high_sigma (sigma_min=0.40, baseline=0.20)

Generates plots, tables, and a compiled PDF report.

Usage:
    python scripts/analyze_robustness.py \
        --results-dir path/to/20260223_185848_robust_low_kappa \
        --variant low_kappa \
        --out-dir path/to/output

    python scripts/analyze_robustness.py \
        --results-dir path/to/20260223_185848_robust_high_sigma \
        --variant high_sigma \
        --out-dir path/to/output
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import glob
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

H_COLORS = {0.125: "#1565C0", 0.25: "#2196F3", 0.375: "#42A5F5",
             0.5: "#FF9800", 0.75: "#E65100"}
C_OU = "#9C27B0"
C_ZSCORE = "#795548"

VARIANT_INFO = {
    "low_kappa": {
        "title": "Low Mean-Reversion ($\\kappa_0 = 2.5$)",
        "param": "$\\kappa_0 = 2.5$ (baseline: $5.0$)",
        "short": "low_kappa",
    },
    "high_sigma": {
        "title": "High Volatility ($\\sigma_{\\min} = 0.40$)",
        "param": "$\\sigma_{\\min} = 0.40$ (baseline: $0.20$)",
        "short": "high_sigma",
    },
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Analyze robustness experiment results")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--variant", required=True, choices=["low_kappa", "high_sigma"])
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def load_summaries(results_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "**", "summary.json"),
                              recursive=True))
    records = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            j = json.load(f)
        risk = j.get("risk_metrics", {})
        pol = risk.get("policy", {})
        ou = risk.get("OU_linear", {})
        zs = risk.get("ZScore", {})

        def _safe(d, k, default=0.0):
            v = d.get(k, default)
            if v is None or (isinstance(v, float) and (np.isinf(v) or np.isnan(v))):
                return default
            return float(v)

        rec = {
            "path": p,
            "H": float(j["H"]),
            "N": int(j["N"]),
            "seed": int(j["seed"]),
            "arch": j["arch"],
            "J_test": float(j["test_metrics"]["J"]),
            "E_WT": float(j["test_metrics"]["E_WT"]),
            "E_QT2": float(j["test_metrics"]["E_QT2"]),
            "turnover": float(j["test_metrics"]["turnover"]),
            "J_OU": float(j["baselines"]["OU_linear"]["J_test"]),
            "E_WT_OU": float(j["baselines"]["OU_linear"]["E_WT"]),
            "turnover_OU": float(j["baselines"]["OU_linear"]["turnover"]),
            "J_ZScore": float(j["baselines"]["ZScore"]["J_test"]),
            "E_WT_ZScore": float(j["baselines"]["ZScore"].get("E_WT", 0)),
            "sharpe": _safe(pol, "sharpe"),
            "sortino": _safe(pol, "sortino"),
            "calmar": _safe(pol, "calmar"),
            "mean_mdd": _safe(pol, "mean_mdd"),
            "q95_mdd": _safe(pol, "q95_mdd"),
            "sharpe_OU": _safe(ou, "sharpe"),
            "sortino_OU": _safe(ou, "sortino"),
            "calmar_OU": _safe(ou, "calmar"),
            "mean_mdd_OU": _safe(ou, "mean_mdd"),
            "sharpe_ZS": _safe(zs, "sharpe"),
            "elapsed": float(j["elapsed_seconds"]),
        }
        records.append(rec)
    records.sort(key=lambda r: (r["H"], r["N"], r["seed"]))
    return records


def load_curves(results_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "**", "training_curve.csv"),
                              recursive=True))
    curves = []
    for p in paths:
        parts = p.replace("\\", "/").split("/")
        h_tag = next((x for x in parts if x.startswith("H_")), None)
        n_tag = next((x for x in parts if x.startswith("N_")), None)
        seed_tag = next((x for x in parts if x.startswith("seed_")), None)
        if not (h_tag and n_tag and seed_tag):
            continue
        H = float(h_tag.replace("H_", "").replace("p", "."))
        N = int(n_tag.split("_")[1])
        seed = int(seed_tag.split("_")[1])
        epochs, train_j, val_j = [], [], []
        with open(p, "r", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for row in rd:
                epochs.append(int(row["epoch"]))
                train_j.append(float(row["train_J"]))
                vj = row.get("val_J", row.get("test_J", "nan"))
                val_j.append(float(vj) if str(vj).lower() != "nan" else np.nan)
        curves.append({"H": H, "N": N, "seed": seed,
                        "epochs": np.array(epochs),
                        "train_j": np.array(train_j),
                        "val_j": np.array(val_j)})
    curves.sort(key=lambda c: (c["H"], c["N"], c["seed"]))
    return curves


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def group_stats(records, Hs, Ns):
    groups = []
    for H in Hs:
        for N in Ns:
            recs = [r for r in records if r["H"] == H and r["N"] == N]
            if not recs:
                continue
            def _agg(key):
                arr = np.array([r[key] for r in recs])
                return float(arr.mean()), (float(arr.std(ddof=1)) if len(recs) > 1 else 0.0)

            j_m, j_s = _agg("J_test")
            j_ou = float(np.mean([r["J_OU"] for r in recs]))
            groups.append({
                "H": H, "N": N, "count": len(recs),
                "J_mean": j_m, "J_std": j_s,
                "E_WT_mean": _agg("E_WT")[0], "E_WT_std": _agg("E_WT")[1],
                "E_QT2_mean": _agg("E_QT2")[0],
                "turnover_mean": _agg("turnover")[0],
                "sharpe_mean": _agg("sharpe")[0], "sharpe_std": _agg("sharpe")[1],
                "sortino_mean": _agg("sortino")[0],
                "calmar_mean": _agg("calmar")[0],
                "mean_mdd_mean": _agg("mean_mdd")[0],
                "q95_mdd_mean": _agg("q95_mdd")[0],
                "J_OU": j_ou,
                "delta_vs_OU": j_m - j_ou,
                "delta_vs_OU_pct": (j_m - j_ou) / max(abs(j_ou), 1e-10) * 100,
                "sharpe_OU": float(np.mean([r["sharpe_OU"] for r in recs])),
                "sortino_OU": float(np.mean([r["sortino_OU"] for r in recs])),
                "calmar_OU": float(np.mean([r["calmar_OU"] for r in recs])),
                "mean_mdd_OU": float(np.mean([r["mean_mdd_OU"] for r in recs])),
                "turnover_OU": float(np.mean([r["turnover_OU"] for r in recs])),
                "J_ZScore": float(np.mean([r["J_ZScore"] for r in recs])),
                "sharpe_ZS": float(np.mean([r["sharpe_ZS"] for r in recs])),
                "wins_vs_OU": int(sum(1 for r in recs if r["J_test"] > r["J_OU"])),
            })
    return groups


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_j_vs_n(groups, Hs, Ns, variant_info, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for H in Hs:
        g = sorted([x for x in groups if x["H"] == H], key=lambda x: x["N"])
        if not g:
            continue
        ns = [x["N"] for x in g]
        means = [x["J_mean"] for x in g]
        stds = [x["J_std"] for x in g]
        color = H_COLORS.get(H, "#333333")
        ax.errorbar(ns, means, yerr=stds, marker="o", linewidth=2, capsize=5,
                     color=color, label=f"Sig Policy $H={H}$", markersize=7)
        # OU baseline for this H
        ou_val = g[0]["J_OU"]
        ax.axhline(ou_val, color=color, linestyle=":", linewidth=1, alpha=0.5)
        ax.annotate(f"OU $H={H}$", xy=(Ns[-1] + 0.15, ou_val),
                    fontsize=7, color=color, alpha=0.7, va="center")

    ax.set_xlabel("Truncation Level $N$")
    ax.set_ylabel("Test Objective $\\hat{J}$ (higher = better)")
    ax.set_title(f"Signature Policy Performance — Robustness: {variant_info['title']}")
    ax.set_xticks(Ns)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95, edgecolor="gray")
    fig.tight_layout()
    path = os.path.join(out_dir, "01_j_vs_n.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_signature_premium(groups, Hs, Ns, variant_info, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Absolute premium
    for H in Hs:
        g = sorted([x for x in groups if x["H"] == H], key=lambda x: x["N"])
        if not g:
            continue
        ns = [x["N"] for x in g]
        deltas = [x["delta_vs_OU"] for x in g]
        color = H_COLORS.get(H, "#333333")
        ax1.bar([n + (Hs.index(H) - len(Hs)/2 + 0.5) * 0.3 for n in ns],
                deltas, width=0.3, color=color, alpha=0.8,
                label=f"$H={H}$")

    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("$N$"); ax1.set_ylabel("$\\Delta J = J_{\\mathrm{sig}} - J_{\\mathrm{OU}}$")
    ax1.set_title("Absolute Signature Premium")
    ax1.set_xticks(Ns)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(framealpha=0.95, edgecolor="gray")

    # Relative premium (%)
    for H in Hs:
        g = sorted([x for x in groups if x["H"] == H], key=lambda x: x["N"])
        if not g:
            continue
        ns = [x["N"] for x in g]
        pcts = [x["delta_vs_OU_pct"] for x in g]
        color = H_COLORS.get(H, "#333333")
        ax2.plot(ns, pcts, marker="s", linewidth=2, color=color,
                 label=f"$H={H}$", markersize=8)

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("$N$"); ax2.set_ylabel("Relative Premium (%)")
    ax2.set_title("Relative Signature Premium vs OU")
    ax2.set_xticks(Ns)
    ax2.grid(alpha=0.3)
    ax2.legend(framealpha=0.95, edgecolor="gray")

    fig.suptitle(f"Signature Premium — {variant_info['title']}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(out_dir, "02_signature_premium.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_risk_comparison(groups, Hs, Ns, variant_info, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    metrics = [
        ("sharpe_mean", "sharpe_OU", "Sharpe Ratio"),
        ("sortino_mean", "sortino_OU", "Sortino Ratio"),
        ("calmar_mean", "calmar_OU", "Calmar Ratio"),
        ("mean_mdd_mean", "mean_mdd_OU", "Mean MDD"),
    ]

    for ax, (pol_key, ou_key, title) in zip(axes.flat, metrics):
        x = np.arange(len(Ns))
        width = 0.18
        n_bars = len(Hs) * 2  # policy + OU for each H

        for i, H in enumerate(Hs):
            g = sorted([g_ for g_ in groups if g_["H"] == H], key=lambda g_: g_["N"])
            if not g:
                continue
            color = H_COLORS.get(H, "#333333")

            # Policy bar
            pol_vals = [g_[pol_key] for g_ in g]
            offset_pol = (2*i - n_bars/2 + 0.5) * width
            ax.bar(x + offset_pol, pol_vals, width, color=color, alpha=0.85,
                   label=f"Policy $H={H}$" if ax == axes.flat[0] else None)

            # OU bar (lighter)
            ou_vals = [g_[ou_key] for g_ in g]
            offset_ou = (2*i + 1 - n_bars/2 + 0.5) * width
            ax.bar(x + offset_ou, ou_vals, width, color=color, alpha=0.35,
                   label=f"OU $H={H}$" if ax == axes.flat[0] else None,
                   hatch="//", edgecolor=color)

        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in Ns], fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    axes.flat[0].legend(loc="upper left", fontsize=7, framealpha=0.95,
                         edgecolor="gray", ncol=2)
    fig.suptitle(f"Risk Metrics: Policy vs OU Baseline — {variant_info['title']}",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(out_dir, "03_risk_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_learning_curves(curves, Hs, Ns, variant_info, out_dir):
    n_rows = len(Hs)
    n_cols = len(Ns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4 * n_rows),
                              sharex=True)
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_cols == 1:
        axes = axes[:, np.newaxis]

    for i, H in enumerate(Hs):
        for j, N in enumerate(Ns):
            ax = axes[i, j]
            sub = [c for c in curves if c["H"] == H and c["N"] == N]
            all_val = []
            common_e = None
            for c in sub:
                mask = ~np.isnan(c["val_j"])
                e = c["epochs"][mask]
                v = c["val_j"][mask]
                if len(e) > 0:
                    ax.plot(e, v, alpha=0.35, linewidth=1,
                            color=H_COLORS.get(H, "#333"))
                    all_val.append(v)
                    common_e = e
            if all_val and common_e is not None:
                min_len = min(len(v) for v in all_val)
                mat = np.vstack([v[:min_len] for v in all_val])
                ax.plot(common_e[:min_len], mat.mean(axis=0),
                        color="black", linewidth=2)
            if i == 0:
                ax.set_title(f"$N = {N}$")
            if j == 0:
                ax.set_ylabel(f"$H={H}$\nVal $J$")
            if i == n_rows - 1:
                ax.set_xlabel("Epoch")
            ax.grid(alpha=0.2)

    fig.suptitle(f"Learning Curves — {variant_info['title']}\n"
                 "(thin: seeds, bold: mean)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(out_dir, "04_learning_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_h_effect(groups, Hs, Ns, variant_info, out_dir):
    """Compare H=0.25 vs H=0.5 across metrics."""
    if len(Hs) < 2:
        return None, None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [
        ("J_mean", "Test Objective $\\hat{J}$"),
        ("sharpe_mean", "Sharpe Ratio"),
        ("E_WT_mean", "$\\mathbb{E}[W_T]$"),
    ]

    for ax, (key, ylabel) in zip(axes, metrics):
        for H in Hs:
            g = sorted([g_ for g_ in groups if g_["H"] == H], key=lambda g_: g_["N"])
            if not g:
                continue
            ns = [g_["N"] for g_ in g]
            vals = [g_[key] for g_ in g]
            color = H_COLORS.get(H, "#333")
            ax.plot(ns, vals, marker="o", linewidth=2, color=color,
                    label=f"$H={H}$", markersize=8)

        ax.set_xlabel("$N$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(Ns)
        ax.grid(alpha=0.3)
        ax.legend(framealpha=0.95, edgecolor="gray")

    fig.suptitle(f"Hurst Parameter Effect — {variant_info['title']}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(out_dir, "05_h_effect.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_strategy_comparison(groups, Hs, variant_info, out_dir):
    """Bar chart comparing Policy, OU, ZScore across H values (best N)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    best_per_h = {}
    for H in Hs:
        g = [x for x in groups if x["H"] == H]
        if g:
            best_per_h[H] = max(g, key=lambda x: x["J_mean"])

    # J comparison
    x = np.arange(len(Hs))
    width = 0.25
    for i, (label, key) in enumerate([("Sig Policy", "J_mean"),
                                        ("OU Linear", "J_OU"),
                                        ("Z-Score", "J_ZScore")]):
        vals = [best_per_h[H][key] for H in Hs if H in best_per_h]
        colors = ["#2196F3", C_OU, C_ZSCORE][i]
        ax1.bar(x + (i-1)*width, vals, width, label=label, color=colors, alpha=0.85)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$H={H}$\n(N={best_per_h[H]['N']})" for H in Hs if H in best_per_h])
    ax1.set_ylabel("Test Objective $\\hat{J}$")
    ax1.set_title("Objective Comparison")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(framealpha=0.95, edgecolor="gray")

    # Sharpe comparison
    for i, (label, key) in enumerate([("Sig Policy", "sharpe_mean"),
                                        ("OU Linear", "sharpe_OU"),
                                        ("Z-Score", "sharpe_ZS")]):
        vals = [best_per_h[H][key] for H in Hs if H in best_per_h]
        colors = ["#2196F3", C_OU, C_ZSCORE][i]
        ax2.bar(x + (i-1)*width, vals, width, label=label, color=colors, alpha=0.85)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$H={H}$\n(N={best_per_h[H]['N']})" for H in Hs if H in best_per_h])
    ax2.set_ylabel("Sharpe Ratio")
    ax2.set_title("Risk-Adjusted Performance")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(framealpha=0.95, edgecolor="gray")

    fig.suptitle(f"Strategy Comparison (best $N$ per $H$) — {variant_info['title']}",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(out_dir, "06_strategy_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------

def add_table_page(pdf, data, col_labels, title):
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.axis("off")
    table = ax.table(cellText=data, colLabels=col_labels, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.8)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#D6E4F0")
        cell.set_edgecolor("#CCCCCC")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=30)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def add_text_page(pdf, text, title):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.axis("off")
    ax.text(0.05, 0.92, text, transform=ax.transAxes, fontsize=9,
            verticalalignment="top", fontfamily="monospace",
            linespacing=1.4)
    ax.set_title(title, fontsize=15, fontweight="bold", y=1.02)
    pdf.savefig(fig)
    plt.close(fig)


def add_plot_page(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Theory check
# ---------------------------------------------------------------------------

def theory_narrative(groups, variant, variant_info):
    Hs = sorted(set(g["H"] for g in groups))
    Ns = sorted(set(g["N"] for g in groups))

    plain_titles = {
        "low_kappa": "LOW MEAN-REVERSION (kappa0 = 2.5)",
        "high_sigma": "HIGH VOLATILITY (sigma_min = 0.40)",
    }
    plain_params = {
        "low_kappa": "kappa0 = 2.5 (baseline: 5.0)",
        "high_sigma": "sigma_min = 0.40 (baseline: 0.20)",
    }

    lines = []
    lines.append(f"ROBUSTNESS CHECK: {plain_titles.get(variant, variant)}")
    lines.append("=" * 60)
    lines.append(f"Parameter change: {plain_params.get(variant, variant)}")
    lines.append("")

    # Per-H results
    for H in Hs:
        g = sorted([x for x in groups if x["H"] == H], key=lambda x: x["N"])
        best = max(g, key=lambda x: x["J_mean"])
        lines.append(f"H = {H}:")
        lines.append(f"  Best config: N={best['N']}, J = {best['J_mean']:.6f} "
                     f"(delta vs OU = {best['delta_vs_OU']:+.6f}, "
                     f"{best['delta_vs_OU_pct']:+.1f}%)")
        lines.append(f"  Sharpe: {best['sharpe_mean']:.3f} "
                     f"(OU: {best['sharpe_OU']:.3f})")
        lines.append(f"  Win rate vs OU: {best['wins_vs_OU']}/{best['count']}")
        lines.append("")

    lines.append("SIGNATURE PREMIUM ASSESSMENT")
    lines.append("-" * 45)

    # Check if all configs beat OU
    all_beat = all(g["delta_vs_OU"] > 0 for g in groups)
    if all_beat:
        lines.append("+ ALL signature configs beat OU baseline.")
    else:
        losers = [g for g in groups if g["delta_vs_OU"] <= 0]
        lines.append(f"- {len(losers)} config(s) fail to beat OU:")
        for g in losers:
            lines.append(f"    H={g['H']}, N={g['N']}: delta = {g['delta_vs_OU']:+.6f}")

    # H=0.25 vs H=0.5 comparison
    if len(Hs) >= 2:
        lines.append("")
        h025_best = max([g for g in groups if g["H"] == 0.25],
                         key=lambda x: x["J_mean"], default=None)
        h05_best = max([g for g in groups if g["H"] == 0.5],
                        key=lambda x: x["J_mean"], default=None)
        if h025_best and h05_best:
            prem_025 = h025_best["delta_vs_OU"]
            prem_05 = h05_best["delta_vs_OU"]
            if prem_025 > prem_05:
                lines.append(f"+ H=0.25 premium ({prem_025:+.6f}) > H=0.5 premium ({prem_05:+.6f})")
                lines.append("  Consistent with P2: non-Markovian H shows larger signature benefit.")
            else:
                lines.append(f"~ H=0.25 premium ({prem_025:+.6f}) <= H=0.5 premium ({prem_05:+.6f})")
                lines.append("  Unexpected: Markovian case shows equal or larger premium.")

    # N effect
    lines.append("")
    lines.append("TRUNCATION LEVEL EFFECT")
    lines.append("-" * 45)
    for H in Hs:
        g = sorted([x for x in groups if x["H"] == H], key=lambda x: x["N"])
        if len(g) >= 2:
            j_vals = [(x["N"], x["J_mean"]) for x in g]
            lines.append(f"  H={H}: " + ", ".join(f"N={n}: J={j:.6f}" for n, j in j_vals))
            if j_vals[-1][1] > j_vals[0][1]:
                lines.append(f"    -> Higher N improves performance.")
            else:
                lines.append(f"    -> Higher N does NOT improve (possible overfitting).")

    lines.append("")
    lines.append("ROBUSTNESS VERDICT")
    lines.append("-" * 45)

    if all_beat:
        lines.append(f"+ Framework is ROBUST under {plain_params.get(variant, variant)}.")
        lines.append("  Signature policies maintain positive premium over OU baseline")
        lines.append("  despite changed model parameters.")
    else:
        lines.append(f"~ Framework shows PARTIAL robustness under {plain_params.get(variant, variant)}.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    results_dir = args.results_dir
    variant = args.variant
    out_dir = args.out_dir
    vinfo = VARIANT_INFO[variant]
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {variant} results from: {results_dir}")
    records = load_summaries(results_dir)
    curves = load_curves(results_dir)
    print(f"  Loaded {len(records)} summaries, {len(curves)} curves")

    if not records:
        raise RuntimeError("No summary.json files found!")

    Hs = sorted(set(r["H"] for r in records))
    Ns = sorted(set(r["N"] for r in records))
    groups = group_stats(records, Hs, Ns)

    print(f"  H values: {Hs}")
    print(f"  N values: {Ns}")
    print(f"  Groups: {len(groups)}")

    # --- Generate plots ---
    print("Generating plots...")
    plot_fns = [
        lambda: plot_j_vs_n(groups, Hs, Ns, vinfo, out_dir),
        lambda: plot_signature_premium(groups, Hs, Ns, vinfo, out_dir),
        lambda: plot_risk_comparison(groups, Hs, Ns, vinfo, out_dir),
        lambda: plot_learning_curves(curves, Hs, Ns, vinfo, out_dir),
        lambda: plot_h_effect(groups, Hs, Ns, vinfo, out_dir),
        lambda: plot_strategy_comparison(groups, Hs, vinfo, out_dir),
    ]
    plots = []
    for fn in plot_fns:
        fig, path = fn()
        if fig is not None:
            plots.append((fig, path))
            print(f"  Saved: {path}")

    # --- Tables ---
    t1_cols = ["H", "N", "J (mean +/- std)", "E[W_T]", "Turnover",
               "Delta vs OU", "Win Rate"]
    t1_data = []
    for g in sorted(groups, key=lambda x: (x["H"], x["N"])):
        t1_data.append([
            f"{g['H']}", str(g["N"]),
            f"{g['J_mean']:.6f} +/- {g['J_std']:.6f}",
            f"{g['E_WT_mean']:.6f}",
            f"{g['turnover_mean']:.3f}",
            f"{g['delta_vs_OU']:+.6f} ({g['delta_vs_OU_pct']:+.1f}%)",
            f"{g['wins_vs_OU']}/{g['count']}",
        ])

    t2_cols = ["H", "N", "Sharpe", "Sortino", "Calmar",
               "Mean MDD", "Sharpe (OU)"]
    t2_data = []
    for g in sorted(groups, key=lambda x: (x["H"], x["N"])):
        t2_data.append([
            f"{g['H']}", str(g["N"]),
            f"{g['sharpe_mean']:.3f} +/- {g['sharpe_std']:.3f}",
            f"{g['sortino_mean']:.3f}",
            f"{g['calmar_mean']:.3f}",
            f"{g['mean_mdd_mean']:.6f}",
            f"{g['sharpe_OU']:.3f}",
        ])

    # --- Theory narrative ---
    narrative = theory_narrative(groups, variant, vinfo)
    print("\n" + narrative)

    # --- CSV ---
    csv_path = os.path.join(out_dir, "summary_grouped.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0].keys()))
        w.writeheader()
        w.writerows(groups)
    print(f"  CSV: {csv_path}")

    # --- Compile PDF ---
    pdf_path = os.path.join(out_dir, f"robustness_{variant}_report.pdf")
    print(f"Compiling PDF: {pdf_path}")

    with PdfPages(pdf_path) as pdf:
        # Title page
        title_text = (
            f"Robustness Analysis: {vinfo['title']}\n\n"
            f"Run: {os.path.basename(results_dir)}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"Configuration:\n"
            f"  Parameter change: {vinfo['param']}\n"
            f"  Level 1, Architecture: A_dnn\n"
            f"  H values: {Hs}\n"
            f"  N values: {Ns}\n"
            f"  Seeds: {groups[0]['count']} per config\n"
            f"  Total runs: {len(records)}\n"
        )
        add_text_page(pdf, title_text, "")

        # Tables
        add_table_page(pdf, t1_data, t1_cols,
                       f"Table 1: Performance Results — {vinfo['short']}")
        add_table_page(pdf, t2_data, t2_cols,
                       f"Table 2: Risk Metrics — {vinfo['short']}")

        # Plots (re-create since originals are closed)
        for fn in plot_fns:
            fig, _ = fn()
            if fig is not None:
                add_plot_page(pdf, fig)

        # Theory narrative
        add_text_page(pdf, narrative, "Theory Check: Robustness Assessment")

    print(f"\nDone! Report: {pdf_path}")


if __name__ == "__main__":
    main()
