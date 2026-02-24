#!/usr/bin/env python3
"""Comprehensive analysis of Phase 2 Riccati HJB benchmark results.

Generates plots, tables, and a compiled PDF report comparing
signature-based policies against the analytical Riccati/HJB solution
at H=0.5 (Markovian case).

Usage:
    python scripts/analyze_riccati.py \
        --results-dir path/to/20260223_185848_riccati \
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

C_ALIN = "#2196F3"
C_ADNN = "#FF5722"
C_RICCATI = "#4CAF50"
C_OU = "#9C27B0"
C_ZSCORE = "#795548"
ARCH_LABEL = {"alin": "$A_{\\mathrm{lin}}$", "adnn": "$A_{\\mathrm{dnn}}$"}
ARCH_COLOR = {"alin": C_ALIN, "adnn": C_ADNN}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Analyze Riccati HJB benchmark results")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def load_summaries(results_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "**", "summary.json"), recursive=True))
    records = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            j = json.load(f)
        risk = j.get("risk_metrics", {})
        pol = risk.get("policy", {})
        ou = risk.get("OU_linear", {})

        def _safe(d, k, default=0.0):
            v = d.get(k, default)
            if v is None or (isinstance(v, float) and (np.isinf(v) or np.isnan(v))):
                return default
            return float(v)

        rec = {
            "path": p,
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
            "J_Riccati": float(j["baselines"]["HJB_Riccati"]["J_test"]),
            "E_WT_Riccati": float(j["baselines"]["HJB_Riccati"]["E_WT"]),
            "E_QT2_Riccati": float(j["baselines"]["HJB_Riccati"]["E_QT2"]),
            "turnover_Riccati": float(j["baselines"]["HJB_Riccati"]["turnover"]),
            "sharpe": _safe(pol, "sharpe"),
            "sortino": _safe(pol, "sortino"),
            "calmar": _safe(pol, "calmar"),
            "mean_mdd": _safe(pol, "mean_mdd"),
            "q95_mdd": _safe(pol, "q95_mdd"),
            "sharpe_OU": _safe(ou, "sharpe"),
            "sortino_OU": _safe(ou, "sortino"),
            "calmar_OU": _safe(ou, "calmar"),
            "mean_mdd_OU": _safe(ou, "mean_mdd"),
            "elapsed": float(j["elapsed_seconds"]),
        }
        records.append(rec)
    records.sort(key=lambda r: (r["N"], r["arch"], r["seed"]))
    return records


def load_curves(results_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "**", "training_curve.csv"), recursive=True))
    curves = []
    for p in paths:
        parts = p.replace("\\", "/").split("/")
        n_tag = next((x for x in parts if x.startswith("N_")), None)
        seed_tag = next((x for x in parts if x.startswith("seed_")), None)
        arch_tag = next((x for x in parts if x.startswith("arch_")), None)
        if not (n_tag and seed_tag and arch_tag):
            continue
        N = int(n_tag.split("_")[1])
        seed = int(seed_tag.split("_")[1])
        arch = arch_tag.replace("arch_", "")
        epochs, train_j, val_j = [], [], []
        with open(p, "r", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for row in rd:
                epochs.append(int(row["epoch"]))
                train_j.append(float(row["train_J"]))
                vj = row.get("val_J", row.get("test_J", "nan"))
                val_j.append(float(vj) if str(vj).lower() != "nan" else np.nan)
        curves.append({"N": N, "seed": seed, "arch": arch,
                        "epochs": np.array(epochs),
                        "train_j": np.array(train_j),
                        "val_j": np.array(val_j)})
    curves.sort(key=lambda c: (c["N"], c["arch"], c["seed"]))
    return curves


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def group_stats(records, Ns, archs):
    groups = []
    for N in Ns:
        for arch in archs:
            recs = [r for r in records if r["N"] == N and r["arch"] == arch]
            if not recs:
                continue
            def _agg(key):
                arr = np.array([r[key] for r in recs])
                return float(arr.mean()), float(arr.std(ddof=1)) if len(recs) > 1 else 0.0

            j_m, j_s = _agg("J_test")
            ewt_m, ewt_s = _agg("E_WT")
            j_ric = float(np.mean([r["J_Riccati"] for r in recs]))
            groups.append({
                "N": N, "arch": arch, "count": len(recs),
                "J_mean": j_m, "J_std": j_s,
                "E_WT_mean": ewt_m, "E_WT_std": ewt_s,
                "E_QT2_mean": _agg("E_QT2")[0],
                "turnover_mean": _agg("turnover")[0],
                "sharpe_mean": _agg("sharpe")[0], "sharpe_std": _agg("sharpe")[1],
                "sortino_mean": _agg("sortino")[0],
                "calmar_mean": _agg("calmar")[0],
                "mean_mdd_mean": _agg("mean_mdd")[0],
                "q95_mdd_mean": _agg("q95_mdd")[0],
                "J_Riccati": j_ric,
                "gap_pct": (j_ric - j_m) / j_ric * 100 if j_ric != 0 else 0.0,
                "J_OU": float(np.mean([r["J_OU"] for r in recs])),
                "delta_vs_OU": j_m - float(np.mean([r["J_OU"] for r in recs])),
                "sharpe_OU": float(np.mean([r["sharpe_OU"] for r in recs])),
                "sortino_OU": float(np.mean([r["sortino_OU"] for r in recs])),
                "calmar_OU": float(np.mean([r["calmar_OU"] for r in recs])),
                "mean_mdd_OU": float(np.mean([r["mean_mdd_OU"] for r in recs])),
            })
    return groups


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_j_vs_n(groups, Ns, archs, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    j_ric = groups[0]["J_Riccati"]
    j_ou = groups[0]["J_OU"]

    for arch in archs:
        g = sorted([x for x in groups if x["arch"] == arch], key=lambda x: x["N"])
        ns = [x["N"] for x in g]
        means = [x["J_mean"] for x in g]
        stds = [x["J_std"] for x in g]
        ax.errorbar(ns, means, yerr=stds, marker="o", linewidth=2, capsize=5,
                     color=ARCH_COLOR[arch], label=ARCH_LABEL[arch], markersize=7)

    ax.axhline(j_ric, color=C_RICCATI, linestyle="--", linewidth=2,
               label=f"HJB Riccati ($J^*={j_ric:.4f}$)")
    ax.axhline(j_ou, color=C_OU, linestyle=":", linewidth=1.5,
               label=f"OU Linear ($J={j_ou:.4f}$)")

    ax.set_xlabel("Truncation Level $N$")
    ax.set_ylabel("Test Objective $\\hat{{J}}$ (higher = better)")
    ax.set_title("Signature Policy Performance vs HJB Riccati Benchmark\n"
                  "$H = 0.5$, Level 1, $\\eta = 0.001$, $c = 0$")
    ax.set_xticks(Ns)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), framealpha=0.95,
              edgecolor="gray")
    fig.tight_layout()
    path = os.path.join(out_dir, "01_j_vs_n_by_arch.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_relative_gap(groups, Ns, archs, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for arch in archs:
        g = sorted([x for x in groups if x["arch"] == arch], key=lambda x: x["N"])
        ns = [x["N"] for x in g]
        gaps = [x["gap_pct"] for x in g]
        ax.plot(ns, gaps, marker="s", linewidth=2, color=ARCH_COLOR[arch],
                label=ARCH_LABEL[arch], markersize=8)

    ax.set_xlabel("Truncation Level $N$")
    ax.set_ylabel("Gap to Riccati Optimum (%)")
    ax.set_title("Relative Performance Gap: $(J^* - \\hat{J}_{\\mathrm{sig}}) / J^* \\times 100\\%$\n"
                  "Lower = closer to HJB optimum")
    ax.set_xticks(Ns)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95, edgecolor="gray")
    fig.tight_layout()
    path = os.path.join(out_dir, "02_relative_gap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_ewt_turnover(groups, Ns, archs, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    j_ric_ewt = float(np.mean([g["E_WT_mean"] for g in groups[:1]]))
    # Get Riccati E_WT from records (same for all)
    ric_ewt = None
    ric_turn = None
    for g in groups:
        # need original records for Riccati
        break

    for arch in archs:
        g = sorted([x for x in groups if x["arch"] == arch], key=lambda x: x["N"])
        ns = [x["N"] for x in g]
        ax1.plot(ns, [x["E_WT_mean"] for x in g], marker="o", linewidth=2,
                 color=ARCH_COLOR[arch], label=ARCH_LABEL[arch])
        ax2.plot(ns, [x["turnover_mean"] for x in g], marker="o", linewidth=2,
                 color=ARCH_COLOR[arch], label=ARCH_LABEL[arch])

    ax1.set_xlabel("$N$"); ax1.set_ylabel("$\\mathbb{E}[W_T]$")
    ax1.set_title("Expected Terminal Wealth vs $N$")
    ax1.set_xticks(Ns); ax1.grid(alpha=0.3)
    ax1.legend(framealpha=0.95, edgecolor="gray")

    ax2.set_xlabel("$N$"); ax2.set_ylabel("Turnover")
    ax2.set_title("Trading Turnover vs $N$")
    ax2.set_xticks(Ns); ax2.grid(alpha=0.3)
    ax2.legend(framealpha=0.95, edgecolor="gray")

    fig.suptitle("Wealth and Activity Decomposition ($H = 0.5$)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(out_dir, "03_ewt_turnover.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_risk_metrics(groups, records, Ns, archs, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    metrics = [
        ("sharpe_mean", "Sharpe Ratio"),
        ("sortino_mean", "Sortino Ratio"),
        ("calmar_mean", "Calmar Ratio"),
        ("mean_mdd_mean", "Mean MDD"),
    ]

    x = np.arange(len(Ns))
    width = 0.35

    for ax, (key, title) in zip(axes, metrics):
        for i, arch in enumerate(archs):
            g = sorted([g_ for g_ in groups if g_["arch"] == arch], key=lambda g_: g_["N"])
            vals = [g_[key] for g_ in g]
            offset = (i - 0.5) * width
            ax.bar(x + offset, vals, width, color=ARCH_COLOR[arch],
                   label=ARCH_LABEL[arch], alpha=0.85)

        # OU baseline as horizontal line
        ou_key = key.replace("_mean", "_OU")
        if ou_key in groups[0]:
            ax.axhline(groups[0][ou_key], color=C_OU, linestyle=":", linewidth=1.5,
                       label="OU Linear" if ax == axes[0] else None)

        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in Ns], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.95, edgecolor="gray")
    fig.suptitle("Risk-Adjusted Metrics by Truncation Level ($H = 0.5$)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(out_dir, "04_risk_metrics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_learning_curves(curves, Ns, archs, out_dir):
    n_rows = len(archs)
    n_cols = len(Ns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows),
                              sharex=True)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for i, arch in enumerate(archs):
        for j, N in enumerate(Ns):
            ax = axes[i, j]
            sub = [c for c in curves if c["N"] == N and c["arch"] == arch]
            all_val = []
            common_e = None
            for c in sub:
                mask = ~np.isnan(c["val_j"])
                e = c["epochs"][mask]
                v = c["val_j"][mask]
                if len(e) > 0:
                    ax.plot(e, v, alpha=0.3, linewidth=1)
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
                ax.set_ylabel(f"{ARCH_LABEL[arch]}\nVal $J$")
            if i == n_rows - 1:
                ax.set_xlabel("Epoch")
            ax.grid(alpha=0.2)

    fig.suptitle("Learning Curves (thin: individual seeds, bold: mean)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(out_dir, "05_learning_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_arch_comparison(groups, Ns, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for N in Ns:
        g_lin = next((g for g in groups if g["N"] == N and g["arch"] == "alin"), None)
        g_dnn = next((g for g in groups if g["N"] == N and g["arch"] == "adnn"), None)
        if g_lin and g_dnn:
            ax.scatter(g_lin["J_mean"], g_dnn["J_mean"], s=120, zorder=5,
                       label=f"$N={N}$")
            ax.errorbar(g_lin["J_mean"], g_dnn["J_mean"],
                        xerr=g_lin["J_std"], yerr=g_dnn["J_std"],
                        fmt="none", color="gray", alpha=0.4, capsize=3)

    lims = ax.get_xlim()
    ax.plot([0, max(lims)], [0, max(lims)], "k--", alpha=0.3, label="$A_{\\mathrm{lin}} = A_{\\mathrm{dnn}}$")
    ax.set_xlabel(f"{ARCH_LABEL['alin']} mean $\\hat{{J}}$")
    ax.set_ylabel(f"{ARCH_LABEL['adnn']} mean $\\hat{{J}}$")
    ax.set_title("Architecture Comparison: Linear vs DNN\n"
                  "Points above diagonal $\\Rightarrow$ DNN outperforms")
    ax.grid(alpha=0.3)
    ax.legend(framealpha=0.95, edgecolor="gray")
    fig.tight_layout()
    path = os.path.join(out_dir, "06_arch_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def plot_mdd_boxplot(records, Ns, archs, out_dir):
    fig, ax = plt.subplots(figsize=(11, 5))
    data = []
    labels = []
    colors = []
    for N in Ns:
        for arch in archs:
            recs = [r for r in records if r["N"] == N and r["arch"] == arch]
            if recs:
                data.append([r["mean_mdd"] for r in recs])
                labels.append(f"N={N}\n{ARCH_LABEL[arch]}")
                colors.append(ARCH_COLOR[arch])

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)

    ax.set_ylabel("Mean Max Drawdown")
    ax.set_title("Distribution of Mean MDD Across Seeds ($H = 0.5$)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "07_mdd_boxplot.png")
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

def theory_narrative(groups, records):
    # Best per arch
    best = {}
    for arch in ["alin", "adnn"]:
        g = [x for x in groups if x["arch"] == arch]
        if g:
            best[arch] = max(g, key=lambda x: x["J_mean"])

    j_ric = groups[0]["J_Riccati"]
    j_ou = groups[0]["J_OU"]

    lines = []
    lines.append("PREDICTION P1: MARKOVIAN RECOVERY (H = 0.5)")
    lines.append("=" * 55)
    lines.append("")
    lines.append(f"HJB Riccati optimum: J* = {j_ric:.6f}")
    lines.append(f"OU Linear baseline:  J  = {j_ou:.6f}")
    lines.append("")

    for arch in ["alin", "adnn"]:
        if arch in best:
            b = best[arch]
            label = "A_lin" if arch == "alin" else "A_dnn"
            lines.append(f"Best {label}: N={b['N']}, J = {b['J_mean']:.6f} "
                         f"(gap = {b['gap_pct']:.1f}%)")

    lines.append("")

    # N-by-N progression for adnn
    adnn_g = sorted([g for g in groups if g["arch"] == "adnn"], key=lambda g: g["N"])
    if adnn_g:
        lines.append("A_dnn progression by N:")
        for g in adnn_g:
            lines.append(f"  N={g['N']}: J = {g['J_mean']:.6f} "
                         f"(gap = {g['gap_pct']:.1f}%, "
                         f"delta vs OU = {g['delta_vs_OU']:+.6f})")

    lines.append("")
    lines.append("ASSESSMENT:")
    lines.append("-" * 40)

    # Check if J increases with N
    if len(adnn_g) >= 2:
        j_vals = [g["J_mean"] for g in adnn_g]
        monotone = all(j_vals[i] <= j_vals[i+1] for i in range(len(j_vals)-1))
        if monotone:
            lines.append("+ J increases monotonically with N (A_dnn) - consistent with theory.")
        else:
            lines.append("~ J does NOT increase monotonically with N (A_dnn).")

    # Check gap for best config
    if "adnn" in best:
        gap = best["adnn"]["gap_pct"]
        if gap < 5:
            lines.append(f"+ Best A_dnn recovers {100-gap:.1f}% of Riccati optimum - STRONG recovery.")
        elif gap < 20:
            lines.append(f"~ Best A_dnn recovers {100-gap:.1f}% of Riccati optimum - partial recovery.")
        else:
            lines.append(f"- Best A_dnn recovers only {100-gap:.1f}% of Riccati optimum - significant gap remains.")
            lines.append("  This may be due to: (a) insufficient training, (b) neural network capacity,")
            lines.append("  (c) the policy parameterisation not matching the quadratic Riccati form,")
            lines.append("  or (d) the optimizer finding a local minimum.")

    # Does all sig beat OU?
    all_beat_ou = all(g["delta_vs_OU"] > 0 for g in groups)
    if all_beat_ou:
        lines.append("+ ALL signature configs beat the OU Linear baseline.")
    else:
        losers = [g for g in groups if g["delta_vs_OU"] <= 0]
        lines.append(f"- {len(losers)} config(s) fail to beat OU baseline:")
        for g in losers:
            a = "A_lin" if g["arch"] == "alin" else "A_dnn"
            lines.append(f"    N={g['N']}, {a}: delta = {g['delta_vs_OU']:+.6f}")

    lines.append("")
    lines.append("PREDICTION P4: TRUNCATION-LEVEL SATURATION")
    lines.append("=" * 55)
    if len(adnn_g) >= 3:
        j3 = next((g["J_mean"] for g in adnn_g if g["N"] == 3), None)
        j4 = next((g["J_mean"] for g in adnn_g if g["N"] == 4), None)
        if j3 and j4:
            change = abs(j4 - j3) / max(abs(j3), 1e-10) * 100
            lines.append(f"N=3 to N=4 change: {change:.2f}%")
            if change < 5:
                lines.append("+ Performance stabilises at N>=3 - consistent with P4.")
            else:
                lines.append(f"~ Notable change from N=3 to N=4 ({change:.1f}%) - saturation not yet reached.")

    lines.append("")
    lines.append("ARCHITECTURE COMPARISON")
    lines.append("=" * 55)
    if "alin" in best and "adnn" in best:
        j_lin = best["alin"]["J_mean"]
        j_dnn = best["adnn"]["J_mean"]
        if j_dnn > j_lin:
            pct = (j_dnn - j_lin) / max(abs(j_lin), 1e-10) * 100
            lines.append(f"A_dnn outperforms A_lin by {pct:.1f}% at best N.")
            lines.append("This suggests the optimal Riccati policy has nonlinear")
            lines.append("structure that A_dnn can capture but A_lin cannot.")
        else:
            lines.append("A_lin matches or exceeds A_dnn at best N.")
            lines.append("The Riccati policy is linear in (z, q), so A_lin")
            lines.append("should suffice if features span the right space.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    results_dir = args.results_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading results from: {results_dir}")
    records = load_summaries(results_dir)
    curves = load_curves(results_dir)
    print(f"  Loaded {len(records)} summary files, {len(curves)} training curves")

    if not records:
        raise RuntimeError("No summary.json files found!")

    Ns = sorted(set(r["N"] for r in records))
    archs = sorted(set(r["arch"] for r in records))
    groups = group_stats(records, Ns, archs)

    print(f"  N values: {Ns}")
    print(f"  Architectures: {archs}")
    print(f"  Groups: {len(groups)}")

    # --- Generate plots ---
    print("Generating plots...")
    plots = []
    fig1, p1 = plot_j_vs_n(groups, Ns, archs, out_dir)
    plots.append((fig1, p1))
    fig2, p2 = plot_relative_gap(groups, Ns, archs, out_dir)
    plots.append((fig2, p2))
    fig3, p3 = plot_ewt_turnover(groups, Ns, archs, out_dir)
    plots.append((fig3, p3))
    fig4, p4 = plot_risk_metrics(groups, records, Ns, archs, out_dir)
    plots.append((fig4, p4))
    fig5, p5 = plot_learning_curves(curves, Ns, archs, out_dir)
    plots.append((fig5, p5))
    fig6, p6 = plot_arch_comparison(groups, Ns, out_dir)
    plots.append((fig6, p6))
    fig7, p7 = plot_mdd_boxplot(records, Ns, archs, out_dir)
    plots.append((fig7, p7))

    for _, p in plots:
        print(f"  Saved: {p}")

    # --- Build tables ---
    # Table 1: Main performance
    t1_cols = ["N", "Arch", "J (mean±std)", "E[W_T]", "E[Q_T²]",
               "Turnover", "Gap to Riccati (%)"]
    t1_data = []
    for g in sorted(groups, key=lambda x: (x["N"], x["arch"])):
        a = "A_lin" if g["arch"] == "alin" else "A_dnn"
        t1_data.append([
            str(g["N"]), a,
            f"{g['J_mean']:.6f} ± {g['J_std']:.6f}",
            f"{g['E_WT_mean']:.6f}",
            f"{g['E_QT2_mean']:.6f}",
            f"{g['turnover_mean']:.3f}",
            f"{g['gap_pct']:.1f}%",
        ])

    # Table 2: Risk metrics
    t2_cols = ["N", "Arch", "Sharpe", "Sortino", "Calmar",
               "Mean MDD", "Q95 MDD"]
    t2_data = []
    for g in sorted(groups, key=lambda x: (x["N"], x["arch"])):
        a = "A_lin" if g["arch"] == "alin" else "A_dnn"
        t2_data.append([
            str(g["N"]), a,
            f"{g['sharpe_mean']:.3f}",
            f"{g['sortino_mean']:.3f}",
            f"{g['calmar_mean']:.3f}",
            f"{g['mean_mdd_mean']:.6f}",
            f"{g['q95_mdd_mean']:.6f}",
        ])

    # Table 3: Baseline comparison (use first group's baseline values)
    r0 = records[0]
    best_alin = max([g for g in groups if g["arch"] == "alin"],
                     key=lambda x: x["J_mean"], default=None)
    best_adnn = max([g for g in groups if g["arch"] == "adnn"],
                     key=lambda x: x["J_mean"], default=None)
    t3_cols = ["Strategy", "J_test", "E[W_T]", "Sharpe", "Turnover"]
    t3_data = [
        ["HJB Riccati", f"{r0['J_Riccati']:.6f}", f"{r0['E_WT_Riccati']:.6f}",
         "N/A", f"{r0['turnover_Riccati']:.3f}"],
        ["OU Linear", f"{r0['J_OU']:.6f}", f"{r0['E_WT_OU']:.6f}",
         f"{r0['sharpe_OU']:.3f}", f"{r0['turnover_OU']:.3f}"],
    ]
    if best_alin:
        t3_data.append([
            f"Best A_lin (N={best_alin['N']})",
            f"{best_alin['J_mean']:.6f}", f"{best_alin['E_WT_mean']:.6f}",
            f"{best_alin['sharpe_mean']:.3f}", f"{best_alin['turnover_mean']:.3f}",
        ])
    if best_adnn:
        t3_data.append([
            f"Best A_dnn (N={best_adnn['N']})",
            f"{best_adnn['J_mean']:.6f}", f"{best_adnn['E_WT_mean']:.6f}",
            f"{best_adnn['sharpe_mean']:.3f}", f"{best_adnn['turnover_mean']:.3f}",
        ])

    # --- Theory narrative ---
    narrative = theory_narrative(groups, records)
    print("\n" + narrative)

    # --- Write CSV summaries ---
    csv_path = os.path.join(out_dir, "summary_grouped.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0].keys()))
        w.writeheader()
        w.writerows(groups)
    print(f"  CSV: {csv_path}")

    csv_long = os.path.join(out_dir, "summary_individual.csv")
    with open(csv_long, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in records[0].keys() if k != "path"])
        w.writeheader()
        for r in records:
            w.writerow({k: v for k, v in r.items() if k != "path"})
    print(f"  CSV: {csv_long}")

    # --- Compile PDF ---
    pdf_path = os.path.join(out_dir, "riccati_analysis_report.pdf")
    print(f"Compiling PDF: {pdf_path}")

    with PdfPages(pdf_path) as pdf:
        # Title page
        title_text = (
            f"Riccati HJB Benchmark Analysis\n\n"
            f"Run: {os.path.basename(results_dir)}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"Configuration:\n"
            f"  H = 0.5 (Markovian case)\n"
            f"  Level 1 (constant coefficients)\n"
            f"  eta = 0.001, c = 0\n"
            f"  Architectures: A_lin, A_dnn\n"
            f"  N = {Ns}\n"
            f"  Seeds: 5 per config\n"
            f"  Total runs: {len(records)}\n"
        )
        add_text_page(pdf, title_text, "")

        # Tables
        add_table_page(pdf, t1_data, t1_cols, "Table 1: Main Performance Results")
        add_table_page(pdf, t2_data, t2_cols, "Table 2: Risk-Adjusted Metrics")
        add_table_page(pdf, t3_data, t3_cols, "Table 3: Strategy Comparison (Best Configs)")

        # Plots - re-create since originals were closed
        fig1, _ = plot_j_vs_n(groups, Ns, archs, out_dir)
        add_plot_page(pdf, fig1)
        fig2, _ = plot_relative_gap(groups, Ns, archs, out_dir)
        add_plot_page(pdf, fig2)
        fig3, _ = plot_ewt_turnover(groups, Ns, archs, out_dir)
        add_plot_page(pdf, fig3)
        fig4, _ = plot_risk_metrics(groups, records, Ns, archs, out_dir)
        add_plot_page(pdf, fig4)
        fig5, _ = plot_learning_curves(curves, Ns, archs, out_dir)
        add_plot_page(pdf, fig5)
        fig6, _ = plot_arch_comparison(groups, Ns, out_dir)
        add_plot_page(pdf, fig6)
        fig7, _ = plot_mdd_boxplot(records, Ns, archs, out_dir)
        add_plot_page(pdf, fig7)

        # Theory narrative
        add_text_page(pdf, narrative, "Theory Check: Predictions vs Results")

    print(f"\nDone! Report: {pdf_path}")


if __name__ == "__main__":
    main()
