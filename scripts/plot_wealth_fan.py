"""Wealth fan chart: median + percentile bands for policy, OU-linear, Z-score.

Two-panel plot:
  Top:    Wealth W(t) fan chart with median, 25-75 and 10-90 percentile bands
  Bottom: Running drawdown fan chart (same bands)

Usage:
  python scripts/plot_wealth_fan.py --run-dir runs/<run_id>/level_L1/H_0p25/seed_0/...
  python scripts/plot_wealth_fan.py --run-dir runs/<run_id>/level_L1/H_0p25/seed_0/... --out fan.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wealth fan chart for policy vs baselines.")
    p.add_argument("--run-dir", type=str, required=True,
                    help="Path to run directory containing pathwise/ and summary.json.")
    p.add_argument("--out", type=str, default=None,
                    help="Output file path. Default: <run-dir>/wealth_fan.png")
    p.add_argument("--dpi", type=int, default=180)
    return p.parse_args()


def _load_paths(run_dir: str) -> dict[str, np.ndarray]:
    pw_dir = os.path.join(run_dir, "pathwise")
    return {
        "policy": np.load(os.path.join(pw_dir, "policy_W_path.npy")),
        "OU_linear": np.load(os.path.join(pw_dir, "ou_linear_W_path.npy")),
        "ZScore": np.load(os.path.join(pw_dir, "zscore_W_path.npy")),
    }


def _fan_stats(W_path: np.ndarray) -> dict[str, np.ndarray]:
    """Compute median and percentile bands along the path axis."""
    return {
        "median": np.median(W_path, axis=0),
        "p25": np.percentile(W_path, 25, axis=0),
        "p75": np.percentile(W_path, 75, axis=0),
        "p10": np.percentile(W_path, 10, axis=0),
        "p90": np.percentile(W_path, 90, axis=0),
    }


def _running_drawdown(W_path: np.ndarray) -> np.ndarray:
    """Per-path running drawdown: running_max - W."""
    running_max = np.maximum.accumulate(W_path, axis=1)
    return running_max - W_path


COLORS = {
    "policy": "#1f77b4",
    "OU_linear": "#ff7f0e",
    "ZScore": "#2ca02c",
}
LABELS = {
    "policy": "Signature policy",
    "OU_linear": "OU-linear",
    "ZScore": "Z-score",
}


def plot_fan(run_dir: str, out_path: str, dpi: int = 180) -> None:
    # Load summary for time grid
    with open(os.path.join(run_dir, "summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Reconstruct time grid from config
    # K and T come from the params used during training
    # W_path shape is (M, K+1), so K = ncols - 1
    paths = _load_paths(run_dir)
    K = paths["policy"].shape[1] - 1
    T = 1.0  # default; try to read from summary
    t_grid = np.linspace(0.0, T, K + 1)

    fig, (ax_w, ax_dd) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 2]})

    # --- Top panel: Wealth fan chart ---
    for key in ["policy", "OU_linear", "ZScore"]:
        stats = _fan_stats(paths[key])
        c = COLORS[key]
        ax_w.fill_between(t_grid, stats["p10"], stats["p90"], alpha=0.12, color=c)
        ax_w.fill_between(t_grid, stats["p25"], stats["p75"], alpha=0.25, color=c)
        ax_w.plot(t_grid, stats["median"], color=c, linewidth=1.5, label=LABELS[key])

    ax_w.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax_w.set_ylabel("Wealth $W(t)$")
    ax_w.set_title(
        f"Wealth fan chart — {summary['level']}, H={summary['H']}, N={summary['N']}, "
        f"seed={summary['seed']}, {summary['arch']}",
        fontsize=10,
    )
    ax_w.legend(loc="upper left", fontsize=8)

    # --- Bottom panel: Running drawdown fan chart ---
    for key in ["policy", "OU_linear", "ZScore"]:
        dd = _running_drawdown(paths[key])
        stats = _fan_stats(dd)
        c = COLORS[key]
        ax_dd.fill_between(t_grid, stats["p10"], stats["p90"], alpha=0.12, color=c)
        ax_dd.fill_between(t_grid, stats["p25"], stats["p75"], alpha=0.25, color=c)
        ax_dd.plot(t_grid, stats["median"], color=c, linewidth=1.5, label=LABELS[key])

    ax_dd.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Time $t$")
    ax_dd.legend(loc="upper left", fontsize=8)

    # Add risk metric annotations from summary
    rm = summary.get("risk_metrics", {})
    if rm:
        lines = []
        for key, label in LABELS.items():
            m = rm.get(key, {})
            if m:
                lines.append(
                    f"{label}: Sharpe={m.get('sharpe', 0):.2f}, "
                    f"MDD={m.get('mean_mdd', 0):.4f}, "
                    f"Sortino={m.get('sortino', 0):.2f}"
                )
        if lines:
            ax_dd.text(
                0.98, 0.97, "\n".join(lines),
                transform=ax_dd.transAxes, fontsize=7,
                verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_wealth_fan] saved: {out_path}")


def main() -> None:
    args = _parse_args()
    out_path = args.out or os.path.join(args.run_dir, "wealth_fan.png")
    plot_fan(args.run_dir, out_path, dpi=args.dpi)


if __name__ == "__main__":
    main()
