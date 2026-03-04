#!/bin/bash
# Collect all completed main Tier 2 training results into a single CSV.
# Usage: bash scripts/slurm/collect_tier2_results.sh [RUN_ID]
#
# Output: results/tier2_results_summary.csv
# Download and open in Python/pandas/Excel for analysis.

RUN_ID=${1:-20260301_141024}
export BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"
export OUT="results/tier2_results_summary_${RUN_ID}.csv"

export H_LIST="0.125 0.25 0.375 0.5 0.75"
export N_LIST="1 2 3 4"
export SEED_LIST="0 1 2 3 4"
export ARCH_LIST="alin adnn"

echo "[collect] Scanning ${BASE} ..."

python3 << 'PYEOF'
import json, csv, os, sys

base = os.environ.get("BASE", "")
out = os.environ.get("OUT", "")
h_list = os.environ.get("H_LIST", "").split()
n_list = os.environ.get("N_LIST", "").split()
seed_list = os.environ.get("SEED_LIST", "").split()
arch_list = os.environ.get("ARCH_LIST", "").split()

def h_dir(h):
    return "H_" + h.replace(".", "p")

rows = []

for arch in arch_list:
    expected_ep = 1500 if arch == "alin" else 1560
    for H in h_list:
        hd = h_dir(H)
        for N in n_list:
            for S in seed_list:
                d = os.path.join(base, hd, f"seed_{S}", "integrator_exact", f"N_{N}", f"arch_{arch}")
                sf = os.path.join(d, "summary.json")
                if not os.path.isfile(sf):
                    continue
                try:
                    with open(sf) as f:
                        s = json.load(f)
                except Exception:
                    continue

                ep = s.get("total_epochs", 0)
                if ep != expected_ep:
                    continue

                tm = s.get("test_metrics", {})
                vm = s.get("val_metrics", {})
                trm = s.get("train_metrics", {})
                bl = s.get("baselines", {})
                rm = s.get("risk_metrics", {})

                row = {
                    "arch": arch,
                    "N": int(N),
                    "H": float(H),
                    "seed": int(S),
                    "total_epochs": ep,
                    "elapsed_h": round(s.get("elapsed_seconds", 0) / 3600, 2),
                    # Policy metrics
                    "test_J": tm.get("J"),
                    "val_J": vm.get("J"),
                    "train_J": trm.get("J"),
                    "best_val_J": s.get("best_val_J"),
                    "test_E_WT": tm.get("E_WT"),
                    "test_E_QT2": tm.get("E_QT2"),
                    "test_turnover": tm.get("turnover"),
                    # Risk metrics (policy)
                    "sharpe": rm.get("policy", {}).get("sharpe"),
                    "sortino": rm.get("policy", {}).get("sortino"),
                    "calmar": rm.get("policy", {}).get("calmar"),
                    "mean_mdd": rm.get("policy", {}).get("mean_mdd"),
                    # Baselines
                    "notrade_J": bl.get("NoTrade_test", {}).get("J"),
                    "buyhold_J": bl.get("BuyHold_test", {}).get("J"),
                    "ou_lin_J": bl.get("OU_linear", {}).get("J_test"),
                    "ou_lin_cz": bl.get("OU_linear", {}).get("cz"),
                    "ou_lin_cq": bl.get("OU_linear", {}).get("cq"),
                    "zscore_J": bl.get("ZScore", {}).get("J_test"),
                    "zscore_entry": bl.get("ZScore", {}).get("entry"),
                    "zscore_exit": bl.get("ZScore", {}).get("exit"),
                    # Baseline risk
                    "ou_sharpe": rm.get("OU_linear", {}).get("sharpe"),
                    "zs_sharpe": rm.get("ZScore", {}).get("sharpe"),
                    # Meta
                    "n_train": s.get("n_train"),
                    "n_val": s.get("n_val"),
                    "n_test": s.get("n_test"),
                    "input_dim": s.get("policy_input_dim"),
                }
                rows.append(row)

rows.sort(key=lambda r: (r["arch"], r["N"], r["H"], r["seed"]))

if not rows:
    print("[collect] No completed results found.")
    sys.exit(0)

fieldnames = list(rows[0].keys())
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

print(f"[collect] {len(rows)} results written to {out}")
print()

# Quick summary table
print(f"  {'arch':<6s} {'N':<4s} {'done':<6s} {'test_J':>10s} {'sharpe':>8s} {'ou_lin_J':>10s} {'zscore_J':>10s}")
print(f"  {'----':<6s} {'--':<4s} {'----':<6s} {'------':>10s} {'------':>8s} {'--------':>10s} {'--------':>10s}")

for arch in ["alin", "adnn"]:
    for n in [1, 2, 3, 4]:
        subset = [r for r in rows if r["arch"] == arch and r["N"] == n]
        if not subset:
            print(f"  {arch:<6s} {n:<4d} {'0/25':<6s}")
            continue
        cnt = len(subset)
        avg_j = sum(r["test_J"] for r in subset) / cnt
        avg_sh = sum(r["sharpe"] for r in subset if r["sharpe"] is not None) / max(1, sum(1 for r in subset if r["sharpe"] is not None))
        avg_ou = sum(r["ou_lin_J"] for r in subset if r["ou_lin_J"] is not None) / max(1, sum(1 for r in subset if r["ou_lin_J"] is not None))
        avg_zs = sum(r["zscore_J"] for r in subset if r["zscore_J"] is not None) / max(1, sum(1 for r in subset if r["zscore_J"] is not None))
        print(f"  {arch:<6s} {n:<4d} {cnt:>2d}/25  {avg_j:>10.4f} {avg_sh:>8.4f} {avg_ou:>10.4f} {avg_zs:>10.4f}")

# Per-H averages
print()
print(f"  {'H':<8s} {'done':<6s} {'avg_test_J':>12s} {'avg_sharpe':>12s} {'vs_ou':>10s} {'vs_zs':>10s}")
print(f"  {'-----':<8s} {'----':<6s} {'----------':>12s} {'----------':>12s} {'-----':>10s} {'-----':>10s}")

for h in [0.125, 0.25, 0.375, 0.5, 0.75]:
    subset = [r for r in rows if abs(r["H"] - h) < 1e-6]
    if not subset:
        print(f"  {h:<8.3f} {'0':<6s}")
        continue
    cnt = len(subset)
    avg_j = sum(r["test_J"] for r in subset) / cnt
    avg_sh = sum(r["sharpe"] for r in subset if r["sharpe"] is not None) / max(1, sum(1 for r in subset if r["sharpe"] is not None))
    avg_ou = sum(r["ou_lin_J"] for r in subset if r["ou_lin_J"] is not None) / max(1, sum(1 for r in subset if r["ou_lin_J"] is not None))
    avg_zs = sum(r["zscore_J"] for r in subset if r["zscore_J"] is not None) / max(1, sum(1 for r in subset if r["zscore_J"] is not None))
    diff_ou = avg_j - avg_ou if avg_ou else 0
    diff_zs = avg_j - avg_zs if avg_zs else 0
    print(f"  {h:<8.3f} {cnt:>2d}/40  {avg_j:>12.4f} {avg_sh:>12.4f} {diff_ou:>+10.4f} {diff_zs:>+10.4f}")

PYEOF

echo ""
echo "[collect] CSV: ${OUT}"
echo "[collect] Download: scp $(hostname):$(pwd)/${OUT} ."
