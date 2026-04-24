#!/bin/bash
# check_petro_lstm.sh — Check petroleum LSTM benchmark completion.
#
# Usage:  bash scripts/slurm/check_petro_lstm.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "================================================================"
echo " PETRO LSTM BENCHMARK STATUS  $(date)"
echo "================================================================"

python3 << 'PYEOF'
import json, glob, os, statistics, time
from collections import defaultdict

RUNS_ROOT = "results/phase2/runs_qmax"
CONFIG_DIR = "config/petroleum_qmax_configs"
N_GRID = 50
N_SEEDS = 3

def format_h(h):
    s = f"{float(h):.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")

# Read H for each grid point from config
gp_H = {}
for idx in range(N_GRID):
    cfg = os.path.join(CONFIG_DIR, f"gp_{idx:03d}.yaml")
    if os.path.exists(cfg):
        with open(cfg) as f:
            for line in f:
                if "H_grid_point" in line:
                    gp_H[idx] = float(line.split(":")[1].strip())
                    break

n_ok = 0
n_fail = 0
by_gp = defaultdict(list)

print(f"{'gp':>4s} {'seed':>5s} {'H':>8s} {'test_J':>10s} {'test_W':>10s} {'elapsed':>9s} {'status':>8s}")
print("-" * 60)

for idx in range(N_GRID):
    h = gp_H.get(idx, 0.5)
    h_tag = format_h(h)
    for seed in range(N_SEEDS):
        task_id = idx * N_SEEDS + seed
        run_dir = f"{RUNS_ROOT}/petro_qm_gp{idx:03d}/tier_T2/level_L1/H_{h_tag}/seed_{seed}/integrator_exact/N_4/arch_alstm"
        summary = os.path.join(run_dir, "summary.json")

        if os.path.exists(summary):
            with open(summary) as f:
                d = json.load(f)
            j = d.get("test_J", 0)
            w = d.get("test_W", 0)
            e = d.get("elapsed_s", 0)
            print(f"{idx:>4d} {seed:>5d} {h:>8.4f} {j:>10.4f} {w:>10.4f} {e/3600:>8.1f}h {'OK':>8s}")
            n_ok += 1
            by_gp[idx].append(j)
        else:
            print(f"{idx:>4d} {seed:>5d} {h:>8.4f} {'':>10s} {'':>10s} {'':>9s} {'FAIL':>8s}")
            n_fail += 1

            # Find slurm output
            pattern = f"results/slurm/pt_lstm_*_{task_id}.out"
            outs = sorted(glob.glob(pattern), reverse=True)
            if outs:
                out_file = outs[0]
                with open(out_file) as f:
                    content = f.read()

                for field in ["State:", "Job Wall-clock time:", "Memory Utilized:", "CPU Efficiency:"]:
                    for line in content.split("\n"):
                        if field in line:
                            print(f"    {field} {line.split(field)[-1].strip()}")
                            break

                ep_lines = [l for l in content.split("\n") if "ep=" in l]
                if ep_lines:
                    print(f"    Last epoch: {ep_lines[-1].strip()}")
                else:
                    print(f"    No epoch output")

                err_file = out_file.replace(".out", ".err")
                if os.path.exists(err_file) and os.path.getsize(err_file) > 0:
                    with open(err_file) as f:
                        err = f.read().strip().split("\n")
                    print(f"    ERR: {err[-1]}")
            else:
                print(f"    No slurm output found for task {task_id}")

print()
print(f"  Complete: {n_ok}/150   Failed: {n_fail}/150")

if n_ok > 0:
    print()
    print("  Results by grid point (best seed test_J):")
    print(f"  {'gp':>4s} {'H':>8s} {'n':>3s} {'best_J':>10s} {'mean_J':>10s}")
    print("  " + "-" * 40)

    best_vals = []
    for idx in sorted(by_gp.keys()):
        vals = by_gp[idx]
        h = gp_H.get(idx, 0)
        best = max(vals)
        mean = statistics.mean(vals)
        best_vals.append(best)
        print(f"  {idx:>4d} {h:>8.4f} {len(vals):>3d} {best:>10.4f} {mean:>10.4f}")

    if best_vals:
        print()
        print(f"  Overall: {len(by_gp)}/50 grid points with results")
        print(f"  Best J across all: {max(best_vals):.4f}")
        print(f"  Mean best-seed J: {statistics.mean(best_vals):.4f}")

PYEOF

echo ""
echo "[check_petro_lstm] done $(date)"
