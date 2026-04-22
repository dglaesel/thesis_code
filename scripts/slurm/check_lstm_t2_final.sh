#!/bin/bash
# check_lstm_t2_final.sh — Fast T2 LSTM status check.
#
# Usage:  bash scripts/slurm/check_lstm_t2_final.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "================================================================"
echo " T2 LSTM FINAL STATUS  $(date)"
echo "================================================================"

# Do everything in one python call — no shell loops, no slow globs
python3 << 'PYEOF'
import json, glob, os, statistics
from collections import defaultdict

feat = "20260301_141024"
runs = "results/phase2/runs"
tasklist = "config/tier2_lstm_tasklist.txt"

H_vals = ["0.125", "0.25", "0.375", "0.5", "0.75"]
seeds = [0, 1, 2, 3, 4]

def format_h(h):
    s = f"{float(h):.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")

# Read tasklist for task index mapping
task_map = {}
with open(tasklist) as f:
    for i, line in enumerate(f):
        parts = line.strip().split()
        if len(parts) >= 3:
            task_map[(parts[0], parts[2])] = i

print(f"{'H':>8s} {'seed':>5s} {'test_J':>10s} {'test_W':>10s} {'elapsed':>9s} {'status':>8s}")
print("-" * 55)

n_ok = 0
n_fail = 0
by_h = defaultdict(list)

for h in H_vals:
    h_tag = format_h(h)
    for seed in seeds:
        run_dir = f"{runs}/{feat}/tier_T2/level_L1/H_{h_tag}/seed_{seed}/integrator_exact/N_4/arch_alstm"
        summary = os.path.join(run_dir, "summary.json")

        if os.path.exists(summary):
            with open(summary) as f:
                d = json.load(f)
            j = d.get("test_J", 0)
            w = d.get("test_W", 0)
            e = d.get("elapsed_s", 0)
            print(f"{h:>8s} {seed:>5d} {j:>10.4f} {w:>10.4f} {e/3600:>8.1f}h {'OK':>8s}")
            n_ok += 1
            by_h[h].append(j)
        else:
            print(f"{h:>8s} {seed:>5d} {'—':>10s} {'—':>10s} {'—':>9s} {'FAIL':>8s}")
            n_fail += 1

            # Find latest slurm output
            tidx = task_map.get((h, str(seed)), -1)
            if tidx >= 0:
                # Check most recent job's output
                pattern = f"results/slurm/lstm_t2_*_{tidx}.out"
                outs = sorted(glob.glob(pattern), reverse=True)
                if outs:
                    out_file = outs[0]
                    with open(out_file) as f:
                        content = f.read()

                    # Extract JOB FEEDBACK fields
                    for field in ["State:", "Job Wall-clock time:", "Memory Utilized:", "CPU Efficiency:"]:
                        for line in content.split("\n"):
                            if field in line:
                                val = line.split(field)[-1].strip()
                                print(f"    {field} {val}")
                                break

                    # Check for epoch output
                    ep_lines = [l for l in content.split("\n") if "ep=" in l]
                    if ep_lines:
                        print(f"    Last epoch: {ep_lines[-1].strip()}")
                    else:
                        print(f"    No epoch output (hung)")

                    # Check .err
                    err_file = out_file.replace(".out", ".err")
                    if os.path.exists(err_file) and os.path.getsize(err_file) > 0:
                        with open(err_file) as f:
                            err_lines = f.read().strip().split("\n")
                        print(f"    ERR: {err_lines[-1]}")

print()
print(f"  Complete: {n_ok}/25   Failed: {n_fail}/25")

if n_ok == 25:
    print()
    print("  ALL COMPLETE — Results by H:")
    print(f"  {'H':>8s} {'n':>3s} {'mean':>10s} {'std':>10s}")
    print("  " + "-" * 35)
    for h in sorted(by_h.keys(), key=float):
        vals = by_h[h]
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0
        print(f"  {h:>8s} {len(vals):>3d} {m:>10.4f} {s:>10.4f}")
elif n_ok > 0:
    print()
    print("  Partial results by H (completed seeds only):")
    print(f"  {'H':>8s} {'n':>3s} {'mean':>10s} {'std':>10s}")
    print("  " + "-" * 35)
    for h in sorted(by_h.keys(), key=float):
        vals = by_h[h]
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0
        print(f"  {h:>8s} {len(vals):>3d} {m:>10.4f} {s:>10.4f}")
PYEOF

echo ""
echo "[check_lstm_t2_final] done $(date)"
