#!/bin/bash
# find_t1_multiscale.sh — Find ALL T1 signature results on HPC.
# Searches broadly, reports windows field, completeness, and test_J.
#
# Usage:  bash scripts/slurm/find_t1_multiscale.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "================================================================"
echo " T1 SIGNATURE RESULTS AUDIT  $(date)"
echo "================================================================"

# Step 1: Find ALL summary.json files under results/phase2/runs that are
#         T1 L1 sig (not LSTM, not T2)
echo ""
echo "--- Scanning results/phase2/runs for T1 L1 sig summaries ---"

TMPFILE=$(mktemp)
find results/phase2/runs -name "summary.json" \
    -path "*/level_L1/*" \
    -not -path "*/arch_alstm/*" \
    -not -path "*/tier_T2/*" \
    2>/dev/null > "${TMPFILE}"

TOTAL=$(wc -l < "${TMPFILE}")
echo "  Found ${TOTAL} summary.json files"

if [ "${TOTAL}" -eq 0 ]; then
    echo "  Nothing found."
    rm -f "${TMPFILE}"
    exit 0
fi

# Step 2: Use python to analyze all of them
python3 << PYEOF
import json, os, time, statistics
from collections import defaultdict

with open("${TMPFILE}") as f:
    all_files = [line.strip() for line in f if line.strip()]

print(f"  Parsing {len(all_files)} files...")

# Group by (run_id, windows_key)
# run_id = first path component after results/phase2/runs/
groups = defaultdict(list)

for path in all_files:
    parts = path.replace(os.sep, "/").split("/")
    # results/phase2/runs/RUN_ID/level_L1/...
    try:
        runs_idx = parts.index("runs")
        run_id = parts[runs_idx + 1]
    except (ValueError, IndexError):
        run_id = "unknown"

    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        continue

    win = d.get("windows")
    win_key = str(win) if win else "prefix_only"
    groups[(run_id, win_key)].append((path, d))

print(f"  Found {len(groups)} distinct (run_id, windows) groups")
print()

# Step 3: Report each group
for (run_id, win_key), items in sorted(groups.items()):
    print("=" * 70)
    print(f" RUN_ID: {run_id}")
    print(f" Windows: {win_key}")
    print(f" Summaries: {len(items)}")
    print("=" * 70)

    # File dates
    mtimes = [os.path.getmtime(p) for p, _ in items]
    oldest = time.strftime("%Y-%m-%d %H:%M", time.localtime(min(mtimes)))
    newest = time.strftime("%Y-%m-%d %H:%M", time.localtime(max(mtimes)))
    print(f"  Created: {oldest} to {newest}")

    # Sample config
    _, sample = items[0]
    for field in ["n_feature_groups", "policy_input_dim", "total_epochs",
                   "hidden", "split_mode", "tier"]:
        print(f"  {field}: {sample.get(field)}")

    # Completeness check
    by_combo = defaultdict(set)
    by_h_n4 = defaultdict(list)

    for path, d in items:
        arch = d.get("arch", "?")
        h = str(d.get("H", "?"))
        n = str(d.get("N", "?"))
        seed = d.get("seed", "?")
        by_combo[(arch, h, n)].add(seed)

        if arch == "adnn" and n == "4":
            j = d.get("test_metrics", {}).get("J")
            if j is None:
                j = d.get("test_J")
            if j is not None:
                by_h_n4[h].append(j)

    expected = [(a, h, n)
                for a in ["alin", "adnn"]
                for h in ["0.125", "0.25", "0.375", "0.5", "0.75"]
                for n in ["1", "2", "3", "4"]]

    complete = sum(1 for k in expected if len(by_combo.get(k, set())) == 5)
    partial = sum(1 for k in expected if 0 < len(by_combo.get(k, set())) < 5)
    missing = sum(1 for k in expected if len(by_combo.get(k, set())) == 0)

    print(f"  Completeness: {complete}/40 complete, {partial} partial, {missing} missing")

    # DNN N=4 results
    if by_h_n4:
        print()
        print("  DNN N=4 test_J:")
        for h in ["0.125", "0.25", "0.375", "0.5", "0.75"]:
            vals = by_h_n4.get(h, [])
            if vals:
                m = statistics.mean(vals)
                s = statistics.stdev(vals) if len(vals) > 1 else 0
                print(f"    H={h}: {m:.4f} +/- {s:.4f} (n={len(vals)})")
            else:
                print(f"    H={h}: -")
    print()

# Also search outside results/phase2/runs
print("=" * 70)
print(" ALSO CHECKING: other directories")
print("=" * 70)

other_dirs = [
    "results/phase2/runs_ms",
    "results/phase2/runs_multiscale",
    "results/multiscale",
]
for d in other_dirs:
    if os.path.isdir(d):
        n = 0
        for root, dirs, files in os.walk(d):
            n += files.count("summary.json")
        if n > 0:
            print(f"  {d}: {n} summaries FOUND")
    else:
        print(f"  {d}: does not exist")

# Check if there's a feature dir with multi-scale features
print()
print("  Feature dirs with windowed logsig files:")
import glob
for feat_run in glob.glob("results/phase2/features/*/level_L1/H_0p125/seed_0/integrator_exact"):
    run_id = feat_run.split("/")[3]
    has_window = any(
        os.path.exists(os.path.join(feat_run, f))
        for f in ["pool_logsig_N4_w5_fp32.npy", "norm_stats_w5_N4.npz",
                   "pool_logsig_N4_w20_fp32.npy"]
    )
    has_prefix = os.path.exists(os.path.join(feat_run, "pool_logsig_N4_fp32.npy"))
    print(f"    {run_id}: prefix={'yes' if has_prefix else 'no'}, windowed={'yes' if has_window else 'no'}")

PYEOF

rm -f "${TMPFILE}"
echo "[find_t1_multiscale] done $(date)"
