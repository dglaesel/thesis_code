#!/bin/bash
# find_t1_multiscale.sh — Find and audit all T1 multi-scale signature results on HPC.
#
# Searches for summary.json files in runs directories, checks windows field,
# groups by run_id, and reports which is the most recent complete set.
#
# Usage:  bash scripts/slurm/find_t1_multiscale.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

SEP="════════════════════════════════════════════════════════════════════════"

echo "${SEP}"
echo " T1 MULTI-SCALE SIGNATURE RESULTS AUDIT  $(date)"
echo "${SEP}"

# Search all runs directories for T1 L1 sig results (not LSTM, not T2)
echo ""
echo "=== Searching for all summary.json in runs directories ==="

# Find all candidate directories
RUNS_DIRS=$(find results/phase2/runs -maxdepth 1 -type d 2>/dev/null | sort)
if [ -z "${RUNS_DIRS}" ]; then
    echo "  No results/phase2/runs/ directories found"
    exit 1
fi

for RUN_DIR in ${RUNS_DIRS}; do
    RUN_ID=$(basename "${RUN_DIR}")
    if [ "${RUN_ID}" = "runs" ]; then continue; fi

    # Check for T1 L1 results (no tier_T2 in path)
    T1_SUMMARIES=$(find "${RUN_DIR}/level_L1" -name "summary.json" -not -path "*/arch_alstm/*" 2>/dev/null)
    N_T1=$(echo "${T1_SUMMARIES}" | grep -c "." 2>/dev/null || echo 0)

    if [ "${N_T1}" -eq 0 ]; then continue; fi

    echo ""
    echo "────────────────────────────────────────────────────────────────────────"
    echo " RUN_ID: ${RUN_ID}  (${N_T1} T1 L1 sig summaries)"
    echo "────────────────────────────────────────────────────────────────────────"

    # Sample one to check windows and config
    SAMPLE=$(echo "${T1_SUMMARIES}" | head -1)
    python3 -c "
import json
with open('${SAMPLE}') as f:
    d = json.load(f)
print(f'  windows:         {d.get(\"windows\")}')
print(f'  n_feature_groups:{d.get(\"n_feature_groups\")}')
print(f'  policy_input_dim:{d.get(\"policy_input_dim\")}')
print(f'  total_epochs:    {d.get(\"total_epochs\")}')
print(f'  split_mode:      {d.get(\"split_mode\")}')
print(f'  hidden:          {d.get(\"hidden\")}')
print(f'  tier:            {d.get(\"tier\", \"T1\")}')
print(f'  level:           {d.get(\"level\")}')
" 2>/dev/null

    # Count by arch, H, N
    python3 -c "
import json, glob, os
from collections import defaultdict

summaries = '''${T1_SUMMARIES}'''.strip().split('\n')
summaries = [s for s in summaries if s]

by_combo = defaultdict(set)
dates = []

for s in summaries:
    with open(s) as f:
        d = json.load(f)
    arch = d.get('arch', '?')
    h = str(d.get('H', '?'))
    n = str(d.get('N', '?'))
    seed = d.get('seed', '?')
    by_combo[(arch, h, n)].add(seed)

    # File modification time as proxy for run date
    mtime = os.path.getmtime(s)
    dates.append(mtime)

import time
if dates:
    oldest = time.strftime('%Y-%m-%d %H:%M', time.localtime(min(dates)))
    newest = time.strftime('%Y-%m-%d %H:%M', time.localtime(max(dates)))
    print(f'  Date range:      {oldest} to {newest}')

# Check completeness
n_complete = 0
n_missing = 0
expected = [(a, h, n) for a in ['alin','adnn'] for h in ['0.125','0.25','0.375','0.5','0.75'] for n in ['1','2','3','4']]
for key in expected:
    seeds = by_combo.get(key, set())
    if len(seeds) == 5:
        n_complete += 1
    else:
        n_missing += 1
        if len(seeds) > 0:
            print(f'  PARTIAL: {key} has seeds {sorted(seeds)}')
        # Don't print fully missing combos unless few

print(f'  Complete combos: {n_complete}/40 (each = 5 seeds)')
if n_missing > 0:
    print(f'  Missing/partial: {n_missing}/40')

# Show test_J for DNN N=4 (the key comparison number)
print()
print(f'  DNN N=4 test_J by H (5-seed mean):')
import statistics
for h in ['0.125', '0.25', '0.375', '0.5', '0.75']:
    seeds = by_combo.get(('adnn', h, '4'), set())
    if not seeds:
        print(f'    H={h}: NOT FOUND')
        continue
    vals = []
    for s in summaries:
        with open(s) as f:
            d = json.load(f)
        if d.get('arch') == 'adnn' and str(d.get('N')) == '4' and str(d.get('H')) == h:
            j = d.get('test_metrics', {}).get('J')
            if j is not None:
                vals.append(j)
    if vals:
        # Deduplicate: should be exactly 5 (one per seed)
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0
        print(f'    H={h}: {m:.4f} +/- {s:.4f} (n={len(vals)}, seeds={sorted(by_combo.get((\"adnn\", h, \"4\"), set()))})')
" 2>/dev/null
done

# Also check for T2 L1 results
echo ""
echo "${SEP}"
echo " T2 RESULTS (for reference)"
echo "${SEP}"

for RUN_DIR in ${RUNS_DIRS}; do
    RUN_ID=$(basename "${RUN_DIR}")
    if [ "${RUN_ID}" = "runs" ]; then continue; fi

    T2_SUMMARIES=$(find "${RUN_DIR}/tier_T2/level_L1" -name "summary.json" -not -path "*/arch_alstm/*" 2>/dev/null | wc -l)
    if [ "${T2_SUMMARIES}" -gt 0 ]; then
        SAMPLE=$(find "${RUN_DIR}/tier_T2/level_L1" -name "summary.json" -not -path "*/arch_alstm/*" 2>/dev/null | head -1)
        WIN=$(python3 -c "import json; d=json.load(open('${SAMPLE}')); print(d.get('windows'))" 2>/dev/null)
        echo "  RUN_ID=${RUN_ID}: ${T2_SUMMARIES} T2 L1 sig summaries (windows=${WIN})"
    fi
done

echo ""
echo "[find_t1_multiscale] done $(date)"
