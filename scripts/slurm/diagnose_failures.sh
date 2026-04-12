#!/bin/bash
# Diagnose specific job failures. Run on LOGIN NODE.
#
# Usage: bash scripts/slurm/diagnose_failures.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

banner "FAILURE DIAGNOSTICS — $(date)"

# =========================================================================
# PETROLEUM TRAINING (3914742) — 9 FAILED + 3 TIMEOUT
# =========================================================================
banner "PETROLEUM TRAINING FAILURES (job 3914742)"

echo ""
echo "--- FAILED tasks (exit code 1) ---"
for TASK_ID in $(sacct -j 3914742 --format=JobID,State -n 2>/dev/null | grep -E "^3914742_[0-9]+ " | grep FAILED | awk '{print $1}' | sed 's/3914742_//'); do
    echo ""
    echo "  === Task ${TASK_ID} ==="
    OUT="results/slurm/pt_qm_3914742_${TASK_ID}.out"
    ERR="results/slurm/pt_qm_3914742_${TASK_ID}.err"
    if [ -f "$OUT" ]; then
        echo "  .out (last 10 lines):"
        tail -10 "$OUT" | sed 's/^/    /'
    else
        echo "  .out: NOT FOUND"
    fi
    if [ -f "$ERR" ] && [ -s "$ERR" ]; then
        echo "  .err (last 10 lines):"
        tail -10 "$ERR" | sed 's/^/    /'
    fi
done

echo ""
echo "--- TIMEOUT tasks ---"
for TASK_ID in $(sacct -j 3914742 --format=JobID,State -n 2>/dev/null | grep -E "^3914742_[0-9]+ " | grep TIMEOUT | awk '{print $1}' | sed 's/3914742_//'); do
    echo ""
    echo "  === Task ${TASK_ID} ==="
    OUT="results/slurm/pt_qm_3914742_${TASK_ID}.out"
    if [ -f "$OUT" ]; then
        echo "  .out (last 5 lines):"
        tail -5 "$OUT" | sed 's/^/    /'
    fi
    # Check which grid point this was
    TASKLIST="config/petroleum_qmax_tasklist.txt"
    if [ -f "$TASKLIST" ]; then
        LINE=$(sed -n "$((TASK_ID + 1))p" "$TASKLIST")
        echo "  tasklist entry: ${LINE}"
    fi
done

# =========================================================================
# PETROLEUM: check which grid points are missing summary.json
# =========================================================================
banner "PETROLEUM: MISSING TRAINING RESULTS"

GRID_JSON="results/historical/petroleum/param_grid.json"
RUNS_ROOT="results/phase2/runs_qmax"
MISSING_PETRO=""
N_MISSING=0

python3 -c "
import json, os
g = json.load(open('${GRID_JSON}'))
runs_root = '${RUNS_ROOT}'
missing = []
found = 0
for gp in g['grid_points']:
    idx = f'{gp[\"idx\"]:03d}'
    H = gp['H']
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')
    for seed in [0, 1, 2]:
        run_dir = f'{runs_root}/petro_qm_gp{idx}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/N_4/arch_adnn'
        summary = os.path.join(run_dir, 'summary.json')
        if os.path.exists(summary):
            found += 1
        else:
            missing.append(f'  gp_{idx} H={H:.4f} seed={seed}')
print(f'Found: {found}/150')
print(f'Missing: {len(missing)}/150')
if missing:
    print()
    for m in missing:
        print(m)
"

# =========================================================================
# T2 SIG ADNN N=1 (3916772) — sacct showed 0, but might have completed
# =========================================================================
banner "T2 SIG ADNN N=1 INVESTIGATION (job 3916772)"

echo ""
echo "--- sacct for job 3916772 ---"
sacct -j 3916772 --format=JobID,State,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | head -30 || echo "  (no sacct data)"

echo ""
echo "--- Check .out files ---"
N_OUT=$(ls results/slurm/adnn_3916772_*.out 2>/dev/null | wc -l)
echo "  .out files found: ${N_OUT}"
if [ "$N_OUT" -gt 0 ]; then
    echo "  First .out:"
    FIRST_OUT=$(ls results/slurm/adnn_3916772_*.out 2>/dev/null | head -1)
    tail -15 "$FIRST_OUT" | sed 's/^/    /'
fi

echo ""
echo "--- Check actual N=1 adnn summary.json files ---"
N1_COUNT=$(find results/phase2/runs/20260301_141024/tier_T2/level_L1 -path "*/N_1/arch_adnn/summary.json" 2>/dev/null | wc -l)
echo "  N=1 adnn summary.json files: ${N1_COUNT} (expected 25)"
if [ "$N1_COUNT" -lt 25 ]; then
    echo "  Missing:"
    python3 -c "
import os
for H_tag in ['H_0p125', 'H_0p25', 'H_0p375', 'H_0p5', 'H_0p75']:
    for seed in range(5):
        p = f'results/phase2/runs/20260301_141024/tier_T2/level_L1/{H_tag}/seed_{seed}/integrator_exact/N_1/arch_adnn/summary.json'
        if not os.path.exists(p):
            print(f'  MISSING: {H_tag} seed={seed}')
"
fi

# Also check v_bar in a completed N=1 result
echo ""
echo "--- v_bar check (first completed N=1 adnn) ---"
FIRST_N1=$(find results/phase2/runs/20260301_141024/tier_T2/level_L1 -path "*/N_1/arch_adnn/summary.json" 2>/dev/null | head -1)
if [ -n "$FIRST_N1" ]; then
    python3 -c "
import json
d = json.load(open('${FIRST_N1}'))
print(f'  H={d.get(\"H\", \"?\")}  v_bar={d.get(\"v_bar\", \"?\")}  test_J={d.get(\"test_metrics\", {}).get(\"J\", \"?\")}')
print(f'  turnover={d.get(\"test_metrics\", {}).get(\"turnover\", \"?\")}')
"
else
    echo "  No N=1 adnn summary.json found"
fi

# =========================================================================
# EQUITIES: quick check of the OOM pattern
# =========================================================================
banner "EQUITIES TRAINING OOM PATTERN (job 3917138)"

echo ""
echo "--- States ---"
sacct -j 3917138 --format=JobID,State,Elapsed,MaxRSS -n 2>/dev/null | grep -E "^3917138_[0-9]+ " | awk '{print $2}' | sort | uniq -c | sort -rn | sed 's/^/  /'

echo ""
echo "--- MaxRSS of FAILED tasks (batch steps) ---"
sacct -j 3917138 --format=JobID,State,MaxRSS -n 2>/dev/null | grep -E "^3917138_[0-9]+\.b" | grep -v "CANCELLED" | sort -k3 -h | tail -10 | sed 's/^/  /'

echo ""
echo "[diagnose] completed $(date)"
