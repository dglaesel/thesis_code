#!/bin/bash
# Fix petroleum: cancel stuck gate, check features, resubmit what's needed.
# Handles: Feller violations (skip degenerate grid points), missing features,
# and timed-out training tasks.
# Usage: bash scripts/slurm/fix_petro_missing.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

scancel 3917641 2>/dev/null || true
echo "Cancelled stuck gate job"

GRID_JSON="results/historical/petroleum/param_grid.json"
FEAT_ROOT="results/phase2/features"
RUNS_ROOT="results/phase2/runs_qmax"
TASKLIST="config/petroleum_qmax_tasklist.txt"

echo ""
echo "Checking all 150 petroleum tasks..."

FEAT_MISSING=""
TRAIN_MISSING=""

python3 -c "
import json, os

g = json.load(open('${GRID_JSON}'))
tasklist = open('${TASKLIST}').readlines()

feat_missing_gps = set()
train_missing_tasks = []

for task_idx, line in enumerate(tasklist):
    parts = line.strip().split()
    if len(parts) < 3: continue
    idx_str, H_str, seed_str = parts[0], parts[1], parts[2]
    H = float(H_str)
    seed = int(seed_str)
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')

    feat_dir = f'${FEAT_ROOT}/petro_qm_gp{idx_str}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact'
    has_z = os.path.exists(f'{feat_dir}/pool_Z_fp32.npy')
    has_logsig = os.path.exists(f'{feat_dir}/pool_logsig_N4_fp32.npy')
    has_train = os.path.exists(f'${RUNS_ROOT}/petro_qm_gp{idx_str}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/N_4/arch_adnn/summary.json')

    if not has_logsig:
        feat_missing_gps.add(int(idx_str))
        print(f'  FEAT MISSING: gp_{idx_str} seed={seed} (has_Z={has_z})')
    elif not has_train:
        train_missing_tasks.append(task_idx)
        print(f'  TRAIN MISSING: gp_{idx_str} seed={seed} (task_idx={task_idx})')

print()
if feat_missing_gps:
    print(f'FEAT_MISSING_GPS={\",\".join(str(g) for g in sorted(feat_missing_gps))}')
else:
    print('FEAT_MISSING_GPS=')
if train_missing_tasks:
    print(f'TRAIN_MISSING_TASKS={\",\".join(str(t) for t in train_missing_tasks)}')
else:
    print('TRAIN_MISSING_TASKS=')
print(f'N_FEAT_MISSING={len(feat_missing_gps)}')
print(f'N_TRAIN_MISSING={len(train_missing_tasks)}')
" > /tmp/petro_check.txt 2>&1

cat /tmp/petro_check.txt

# Parse results
eval $(grep "^FEAT_MISSING_GPS=" /tmp/petro_check.txt)
eval $(grep "^TRAIN_MISSING_TASKS=" /tmp/petro_check.txt)
eval $(grep "^N_FEAT_MISSING=" /tmp/petro_check.txt)
eval $(grep "^N_TRAIN_MISSING=" /tmp/petro_check.txt)

echo ""

if [ "$N_FEAT_MISSING" -gt 0 ] && [ -n "$FEAT_MISSING_GPS" ]; then
    echo "Submitting precompute for ${N_FEAT_MISSING} grid points: ${FEAT_MISSING_GPS}"
    echo "NOTE: If these are Feller-violation grid points, they will fail again."
    echo "      Check .err files after. Those grid points may need to be skipped."
    sbatch --array=${FEAT_MISSING_GPS} --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_precompute_array.sbatch
fi

if [ "$N_TRAIN_MISSING" -gt 0 ] && [ -n "$TRAIN_MISSING_TASKS" ]; then
    echo "Submitting ${N_TRAIN_MISSING} training tasks: ${TRAIN_MISSING_TASKS}"
    sbatch --array=${TRAIN_MISSING_TASKS} \
        --time=02:00:00 --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_train.sbatch
fi

if [ "$N_FEAT_MISSING" -eq 0 ] && [ "$N_TRAIN_MISSING" -eq 0 ]; then
    echo "All 150 petroleum tasks have features AND training results."
fi

echo "Done."
