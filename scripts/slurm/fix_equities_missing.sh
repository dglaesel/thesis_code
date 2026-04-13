#!/bin/bash
# Fix equities: find missing precompute features and training results,
# resubmit only what's needed.
# Usage: bash scripts/slurm/fix_equities_missing.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

GRID_JSON="results/equities/V_MA/15min/param_grid.json"
FEAT_ROOT="results/equities/V_MA/features"
RUNS_ROOT="results/equities/V_MA/runs_qmax"
TASKLIST="config/equities_qmax_precompute_tasklist.txt"

echo "Checking all 150 equities tasks..."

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

    feat_dir = f'${FEAT_ROOT}/eq_vma_qm_gp{idx_str}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact'
    has_prefix = os.path.exists(f'{feat_dir}/pool_logsig_N4_fp32.npy')
    has_windows = all(os.path.exists(f'{feat_dir}/pool_logsig_N4_w{w}_fp32.npy') for w in [12, 26, 130])
    has_logsig = has_prefix and has_windows
    has_train = os.path.exists(f'${RUNS_ROOT}/eq_vma_qm_gp{idx_str}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/N_4/arch_adnn/summary.json')

    if not has_logsig:
        feat_missing_gps.add(int(idx_str))
        print(f'  FEAT MISSING: gp_{idx_str} seed={seed}')
    elif not has_train:
        train_missing_tasks.append(task_idx)
        print(f'  TRAIN MISSING: gp_{idx_str} seed={seed} (task={task_idx})')

print()
if feat_missing_gps:
    print(f'FEAT_MISSING_GPS={\",\".join(str(g) for g in sorted(feat_missing_gps))}')
else:
    print('FEAT_MISSING_GPS=')
if train_missing_tasks:
    print(f'TRAIN_MISSING_TASKS={\",\".join(str(t) for t in train_missing_tasks)}')
else:
    print('TRAIN_MISSING_TASKS=')
print(f'N_FEAT={len(feat_missing_gps)}')
print(f'N_TRAIN={len(train_missing_tasks)}')
" > /tmp/eq_check.txt 2>&1

cat /tmp/eq_check.txt

eval $(grep "^FEAT_MISSING_GPS=" /tmp/eq_check.txt)
eval $(grep "^TRAIN_MISSING_TASKS=" /tmp/eq_check.txt)
eval $(grep "^N_FEAT=" /tmp/eq_check.txt)
eval $(grep "^N_TRAIN=" /tmp/eq_check.txt)

echo ""

if [ "$N_FEAT" -gt 0 ] && [ -n "$FEAT_MISSING_GPS" ]; then
    echo "Submitting precompute for ${N_FEAT} grid points: ${FEAT_MISSING_GPS}"
    sbatch --array=${FEAT_MISSING_GPS} --exclude=uc3n001 \
        scripts/slurm/equities_qmax_precompute_array.sbatch
fi

if [ "$N_TRAIN" -gt 0 ] && [ -n "$TRAIN_MISSING_TASKS" ]; then
    echo "Submitting ${N_TRAIN} training tasks: ${TRAIN_MISSING_TASKS}"
    sbatch --array=${TRAIN_MISSING_TASKS} \
        --time=02:00:00 --exclude=uc3n001 --mem=16G \
        scripts/slurm/equities_qmax_train.sbatch
fi

if [ "$N_FEAT" -eq 0 ] && [ "$N_TRAIN" -eq 0 ]; then
    echo "All 150 equities tasks complete."
fi

echo "Done."
