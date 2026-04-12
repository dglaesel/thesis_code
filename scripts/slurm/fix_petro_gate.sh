#!/bin/bash
# Fix the broken petro gate (DependencyNeverSatisfied).
# Cancels the stuck gate, checks if features exist, submits training.
# Usage: bash scripts/slurm/fix_petro_gate.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "Cancelling stuck gate job 3917641..."
scancel 3917641 2>/dev/null || true

echo "Checking petroleum features..."
GRID_JSON="results/historical/petroleum/param_grid.json"
FEAT_ROOT="results/phase2/features"

MISSING=0
python3 -c "
import json, os
g = json.load(open('${GRID_JSON}'))
missing = []
for gp in g['grid_points']:
    idx = f'{gp[\"idx\"]:03d}'
    H = gp['H']
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')
    for seed in [0, 1, 2]:
        p = f'${FEAT_ROOT}/petro_qm_gp{idx}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/pool_logsig_N4_fp32.npy'
        if not os.path.exists(p):
            missing.append(f'  gp_{idx} H={H:.4f} seed={seed}')
print(f'Missing features: {len(missing)}/150')
if missing:
    for m in missing[:10]:
        print(m)
    if len(missing) > 10:
        print(f'  ... and {len(missing)-10} more')
" | tee /dev/stderr

MISSING_COUNT=$(python3 -c "
import json, os
g = json.load(open('${GRID_JSON}'))
m = 0
for gp in g['grid_points']:
    idx = f'{gp[\"idx\"]:03d}'
    H = gp['H']
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')
    for s in [0,1,2]:
        if not os.path.exists(f'${FEAT_ROOT}/petro_qm_gp{idx}/tier_T2/level_L1/H_{ht}/seed_{s}/integrator_exact/pool_logsig_N4_fp32.npy'):
            m += 1
print(m)
")

if [ "$MISSING_COUNT" -eq 0 ]; then
    echo ""
    echo "All 150 features present. Submitting 12 failed training tasks..."
    sbatch --array=42,43,44,84,85,86,87,88,89,122,148,149 \
        --time=02:00:00 --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_train.sbatch
    echo "Done."
elif [ "$MISSING_COUNT" -le 9 ]; then
    echo ""
    echo "${MISSING_COUNT} features still missing. Rerunning precompute for missing grid points..."
    # Extract missing grid point indices
    MISSING_GPS=$(python3 -c "
import json, os
g = json.load(open('${GRID_JSON}'))
missing_gps = set()
for gp in g['grid_points']:
    idx = gp['idx']
    H = gp['H']
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')
    for s in [0,1,2]:
        if not os.path.exists(f'${FEAT_ROOT}/petro_qm_gp{idx:03d}/tier_T2/level_L1/H_{ht}/seed_{s}/integrator_exact/pool_logsig_N4_fp32.npy'):
            missing_gps.add(idx)
print(','.join(str(g) for g in sorted(missing_gps)))
")
    echo "  Missing grid points: ${MISSING_GPS}"
    sbatch --array=${MISSING_GPS} --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_precompute_array.sbatch
    echo "  Precompute submitted. Run this script again after it finishes."
else
    echo ""
    echo "${MISSING_COUNT} features missing — too many. Check precompute logs."
fi
