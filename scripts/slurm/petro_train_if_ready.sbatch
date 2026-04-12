#!/bin/bash
#SBATCH --job-name=pt-gate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/pt_gate_%j.out
#SBATCH --error=results/slurm/pt_gate_%j.err

# Gate job: verify petroleum features exist, then submit training.
# Chain after precompute: sbatch --dependency=afterok:<precomp_job> this_script
#
# Usage: automatically chained by fix_failures_v2.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

GRID_JSON="results/historical/petroleum/param_grid.json"
FEAT_ROOT="results/phase2/features"

echo "============================================"
echo " Petroleum training gate check — $(date)"
echo "============================================"

# Check ALL 12 missing grid point / seed combos
MISSING=0
for GP_IDX in 14 28 29; do
    IDX=$(printf "%03d" ${GP_IDX})
    H=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(g['grid_points'][${GP_IDX}]['H'])")
    H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
    for SEED in 0 1 2; do
        F="${FEAT_ROOT}/petro_qm_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/pool_logsig_N4_fp32.npy"
        if [ -f "$F" ]; then
            echo "  OK: gp_${IDX} seed=${SEED}"
        else
            echo "  MISSING: $F"
            MISSING=$((MISSING + 1))
        fi
    done
done

# Timeout tasks (gp_040 seed 2, gp_049 seeds 1,2) — features should already exist
for GP_IDX in 40 49; do
    IDX=$(printf "%03d" ${GP_IDX})
    H=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(g['grid_points'][${GP_IDX}]['H'])")
    H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
    for SEED in 0 1 2; do
        F="${FEAT_ROOT}/petro_qm_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/pool_logsig_N4_fp32.npy"
        if [ ! -f "$F" ]; then
            echo "  MISSING (timeout task): $F"
            MISSING=$((MISSING + 1))
        fi
    done
done

echo ""
if [ $MISSING -gt 0 ]; then
    echo "GATE FAILED: ${MISSING} feature files missing. NOT submitting training."
    exit 1
fi

echo "GATE PASSED: all features verified."
echo "Submitting 12 petroleum training tasks..."

sbatch --array=42,43,44,84,85,86,87,88,89,122,148,149 \
    --time=02:00:00 --exclude=uc3n001,uc3n048,uc3n062 \
    scripts/slurm/petroleum_qmax_train.sbatch

echo "Training submitted."
