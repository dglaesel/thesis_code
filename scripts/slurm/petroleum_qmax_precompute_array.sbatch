#!/bin/bash
#SBATCH --job-name=pqm-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-49%40
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/pqm_pre_%A_%a.out
#SBATCH --error=results/slurm/pqm_pre_%A_%a.err

# Petroleum Q-MAX precompute — ARRAY version.
# One task per grid point (3 seeds run sequentially within each task).
# Much lighter resource request than the monolithic version (8 GB vs 48 GB),
# so the scheduler can place tasks in small gaps.
#
# Usage:
#   sbatch scripts/slurm/petroleum_qmax_precompute_array.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# Stagger startup (5s per task — lighter than LSTM's 15s since precompute
# is less sensitive to import races)
sleep $((SLURM_ARRAY_TASK_ID * 5))

CONFIG_DIR="config/petroleum_qmax_configs"
GRID_JSON="results/historical/petroleum/param_grid.json"
WINDOWS="3,7,35"
SEED_LIST=(0 1 2)

IDX=$(printf "%03d" ${SLURM_ARRAY_TASK_ID})
CONFIG="${CONFIG_DIR}/gp_${IDX}.yaml"

# Get H for this grid point
H=$(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
print(g['grid_points'][${SLURM_ARRAY_TASK_ID}]['H'])
")

if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: config not found: ${CONFIG}"
    exit 1
fi

echo "============================================"
echo " pqm-pre  gp_${IDX}  H=${H}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

FAIL=0
for SEED in "${SEED_LIST[@]}"; do
    echo "[precompute] gp_${IDX} H=${H} seed=${SEED} start $(date +%H:%M:%S)"
    python scripts/phase2_precompute.py \
        --config "${CONFIG}" \
        --tier T2 --level L1 \
        --integrator exact \
        --H "${H}" --seed "${SEED}" \
        --windows "${WINDOWS}" \
        --run-id "petro_qm_gp${IDX}" \
        --force \
    || { echo "[precompute] gp_${IDX} seed=${SEED} FAILED"; FAIL=$((FAIL+1)); }
    echo "[precompute] gp_${IDX} seed=${SEED} done $(date +%H:%M:%S)"
done

if [ ${FAIL} -gt 0 ]; then
    echo "ERROR: ${FAIL}/3 seeds failed for gp_${IDX}"
    exit 1
fi

echo "[pqm-pre] gp_${IDX} all seeds complete $(date)"
