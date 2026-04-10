#!/bin/bash
#SBATCH --job-name=eqm-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-149%75
#SBATCH --output=results/slurm/eqm_pre_%A_%a.out
#SBATCH --error=results/slurm/eqm_pre_%A_%a.err

# Equities (V/MA) Q-MAX — ARRAY precompute (one task per IDX/seed).
# K=260, M=262144, 150 tasks (50 grid x 3 seeds), up to 75 concurrent.
# Prerequisite: equities_qmax_setup.sbatch (generates configs + tasklist).
#
# Usage (chained via launch script):
#   JOB_SET=$(sbatch --parsable scripts/slurm/equities_qmax_setup.sbatch)
#   JOB_PRE=$(sbatch --parsable --dependency=afterok:${JOB_SET} scripts/slurm/equities_qmax_precompute.sbatch)
#   sbatch --dependency=afterok:${JOB_PRE} scripts/slurm/equities_qmax_train.sbatch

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

TASKLIST="config/equities_qmax_precompute_tasklist.txt"
CONFIG_DIR="config/equities_qmax_configs"
WINDOWS="12,26,130"
LEVEL=L1
INTEGRATOR=exact

if [ ! -f "${TASKLIST}" ]; then
    echo "ERROR: ${TASKLIST} not found. Run equities_qmax_setup.sbatch first."
    exit 1
fi

# Read this task's (IDX, H, SEED) from the tasklist
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$IDX" ] || [ -z "$H" ] || [ -z "$SEED" ]; then
    echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
    echo "LINE='${LINE}'"
    exit 1
fi

CONFIG="${CONFIG_DIR}/gp_${IDX}.yaml"
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: ${CONFIG} not found. Run equities_qmax_setup.sbatch first."
    exit 1
fi

echo "============================================"
echo " eqm-pre  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

python scripts/phase2_precompute.py \
    --config "${CONFIG}" \
    --tier T2 --level "${LEVEL}" \
    --integrator "${INTEGRATOR}" \
    --H "${H}" --seed "${SEED}" \
    --windows "${WINDOWS}" \
    --run-id "eq_vma_qm_gp${IDX}" \
    --force

echo "[eqm-pre] gp_${IDX} seed=${SEED} completed $(date)"
