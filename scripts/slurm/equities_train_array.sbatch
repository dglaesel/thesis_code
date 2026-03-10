#!/bin/bash
#SBATCH --job-name=eq-trn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/eq_trn_%A_%a.out
#SBATCH --error=results/slurm/eq_trn_%A_%a.err

# Equities — training array job for selected pair.
# One (grid_point, seed) per task. adnn N=4, 2500 epochs.
#
# Usage:
#   PAIR=XLE_VDE
#   N=$(wc -l < results/equities/${PAIR}/tasklist.txt)
#   sbatch --export=ALL,PAIR_NAME=${PAIR} \
#       --array=0-$((N-1))%20 \
#       scripts/slurm/equities_train_array.sbatch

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
export PYTHONUNBUFFERED=1

PAIR_NAME=${PAIR_NAME:?ERROR: set PAIR_NAME}
CONFIG_DIR="config/equities_${PAIR_NAME}_configs"
TASKLIST="results/equities/${PAIR_NAME}/tasklist.txt"
RUNS_ROOT="results/equities/${PAIR_NAME}/runs"
WINDOWS="5,20,50"
HIDDEN=64

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$IDX" ] || [ -z "$H" ] || [ -z "$SEED" ]; then
    echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID}"
    exit 1
fi

CONFIG_PATH="${CONFIG_DIR}/gp_${IDX}.yaml"

echo "============================================"
echo " eq-trn ${PAIR_NAME} gp_${IDX} H=${H} seed=${SEED}"
echo " node=$(hostname) started=$(date)"
echo "============================================"

python scripts/historical_bank_train_qmax.py \
    --config "${CONFIG_PATH}" \
    --tier T2 --level L1 --integrator exact \
    --H "${H}" --seed "${SEED}" \
    --N 4 --arch adnn \
    --windows "${WINDOWS}" --hidden "${HIDDEN}" \
    --num-epochs 2500 \
    --run-id "eq_${PAIR_NAME}_gp${IDX}" \
    --runs-root "${RUNS_ROOT}" \
    --device cpu --preload --force

echo "[eq-trn] ${PAIR_NAME} gp_${IDX} seed=${SEED} done $(date)"
