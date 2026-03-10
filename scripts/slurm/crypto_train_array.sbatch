#!/bin/bash
#SBATCH --job-name=crypto-trn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/crypto_trn_%A_%a.out
#SBATCH --error=results/slurm/crypto_trn_%A_%a.err

# Crypto SOL/ETH — training, array job.
# One (grid_point, seed) per array task.
# adnn N=4, 500 epochs, q_max=3.0.
#
# Prerequisites:
#   - Crypto features precomputed
#   - Task list at results/crypto/SOL_ETH/crypto_tasklist.txt
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   N=$(wc -l < results/crypto/SOL_ETH/crypto_tasklist.txt)
#   sbatch --array=0-$((N-1))%20 scripts/slurm/crypto_train_array.sbatch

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

CONFIG="config/crypto.yaml"
TASKLIST="results/crypto/SOL_ETH/crypto_tasklist.txt"
RUNS_ROOT="results/crypto/SOL_ETH/runs"
WINDOWS="12,36,144"
HIDDEN=64

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$IDX" ] || [ -z "$H" ] || [ -z "$SEED" ]; then
    echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
    exit 1
fi

echo "============================================"
echo " crypto-trn  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/phase2_train.py \
    --config "${CONFIG}" \
    --tier T2 \
    --level L1 \
    --integrator exact \
    --H "${H}" \
    --seed "${SEED}" \
    --N 4 \
    --arch adnn \
    --windows "${WINDOWS}" \
    --hidden "${HIDDEN}" \
    --num-epochs 500 \
    --run-id "crypto_gp${IDX}" \
    --runs-root "${RUNS_ROOT}" \
    --device cpu \
    --preload \
    --force

echo "[crypto-trn] gp_${IDX} seed=${SEED} completed $(date)"
