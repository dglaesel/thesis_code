#!/bin/bash
#SBATCH --job-name=t2-lstm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-24%25
#SBATCH --output=results/slurm/lstm_t2_%A_%a.out
#SBATCH --error=results/slurm/lstm_t2_%A_%a.err

# LSTM benchmark for Tier 2 (ESTAR + CIR stochastic vol, L1 only).
# Uses SAME precomputed Z paths as sig policies (run_id 20260301_141024).
# 25 tasks: 5H x 5seeds, N=4 (LSTM ignores N but data_loader needs it).
#
# Usage:
#   sbatch scripts/slurm/lstm_tier2_train.sbatch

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

TASKLIST="config/tier2_lstm_tasklist.txt"
RUN_ID="20260301_141024"
FEATURE_RUN_ID="20260301_141024"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
H=$(echo "$LINE" | awk '{print $1}')
N=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$H" ] || [ -z "$N" ] || [ -z "$SEED" ]; then
  echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
  echo "LINE='${LINE}'"
  exit 1
fi

echo "============================================"
echo " lstm-t2  H=${H}  N=${N}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

python scripts/phase2_train.py \
  --config config/default.yaml \
  --level L1 \
  --H "${H}" \
  --seed "${SEED}" \
  --N "${N}" \
  --arch alstm \
  --integrator exact \
  --split-mode index \
  --run-id "${RUN_ID}" \
  --tier T2 \
  --windows 5,20,50 \
  --feature-run-id "${FEATURE_RUN_ID}" \
  --device cpu \
  --force \
  --num-epochs 1500

echo "[lstm-t2] H=${H} seed=${SEED} completed $(date)"
