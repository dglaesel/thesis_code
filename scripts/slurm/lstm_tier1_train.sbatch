#!/bin/bash
#SBATCH --job-name=t1-lstm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --array=0-24%25
#SBATCH --output=results/slurm/lstm_t1_%A_%a.out
#SBATCH --error=results/slurm/lstm_t1_%A_%a.err

# LSTM benchmark for Tier 1.
# Reads SAME pool_Z_fp32.npy as sig policies (run_id 20260224_123331).
# Standalone script — no dependency on TrainConfig/PolicyTrainer.
#
# Usage: sbatch scripts/slurm/lstm_tier1_train.sbatch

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

TASKLIST="config/tier1_lstm_tasklist.txt"
FEATURE_RUN_ID="20260224_123331"
FEATURES_ROOT="results/phase2/features"
RUNS_ROOT="results/phase2/runs"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
H=$(echo "$LINE" | awk '{print $1}')
N=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$H" ] || [ -z "$SEED" ]; then
  echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi

H_TAG=$(python3 -c "print('${H}'.replace('.','p').rstrip('0').rstrip('p') if '.' in '${H}' else '${H}')")
H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")

FEAT_DIR="${FEATURES_ROOT}/${FEATURE_RUN_ID}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact"
RUN_DIR="${RUNS_ROOT}/${FEATURE_RUN_ID}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"

echo "============================================"
echo " lstm-t1  H=${H}  seed=${SEED}"
echo " feat_dir=${FEAT_DIR}"
echo " run_dir=${RUN_DIR}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# Verify feature dir exists before training
if [ ! -f "${FEAT_DIR}/pool_Z_fp32.npy" ]; then
  echo "ERROR: ${FEAT_DIR}/pool_Z_fp32.npy not found"
  exit 1
fi

python scripts/lstm_train.py \
  --feature-dir "${FEAT_DIR}" \
  --run-dir "${RUN_DIR}" \
  --H "${H}" \
  --seed "${SEED}" \
  --K 500 \
  --num-epochs 500 \
  --force

echo "[lstm-t1] H=${H} seed=${SEED} completed $(date)"
