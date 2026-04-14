#!/bin/bash
#SBATCH --job-name=t2-lstm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --array=0-24%25
#SBATCH --output=results/slurm/lstm_t2_%A_%a.out
#SBATCH --error=results/slurm/lstm_t2_%A_%a.err

# Same A+C defense as lstm_tier1_train.sbatch — see that file's header
# for the full incident history. Briefly: PYTHONDONTWRITEBYTECODE=1 to
# kill the .pyc race + 15 s/task stagger sleep so simultaneous python
# startups on the same node don't collide on the import race.

# LSTM benchmark for Tier 2 (ESTAR + CIR).
# Reads SAME pool_Z_fp32.npy as sig policies (run_id 20260301_141024).
# Standalone script — no dependency on TrainConfig/PolicyTrainer.
#
# Usage: sbatch scripts/slurm/lstm_tier2_train.sbatch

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
# Disable .pyc writes — eliminates the __pycache__ write race on Lustre.
export PYTHONDONTWRITEBYTECODE=1

# Stagger startup so two tasks on the same node never race on python
# import (15 s per task index = 0..360 s across 25 tasks).
sleep $((SLURM_ARRAY_TASK_ID * 15))

TASKLIST="config/tier2_lstm_tasklist.txt"
FEATURE_RUN_ID="20260301_141024"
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

H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")

FEAT_DIR="${FEATURES_ROOT}/${FEATURE_RUN_ID}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact"
RUN_DIR="${RUNS_ROOT}/${FEATURE_RUN_ID}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"

echo "============================================"
echo " lstm-t2  H=${H}  seed=${SEED}"
echo " feat_dir=${FEAT_DIR}"
echo " run_dir=${RUN_DIR}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# Verify feature dir exists before training
if [ ! -f "${FEAT_DIR}/pool_Z_fp32.npy" ]; then
  echo "ERROR: ${FEAT_DIR}/pool_Z_fp32.npy not found"
  exit 1
fi

# Skip if this task already has a summary.json (from a previous run).
# Idempotent: re-running the array safely no-ops the already-finished tasks.
if [ -f "${RUN_DIR}/summary.json" ]; then
  echo "[lstm-t2] H=${H} seed=${SEED} already complete (summary.json exists), skipping"
  exit 0
fi

python scripts/lstm_train.py \
  --feature-dir "${FEAT_DIR}" \
  --run-dir "${RUN_DIR}" \
  --H "${H}" \
  --seed "${SEED}" \
  --K 500 \
  --num-epochs 1500 \
  --hidden 64 \
  --force

echo "[lstm-t2] H=${H} seed=${SEED} completed $(date)"
