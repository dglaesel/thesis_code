#!/bin/bash
#SBATCH --job-name=t1-lstm-22-23
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=22,23
#SBATCH --exclude=uc3n005
#SBATCH --output=results/slurm/lstm_t1_%A_%a.out
#SBATCH --error=results/slurm/lstm_t1_%A_%a.err

# Dedicated rerun for the two stragglers from the original Tier-1 LSTM
# array (3904834): tasks 22 and 23.
#
# Why this exists as a separate sbatch:
#   - The original 3909711_[22-23] submit used --exclusive which made the
#     scheduler reserve a full 96-core node for a 2-CPU job. That waited
#     in PD for hours. Dropping --exclusive while keeping --exclude=uc3n005
#     (the historically bad node where multiple stalls were observed)
#     gives a much friendlier scheduling profile while still avoiding the
#     known problem node.
#   - Same-node startup race defenses (PYTHONDONTWRITEBYTECODE +
#     temporal stagger) are inherited from the main lstm_tier1_train.sbatch.
#
# Resource sizing (based on completed jobs from 3904834 array):
#   - cpus-per-task=2: actual CPU efficiency is 15-27% so 1 core is the
#     bottleneck, but keeping 2 lets torch/numpy use the second core
#     opportunistically. Negligible scheduling cost.
#   - mem=16G: peak observed memory was 10.17 GB (63% of 16 GB) across
#     three completed runs. 16 GB gives ~57% headroom — comfortable
#     without being wasteful.
#   - time=6:00:00 (down from 24:00:00 in the main sbatch): the slowest
#     completed job was 4h00m11s (one with a Lustre import stall at
#     start); the fast ones finished in 2:15-2:25. 6h gives a 50% margin
#     over the worst observed wall, and slurm's backfill scheduler treats
#     short jobs as much higher priority than long ones, so this gets us
#     a slot quickly. If a single task somehow exceeds 6h, we re-submit
#     just that one with a longer wall.
#
# This script is identical to lstm_tier1_train.sbatch except for the
# --array (22,23 only), --exclude=uc3n005, and --time=06:00:00 directives.
# Per the user's convention, dedicated sbatch per variant.
#
# Usage:
#   sbatch scripts/slurm/lstm_tier1_rerun_22_23.sbatch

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
# import (15 s per task index → tasks 22 and 23 will be 5m30s and 5m45s
# offset, which is harmless on a 24h job and means the two never start
# their python interpreters at the same instant even if they co-locate).
sleep $((SLURM_ARRAY_TASK_ID * 15))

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

H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")

FEAT_DIR="${FEATURES_ROOT}/${FEATURE_RUN_ID}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact"
RUN_DIR="${RUNS_ROOT}/${FEATURE_RUN_ID}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"

echo "============================================"
echo " lstm-t1-rerun  H=${H}  seed=${SEED}"
echo " feat_dir=${FEAT_DIR}"
echo " run_dir=${RUN_DIR}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# Verify feature dir exists before training
if [ ! -f "${FEAT_DIR}/pool_Z_fp32.npy" ]; then
  echo "ERROR: ${FEAT_DIR}/pool_Z_fp32.npy not found"
  exit 1
fi

# Skip if this task already has a summary.json (from a previous run)
if [ -f "${RUN_DIR}/summary.json" ]; then
  echo "[lstm-t1] H=${H} seed=${SEED} already complete (summary.json exists), skipping"
  exit 0
fi

python scripts/lstm_train.py \
  --feature-dir "${FEAT_DIR}" \
  --run-dir "${RUN_DIR}" \
  --H "${H}" \
  --seed "${SEED}" \
  --K 500 \
  --num-epochs 500 \
  --force

echo "[lstm-t1-rerun] H=${H} seed=${SEED} completed $(date)"
