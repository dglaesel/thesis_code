#!/bin/bash
#SBATCH --job-name=t2-lstm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --array=0-24%25
#SBATCH --output=results/slurm/lstm_t2_%A_%a.out
#SBATCH --error=results/slurm/lstm_t2_%A_%a.err

# LSTM benchmark for Tier 2 (ESTAR + CIR).
# Reads SAME pool_Z_fp32.npy as sig policies (run_id 20260301_141024).
# Standalone script — no dependency on TrainConfig/PolicyTrainer.
#
# Defense history:
#   A) PYTHONDONTWRITEBYTECODE=1 — kills __pycache__ write race on Lustre
#   B) 15 s/task stagger sleep — reduces import collision on shared nodes
#   C) $TMPDIR staging (added 2026-04-22) — copies feature data to local
#      NVMe SSD before training, eliminating cross-process Lustre contention
#      that caused 14/25 tasks to hang on 2026-04-17.
#      Incident: tasks on uc3n008 (7 hung), uc3n016 (3), uc3n019 (4) all
#      showed 0% CPU, ~19 GB RSS, zero Python output over 24h. Root cause:
#      concurrent mmap reads of pool_Z_fp32.npy from Lustre deadlock.
#      Per bwUniCluster wiki: "Data which is read many times on a single
#      node should be copied to $TMPDIR and read from there."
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
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# Stagger startup (defense B): 15 s per task index = 0..360 s across 25 tasks.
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

# Verify feature dir exists before staging
if [ ! -f "${FEAT_DIR}/pool_Z_fp32.npy" ]; then
  echo "ERROR: ${FEAT_DIR}/pool_Z_fp32.npy not found"
  exit 1
fi

# Skip if already complete (idempotent)
if [ -f "${RUN_DIR}/summary.json" ]; then
  echo "[lstm-t2] H=${H} seed=${SEED} already complete (summary.json exists), skipping"
  exit 0
fi

# --- Defense C: stage feature data to local NVMe SSD ($TMPDIR) ---
STAGED_FEAT="${TMPDIR}/feat"
mkdir -p "${STAGED_FEAT}"

echo ""
echo "[staging] Copying features to local SSD (${TMPDIR})..."
echo "[staging] started $(date)"

for F in pool_Z_fp32.npy train_idx.npy test_idx.npy; do
  SRC="${FEAT_DIR}/${F}"
  if [ -f "${SRC}" ]; then
    cp "${SRC}" "${STAGED_FEAT}/"
    echo "  ${F}: $(stat -c '%s' "${SRC}") bytes -> ${STAGED_FEAT}/${F}"
  else
    echo "  ${F}: not found in ${FEAT_DIR} (skipping)"
  fi
done

echo "[staging] done $(date)"
echo ""

# Train using the staged local copy
python -u scripts/lstm_train.py \
  --feature-dir "${STAGED_FEAT}" \
  --run-dir "${RUN_DIR}" \
  --H "${H}" \
  --seed "${SEED}" \
  --K 500 \
  --num-epochs 1500 \
  --hidden 64 \
  --force

echo "[lstm-t2] H=${H} seed=${SEED} completed $(date)"
