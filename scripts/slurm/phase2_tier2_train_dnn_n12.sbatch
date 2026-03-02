#!/bin/bash
#SBATCH --job-name=t2-dnn12
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/tier2_train_dnn_n12_%j.out
#SBATCH --error=results/slurm/tier2_train_dnn_n12_%j.err

# Tier 2 train — adnn N∈{1,2}. 50 tasks (5H × 2N × 5seeds).
# ~2-4h per task at 5000 epochs. All 50 run in 2 batches of 25.

set -euo pipefail

# --- HPC environment ---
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

CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID before submitting}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-25}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

mkdir -p results/slurm

H_LIST=(0.125 0.25 0.375 0.5 0.75)
N_LIST=(1 2)
SEED_LIST=(0 1 2 3 4)
LEVEL=L1
INTEGRATOR=exact

RUNNING=0
FAIL=0
TOTAL=0

for H in "${H_LIST[@]}"; do
  for SEED in "${SEED_LIST[@]}"; do
    for N in "${N_LIST[@]}"; do
      (
        echo "[t2-dnn12] H=${H} seed=${SEED} N=${N}"
        python scripts/phase2_train.py \
          --config "${CONFIG_PATH}" \
          --level "${LEVEL}" \
          --H "${H}" \
          --seed "${SEED}" \
          --N "${N}" \
          --arch adnn \
          --integrator "${INTEGRATOR}" \
          --split-mode "${SPLIT_MODE}" \
          --run-id "${RUN_ID}" \
          --tier T2 \
          --windows "${WINDOWS}" \
          --hidden "${HIDDEN}" \
          --feature-run-id "${FEATURE_RUN_ID}" \
          --device "cpu" \
          --force \
          --num-epochs 1500
      ) &
      RUNNING=$(( RUNNING + 1 ))
      TOTAL=$(( TOTAL + 1 ))
      if (( RUNNING >= MAX_PARALLEL )); then
        wait -n || FAIL=$(( FAIL + 1 ))
        RUNNING=$(( RUNNING - 1 ))
      fi
    done
  done
done

wait || FAIL=$(( FAIL + 1 ))

echo "[t2-dnn12] completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
