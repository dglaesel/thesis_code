#!/bin/bash
#SBATCH --job-name=p2-t2-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/tier2_precompute_%j.out
#SBATCH --error=results/slurm/tier2_precompute_%j.err

# Phase 2 Tier 2 precompute — 25 tasks (5H × 5seeds), 8 concurrent.
# CIR exact sampling adds ~20% overhead vs Tier 1; memory per task ~7 GB.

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
MAX_PARALLEL=${MAX_PARALLEL:-8}
WINDOWS=${WINDOWS:-5,20,50}

mkdir -p results/slurm results/phase2

H_LIST=(0.125 0.25 0.375 0.5 0.75)
SEED_LIST=(0 1 2 3 4)
LEVEL=L1
INTEGRATOR=exact

RUNNING=0
FAIL=0

for H in "${H_LIST[@]}"; do
  for SEED in "${SEED_LIST[@]}"; do
    (
      echo "[tier2-precompute] H=${H} seed=${SEED} windows=${WINDOWS}"
      python scripts/phase2_precompute.py \
        --config "${CONFIG_PATH}" \
        --level "${LEVEL}" \
        --H "${H}" \
        --seed "${SEED}" \
        --integrator "${INTEGRATOR}" \
        --split-mode "${SPLIT_MODE}" \
        --run-id "${RUN_ID}" \
        --tier T2 \
        --windows "${WINDOWS}" \
        --force
    ) &

    RUNNING=$(( RUNNING + 1 ))
    if (( RUNNING >= MAX_PARALLEL )); then
      wait -n || FAIL=$(( FAIL + 1 ))
      RUNNING=$(( RUNNING - 1 ))
    fi
  done
done

# Wait for remaining
wait || FAIL=$(( FAIL + 1 ))

if (( FAIL > 0 )); then
  echo "[tier2-precompute] WARNING: ${FAIL} job(s) failed"
  exit 1
fi
echo "[tier2-precompute] all done"
