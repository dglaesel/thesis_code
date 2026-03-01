#!/bin/bash
#SBATCH --job-name=filt-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/filtration_pre_%j.out
#SBATCH --error=results/slurm/filtration_pre_%j.err

# Filtration precompute: standard + oracle features for one K value.
# 10 tasks (5 seeds × 2 variants), all parallel. ~30 min actual.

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
FILT_K=${FILT_K:?ERROR: set FILT_K (500, 1000, or 1500) before submitting}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-10}
WINDOWS=${WINDOWS:-5,20,50}

FILT_RUN_ID="${RUN_ID}_filtK${FILT_K}"

mkdir -p results/slurm results/phase2

SEED_LIST=(0 1 2 3 4)
LEVEL=L1
INTEGRATOR=exact

RUNNING=0
FAIL=0

echo "[filt-pre K=${FILT_K}] Precompute standard + oracle"

for SEED in "${SEED_LIST[@]}"; do
  # Standard features (d=2)
  (
    echo "[filt-pre] K=${FILT_K} seed=${SEED} standard"
    python scripts/phase2_precompute.py \
      --config "${CONFIG_PATH}" \
      --level "${LEVEL}" \
      --H 0.25 \
      --seed "${SEED}" \
      --integrator "${INTEGRATOR}" \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${FILT_RUN_ID}" \
      --tier T2 \
      --K "${FILT_K}" \
      --windows "${WINDOWS}" \
      --force
  ) &
  RUNNING=$(( RUNNING + 1 ))

  # Oracle features (d=3)
  (
    echo "[filt-pre] K=${FILT_K} seed=${SEED} oracle"
    python scripts/phase2_precompute.py \
      --config "${CONFIG_PATH}" \
      --level "${LEVEL}" \
      --H 0.25 \
      --seed "${SEED}" \
      --integrator "${INTEGRATOR}" \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${FILT_RUN_ID}" \
      --tier T2 \
      --oracle \
      --K "${FILT_K}" \
      --windows "${WINDOWS}" \
      --force
  ) &
  RUNNING=$(( RUNNING + 1 ))

  if (( RUNNING >= MAX_PARALLEL )); then
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
  fi
done

wait || FAIL=$(( FAIL + 1 ))

echo "[filt-pre K=${FILT_K}] completed, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
