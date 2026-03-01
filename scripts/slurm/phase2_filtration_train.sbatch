#!/bin/bash
#SBATCH --job-name=filt-trn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=results/slurm/filtration_train_%j.out
#SBATCH --error=results/slurm/filtration_train_%j.err

# Filtration training: standard + oracle for one K value.
# 10 tasks (N=4 × adnn × 5 seeds × 2 variants), all parallel.
# 1500 epochs, ~4-9h per task depending on K.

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
FILT_K=${FILT_K:?ERROR: set FILT_K (500, 1000, or 2000) before submitting}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-10}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

FILT_RUN_ID="${RUN_ID}_filtK${FILT_K}"

mkdir -p results/slurm

SEED_LIST=(0 1 2 3 4)
N_LIST=(4)
ARCH_LIST=(adnn)
LEVEL=L1
INTEGRATOR=exact

RUNNING=0
FAIL=0
TOTAL=0

echo "[filt-train K=${FILT_K}] Train standard + oracle"

for SEED in "${SEED_LIST[@]}"; do
  for N in "${N_LIST[@]}"; do
    for ARCH in "${ARCH_LIST[@]}"; do
      # Standard training
      (
        echo "[filt-train] K=${FILT_K} seed=${SEED} N=${N} arch=${ARCH} standard"
        python scripts/phase2_train.py \
          --config "${CONFIG_PATH}" \
          --level "${LEVEL}" \
          --H 0.25 \
          --seed "${SEED}" \
          --N "${N}" \
          --arch "${ARCH}" \
          --integrator "${INTEGRATOR}" \
          --split-mode "${SPLIT_MODE}" \
          --run-id "${FILT_RUN_ID}" \
          --tier T2 \
          --K "${FILT_K}" \
          --windows "${WINDOWS}" \
          --hidden "${HIDDEN}" \
          --feature-run-id "${FILT_RUN_ID}" \
          --num-epochs 1500 \
          --device "cpu" \
          --force
      ) &
      RUNNING=$(( RUNNING + 1 ))
      TOTAL=$(( TOTAL + 1 ))

      # Oracle training
      (
        echo "[filt-train] K=${FILT_K} seed=${SEED} N=${N} arch=${ARCH} oracle"
        python scripts/phase2_train.py \
          --config "${CONFIG_PATH}" \
          --level "${LEVEL}" \
          --H 0.25 \
          --seed "${SEED}" \
          --N "${N}" \
          --arch "${ARCH}" \
          --integrator "${INTEGRATOR}" \
          --split-mode "${SPLIT_MODE}" \
          --run-id "${FILT_RUN_ID}" \
          --tier T2 \
          --oracle \
          --K "${FILT_K}" \
          --windows "${WINDOWS}" \
          --hidden "${HIDDEN}" \
          --feature-run-id "${FILT_RUN_ID}" \
          --num-epochs 1500 \
          --device "cpu" \
          --force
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

echo "[filt-train K=${FILT_K}] completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
