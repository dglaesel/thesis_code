#!/bin/bash
#SBATCH --job-name=p2-filt
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=results/slurm/filtration_%j.out
#SBATCH --error=results/slurm/filtration_%j.err

# Phase 2 filtration equality experiment for one K value.
# Submit 3 times: FILT_K=500, FILT_K=1000, FILT_K=1500
#
# Per K: precompute standard + oracle (10 tasks: 5seeds × 2),
#        then train (10 tasks: N=4 × adnn × 5seeds × 2(std+oracle))
# Uses 1500 epochs (sufficient for this validation experiment).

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
HIDDEN=${HIDDEN:-64}

# Use a distinct run_id per K to keep outputs separate
FILT_RUN_ID="${RUN_ID}_filtK${FILT_K}"

mkdir -p results/slurm results/phase2

SEED_LIST=(0 1 2 3 4)
N_LIST=(4)          # single truncation level (DNN-only)
ARCH_LIST=(adnn)
LEVEL=L1
INTEGRATOR=exact

# =================================================================
# Stage 1: Precompute — standard + oracle features
# =================================================================
echo "[filtration K=${FILT_K}] Stage 1: Precompute"
RUNNING=0
FAIL=0

for SEED in "${SEED_LIST[@]}"; do
  # Standard features (d=2)
  (
    echo "[filt-pre] K=${FILT_K} seed=${SEED} standard windows=${WINDOWS}"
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
    echo "[filt-pre] K=${FILT_K} seed=${SEED} oracle windows=${WINDOWS}"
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

if (( FAIL > 0 )); then
  echo "[filtration K=${FILT_K}] Stage 1 FAILED with ${FAIL} errors"
  exit 1
fi
echo "[filtration K=${FILT_K}] Stage 1 complete"

# =================================================================
# Stage 2: Train — standard + oracle, 1N × adnn × 5seeds
# =================================================================
echo "[filtration K=${FILT_K}] Stage 2: Train"
RUNNING=0
FAIL=0
TOTAL=0

for SEED in "${SEED_LIST[@]}"; do
  for N in "${N_LIST[@]}"; do
    for ARCH in "${ARCH_LIST[@]}"; do
      # Standard training
      (
        echo "[filt-train] K=${FILT_K} seed=${SEED} N=${N} arch=${ARCH} standard windows=${WINDOWS}"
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
        echo "[filt-train] K=${FILT_K} seed=${SEED} N=${N} arch=${ARCH} oracle windows=${WINDOWS}"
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

echo "[filtration K=${FILT_K}] Stage 2: completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
echo "[filtration K=${FILT_K}] all done"
