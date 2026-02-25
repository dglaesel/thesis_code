#!/bin/bash
#SBATCH --job-name=p2-fix-rob
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/fix_robust_ms_%j.out
#SBATCH --error=results/slurm/fix_robust_ms_%j.err

# Fix: complete 2 missing robustness multi-scale tasks.
#   low_kappa  H=0.5 seed=1 N=4
#   high_sigma H=0.5 seed=1 N=4
# Precompute already done.
#   RUN_ID=20260224_123331 sbatch scripts/slurm/fix_robust_ms.sbatch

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

RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}
WINDOWS=5,20,50
HIDDEN=64
LEVEL=L1
INTEGRATOR=exact
ARCH=adnn
SPLIT_MODE=index

FAIL=0

echo "=== FIX: 2 missing robustness tasks ==="

# Task 1: low_kappa H=0.5 seed=1 N=4
(
  echo "[fix-robust] low_kappa H=0.5 s=1 N=4"
  python scripts/phase2_train.py \
    --config "config/robustness_low_kappa.yaml" \
    --level "${LEVEL}" --H 0.5 --seed 1 --N 4 --arch "${ARCH}" \
    --integrator "${INTEGRATOR}" --split-mode "${SPLIT_MODE}" \
    --run-id "${RUN_ID}_robust_low_kappa" \
    --windows "${WINDOWS}" --hidden "${HIDDEN}" \
    --feature-run-id "${FEATURE_RUN_ID}_robust_low_kappa" \
    --device "cpu" --force
) &

# Task 2: high_sigma H=0.5 seed=1 N=4
(
  echo "[fix-robust] high_sigma H=0.5 s=1 N=4"
  python scripts/phase2_train.py \
    --config "config/robustness_high_sigma.yaml" \
    --level "${LEVEL}" --H 0.5 --seed 1 --N 4 --arch "${ARCH}" \
    --integrator "${INTEGRATOR}" --split-mode "${SPLIT_MODE}" \
    --run-id "${RUN_ID}_robust_high_sigma" \
    --windows "${WINDOWS}" --hidden "${HIDDEN}" \
    --feature-run-id "${FEATURE_RUN_ID}_robust_high_sigma" \
    --device "cpu" --force
) &

wait || FAIL=$(( FAIL + 1 ))

echo "[fix-robust] done, ${FAIL} failed"
if (( FAIL > 0 )); then exit 1; fi
echo "=== FIX ROBUST DONE ==="
