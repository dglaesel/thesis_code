#!/bin/bash
#SBATCH --job-name=p2-robust-fix
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=18:00:00
#SBATCH --output=results/slurm/missed_robust_2402_%j.out
#SBATCH --error=results/slurm/missed_robust_2402_%j.err

# One-off fix: complete the 11 missing robustness training tasks from
# the 20260224_123331 multi-scale run.
# TRAINING ONLY — precompute is already done.
#
# Missing tasks:
#  1. high_sigma  H=0.25  seed=1  N=4
#  2. high_sigma  H=0.25  seed=2  N=2
#  3. high_sigma  H=0.25  seed=2  N=4
#  4. high_sigma  H=0.50  seed=0  N=2
#  5. high_sigma  H=0.50  seed=0  N=4
#  6. high_sigma  H=0.50  seed=1  N=2
#  7. high_sigma  H=0.50  seed=1  N=4
#  8. high_sigma  H=0.50  seed=2  N=2
#  9. high_sigma  H=0.50  seed=2  N=4
# 10. low_kappa   H=0.50  seed=1  N=4
# 11. low_kappa   H=0.50  seed=2  N=4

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

# --- Fixed parameters for this one-off run ---
RUN_ID=20260224_123331
FEATURE_RUN_ID=20260224_123331
WINDOWS=5,20,50
HIDDEN=64
LEVEL=L1
INTEGRATOR=exact
ARCH=adnn
SPLIT_MODE=index
MAX_PARALLEL=4

mkdir -p results/slurm

# --- Enumerate the exact 11 missing tasks via parallel arrays ---
# hs = high_sigma, lk = low_kappa
CFGS=(  hs   hs   hs   hs   hs   hs   hs   hs   hs   lk   lk)
H_VALS=(0.25 0.25 0.25 0.50 0.50 0.50 0.50 0.50 0.50 0.50 0.50)
SEEDS=( 1    2    2    0    0    1    1    2    2    1    2)
N_VALS=(4    2    4    2    4    2    4    2    4    4    4)

NUM_TASKS=${#CFGS[@]}

echo "=== TRAINING: ${NUM_TASKS} missing robustness tasks ==="

RUNNING=0
FAIL=0
DONE=0

for idx in $(seq 0 $(( NUM_TASKS - 1 ))); do
  TAG=${CFGS[$idx]}
  H=${H_VALS[$idx]}
  SEED=${SEEDS[$idx]}
  N=${N_VALS[$idx]}

  # Map short tag to config file and label
  if [[ "${TAG}" == "hs" ]]; then
    CFG="config/robustness_high_sigma.yaml"
    LBL="high_sigma"
  elif [[ "${TAG}" == "lk" ]]; then
    CFG="config/robustness_low_kappa.yaml"
    LBL="low_kappa"
  else
    echo "ERROR: unknown tag ${TAG}" >&2
    exit 1
  fi

  ROBUST_RUN_ID="${RUN_ID}_robust_${LBL}"
  ROBUST_FEATURE_RUN_ID="${FEATURE_RUN_ID}_robust_${LBL}"

  (
    echo "[train-fix] ($(( idx + 1 ))/${NUM_TASKS}) label=${LBL} H=${H} seed=${SEED} N=${N} arch=${ARCH} windows=${WINDOWS} hidden=${HIDDEN}"
    python scripts/phase2_train.py \
      --config "${CFG}" \
      --level "${LEVEL}" \
      --H "${H}" \
      --seed "${SEED}" \
      --N "${N}" \
      --arch "${ARCH}" \
      --integrator "${INTEGRATOR}" \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${ROBUST_RUN_ID}" \
      --windows "${WINDOWS}" \
      --hidden "${HIDDEN}" \
      --feature-run-id "${ROBUST_FEATURE_RUN_ID}" \
      --device "cpu" \
      --force
  ) &

  RUNNING=$(( RUNNING + 1 ))
  DONE=$(( DONE + 1 ))
  if (( RUNNING >= MAX_PARALLEL )); then
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
  fi
done

wait || FAIL=$(( FAIL + 1 ))

echo "[train-fix] completed ${DONE} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== MISSED ROBUSTNESS FIX DONE ==="
