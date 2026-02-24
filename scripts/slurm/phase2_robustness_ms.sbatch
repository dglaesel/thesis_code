#!/bin/bash
#SBATCH --job-name=p2-robust-ms
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/robustness_ms_%j.out
#SBATCH --error=results/slurm/robustness_ms_%j.err

# Phase 2 multi-scale robustness check — perturbed spread parameters.
# Two perturbations x 2 H x 2 N x 1 arch x 3 seeds x 1 level = 24 training jobs.
# Precompute: 2 perturbations x 2 H x 3 seeds = 12 jobs (with --windows).
# Total: 36 jobs with multi-scale features.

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

RUN_ID=${RUN_ID:?ERROR: set RUN_ID before submitting}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-6}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

mkdir -p results/slurm

# Perturbation configs and labels
declare -a CONFIGS=("config/robustness_low_kappa.yaml" "config/robustness_high_sigma.yaml")
declare -a LABELS=("low_kappa" "high_sigma")

H_LIST=(0.25 0.5)
N_LIST=(2 4)
SEED_LIST=(0 1 2)
LEVEL=L1
INTEGRATOR=exact
ARCH=adnn

RUNNING=0
FAIL=0

# ============================================================
# Phase A: Precompute features for each perturbation
# ============================================================
echo "=== PRECOMPUTE (multi-scale robustness) ==="
for i in "${!CONFIGS[@]}"; do
  CFG=${CONFIGS[$i]}
  LBL=${LABELS[$i]}
  ROBUST_RUN_ID="${RUN_ID}_robust_${LBL}"

  for H in "${H_LIST[@]}"; do
    for SEED in "${SEED_LIST[@]}"; do
      (
        echo "[precompute-robust-ms] label=${LBL} H=${H} seed=${SEED} windows=${WINDOWS}"
        python scripts/phase2_precompute.py \
          --config "${CFG}" \
          --level "${LEVEL}" \
          --H "${H}" \
          --seed "${SEED}" \
          --integrator "${INTEGRATOR}" \
          --split-mode "${SPLIT_MODE}" \
          --run-id "${ROBUST_RUN_ID}" \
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
done

wait || true
echo "[precompute-robust-ms] done (${FAIL} failures)"

if (( FAIL > 0 )); then
  echo "FATAL: precompute failures, aborting"
  exit 1
fi

# ============================================================
# Phase B: Train policies for each perturbation
# ============================================================
echo "=== TRAINING (multi-scale robustness) ==="
RUNNING=0
FAIL=0
TOTAL=0

for i in "${!CONFIGS[@]}"; do
  CFG=${CONFIGS[$i]}
  LBL=${LABELS[$i]}
  ROBUST_RUN_ID="${RUN_ID}_robust_${LBL}"
  ROBUST_FEATURE_RUN_ID="${FEATURE_RUN_ID}_robust_${LBL}"

  for H in "${H_LIST[@]}"; do
    for SEED in "${SEED_LIST[@]}"; do
      for N in "${N_LIST[@]}"; do
        (
          echo "[train-robust-ms] label=${LBL} H=${H} seed=${SEED} N=${N} arch=${ARCH} windows=${WINDOWS} hidden=${HIDDEN}"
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
        TOTAL=$(( TOTAL + 1 ))
        if (( RUNNING >= MAX_PARALLEL )); then
          wait -n || FAIL=$(( FAIL + 1 ))
          RUNNING=$(( RUNNING - 1 ))
        fi
      done
    done
  done
done

wait || FAIL=$(( FAIL + 1 ))

echo "[train-robust-ms] completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== ROBUSTNESS MULTI-SCALE DONE ==="
