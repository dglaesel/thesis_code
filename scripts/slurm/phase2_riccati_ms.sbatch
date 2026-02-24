#!/bin/bash
#SBATCH --job-name=p2-riccati-ms
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/riccati_ms_%j.out
#SBATCH --error=results/slurm/riccati_ms_%j.err

# Phase 2 multi-scale Riccati HJB benchmark — H=0.5, L1 only, eta=0.1, c=0.
# Own precompute phase (5 tasks with --windows) + 40 training tasks.
# Training: 5000 epochs, multi-scale features, --hjb-benchmark.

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
RICCATI_RUN_ID="${RUN_ID}_riccati_ms"
FEATURE_RUN_ID="${RUN_ID}_riccati_ms"
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-10}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

mkdir -p results/slurm

LEVEL=L1
INTEGRATOR=exact
H=0.5
SEED_LIST=(0 1 2 3 4)
N_LIST=(1 2 3 4)
ARCH_LIST=(alin adnn)

RUNNING=0
FAIL=0

# ============================================================
# Phase A: Precompute features (separate run_id for Riccati ms)
# ============================================================
echo "=== PRECOMPUTE (Riccati multi-scale) ==="
for SEED in "${SEED_LIST[@]}"; do
  (
    echo "[precompute-riccati-ms] H=${H} seed=${SEED} windows=${WINDOWS}"
    python scripts/phase2_precompute.py \
      --config "${CONFIG_PATH}" \
      --level "${LEVEL}" \
      --H "${H}" \
      --seed "${SEED}" \
      --integrator "${INTEGRATOR}" \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${RICCATI_RUN_ID}" \
      --windows "${WINDOWS}" \
      --force
  ) &

  RUNNING=$(( RUNNING + 1 ))
  if (( RUNNING >= MAX_PARALLEL )); then
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
  fi
done

wait || true
echo "[precompute-riccati-ms] done (${FAIL} failures)"

if (( FAIL > 0 )); then
  echo "FATAL: precompute failures, aborting"
  exit 1
fi

# ============================================================
# Phase B: Train with Riccati HJB benchmark + multi-scale
# ============================================================
echo "=== TRAINING (Riccati multi-scale) ==="
RUNNING=0
FAIL=0
TOTAL=0

for SEED in "${SEED_LIST[@]}"; do
  for N in "${N_LIST[@]}"; do
    for ARCH in "${ARCH_LIST[@]}"; do
      (
        echo "[train-riccati-ms] H=${H} seed=${SEED} N=${N} arch=${ARCH} windows=${WINDOWS} hidden=${HIDDEN}"
        python scripts/phase2_train.py \
          --config "${CONFIG_PATH}" \
          --level "${LEVEL}" \
          --H "${H}" \
          --seed "${SEED}" \
          --N "${N}" \
          --arch "${ARCH}" \
          --integrator "${INTEGRATOR}" \
          --split-mode "${SPLIT_MODE}" \
          --run-id "${RICCATI_RUN_ID}" \
          --windows "${WINDOWS}" \
          --hidden "${HIDDEN}" \
          --feature-run-id "${FEATURE_RUN_ID}" \
          --eta 0.1 \
          --c 0 \
          --hjb-benchmark \
          --num-epochs 5000 \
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

echo "[train-riccati-ms] completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== RICCATI MULTI-SCALE DONE ==="
