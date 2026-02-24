#!/bin/bash
#SBATCH --job-name=p2-riccati
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/riccati_%j.out
#SBATCH --error=results/slurm/riccati_%j.err

# Phase 2 Riccati HJB benchmark — H=0.5, L1 only, eta=0.1, c=0.
# Precompute: 1 H x 5 seeds = 5 tasks.
# Training:   1 H x 5 seeds x 4 N x 2 arch = 40 tasks, 10 concurrent.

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
RICCATI_RUN_ID="${RUN_ID}_riccati"
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-10}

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
# Phase A: Precompute features (same spread params, separate run_id)
# ============================================================
echo "=== PRECOMPUTE (Riccati) ==="
for SEED in "${SEED_LIST[@]}"; do
  (
    echo "[precompute-riccati] H=${H} seed=${SEED}"
    python scripts/phase2_precompute.py \
      --config "${CONFIG_PATH}" \
      --level "${LEVEL}" \
      --H "${H}" \
      --seed "${SEED}" \
      --integrator "${INTEGRATOR}" \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${RICCATI_RUN_ID}"
  ) &

  RUNNING=$(( RUNNING + 1 ))
  if (( RUNNING >= MAX_PARALLEL )); then
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
  fi
done

wait || true
echo "[precompute-riccati] done (${FAIL} failures)"

if (( FAIL > 0 )); then
  echo "FATAL: precompute failures, aborting"
  exit 1
fi

# ============================================================
# Phase B: Train with Riccati HJB benchmark
# ============================================================
echo "=== TRAINING (Riccati) ==="
RUNNING=0
FAIL=0
TOTAL=0

for SEED in "${SEED_LIST[@]}"; do
  for N in "${N_LIST[@]}"; do
    for ARCH in "${ARCH_LIST[@]}"; do
      (
        echo "[train-riccati] H=${H} seed=${SEED} N=${N} arch=${ARCH}"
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
          --eta 0.1 \
          --hidden 64 \
          --c 0 \
          --hjb-benchmark \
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

echo "[train-riccati] completed ${TOTAL} jobs, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== RICCATI DONE ==="
