#!/bin/bash
#SBATCH --job-name=p2-fix-ric
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/fix_riccati_ms_%j.out
#SBATCH --error=results/slurm/fix_riccati_ms_%j.err

# Fix: complete 15 missing Riccati multi-scale training tasks.
# Precompute already done. Skips tasks where summary.json exists.
#   RUN_ID=20260224_123331 sbatch scripts/slurm/fix_riccati_ms.sbatch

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
RICCATI_RUN_ID="${RUN_ID}_riccati_ms"
FEATURE_RUN_ID="${RUN_ID}_riccati_ms"
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-8}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

LEVEL=L1
INTEGRATOR=exact
H=0.5

SEED_LIST=(0 1 2 3 4)
N_LIST=(1 2 3 4)
ARCH_LIST=(alin adnn)

RUNNING=0
FAIL=0
TOTAL=0
SKIP=0

for SEED in "${SEED_LIST[@]}"; do
  for N in "${N_LIST[@]}"; do
    for ARCH in "${ARCH_LIST[@]}"; do
      OUTDIR="results/phase2/runs/${RICCATI_RUN_ID}/level_${LEVEL}/H_0p5/seed_${SEED}/integrator_${INTEGRATOR}/N_${N}/arch_${ARCH}"
      if [ -f "${OUTDIR}/summary.json" ]; then
        SKIP=$(( SKIP + 1 ))
        continue
      fi

      (
        echo "[fix-riccati-ms] s=${SEED} N=${N} a=${ARCH}"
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

echo "[fix-riccati-ms] launched ${TOTAL}, skipped ${SKIP}, failed ${FAIL}"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== FIX RICCATI MS DONE ==="
