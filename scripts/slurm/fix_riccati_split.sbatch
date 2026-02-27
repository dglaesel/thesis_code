#!/bin/bash
#SBATCH --job-name=p2-ric-fix
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/fix_riccati_split_%j.out
#SBATCH --error=results/slurm/fix_riccati_split_%j.err

# Fix missing Riccati multi-scale training tasks — split by seed range.
# Parameterised via env vars:
#   SEED_VALUES  comma-separated seeds  (required)
#   MAX_PARALLEL max concurrent tasks   (default: 4)
# H=0.5, L1, eta=0.1, c=0, --hjb-benchmark, 5000 epochs.
# Skips tasks where summary.json already exists.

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

RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
RICCATI_RUN_ID="${RUN_ID}_riccati_ms"
FEATURE_RUN_ID="${RUN_ID}_riccati_ms"
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-4}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

LEVEL=L1
INTEGRATOR=exact
H=0.5

IFS=',' read -ra SEED_LIST <<< "${SEED_VALUES:?ERROR: set SEED_VALUES}"
N_LIST=(1 2 3 4)
ARCH_LIST=(alin adnn)

echo "=== fix_riccati_split: seeds=${SEED_VALUES} parallel=${MAX_PARALLEL} ==="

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
        echo "[fix-ric-split] s=${SEED} N=${N} a=${ARCH}"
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

echo "[fix-ric-split] launched ${TOTAL}, skipped ${SKIP}, failed ${FAIL}"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== FIX RICCATI SPLIT DONE ==="
