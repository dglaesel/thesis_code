#!/bin/bash
#SBATCH --job-name=p2-L1-fix
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/fix_L1_split_%j.out
#SBATCH --error=results/slurm/fix_L1_split_%j.err

# Fix missing L1 multi-scale training tasks — split by H and seed range.
# Parameterised via env vars:
#   H_VALUES     comma-separated H values  (required)
#   SEED_VALUES  comma-separated seeds      (default: 0,1,2,3,4)
#   MAX_PARALLEL max concurrent tasks       (default: 5)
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
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-5}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

LEVEL=L1
INTEGRATOR=exact

IFS=',' read -ra H_LIST <<< "${H_VALUES:?ERROR: set H_VALUES}"
IFS=',' read -ra SEED_LIST <<< "${SEED_VALUES:-0,1,2,3,4}"
N_LIST=(1 2 3 4)
ARCH_LIST=(alin adnn)

echo "=== fix_L1_split: H=${H_VALUES} seeds=${SEED_VALUES:-0,1,2,3,4} parallel=${MAX_PARALLEL} ==="

RUNNING=0
FAIL=0
TOTAL=0
SKIP=0

for H in "${H_LIST[@]}"; do
  HD="H_$(echo $H | sed 's/\./p/')"
  for SEED in "${SEED_LIST[@]}"; do
    for N in "${N_LIST[@]}"; do
      for ARCH in "${ARCH_LIST[@]}"; do
        OUTDIR="results/phase2/runs/${RUN_ID}/level_${LEVEL}/${HD}/seed_${SEED}/integrator_${INTEGRATOR}/N_${N}/arch_${ARCH}"
        if [ -f "${OUTDIR}/summary.json" ]; then
          SKIP=$(( SKIP + 1 ))
          continue
        fi

        (
          echo "[fix-L1-split] H=${H} s=${SEED} N=${N} a=${ARCH}"
          python scripts/phase2_train.py \
            --config "${CONFIG_PATH}" \
            --level "${LEVEL}" \
            --H "${H}" \
            --seed "${SEED}" \
            --N "${N}" \
            --arch "${ARCH}" \
            --integrator "${INTEGRATOR}" \
            --split-mode "${SPLIT_MODE}" \
            --run-id "${RUN_ID}" \
            --windows "${WINDOWS}" \
            --hidden "${HIDDEN}" \
            --feature-run-id "${FEATURE_RUN_ID}" \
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

echo "[fix-L1-split] launched ${TOTAL}, skipped ${SKIP}, failed ${FAIL}"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== FIX L1 SPLIT DONE ==="
