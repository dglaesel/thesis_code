#!/bin/bash
#SBATCH --job-name=p2-fix-ms
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=22
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=results/slurm/fix_train_ms_%j.out
#SBATCH --error=results/slurm/fix_train_ms_%j.err

# Fix: complete missing multi-scale training tasks for one level.
# Skips tasks where summary.json already exists.
# Submit once per level:
#   LEVEL=L1 RUN_ID=20260224_123331 sbatch scripts/slurm/fix_train_ms.sbatch
#   LEVEL=L2 RUN_ID=20260224_123331 sbatch scripts/slurm/fix_train_ms.sbatch
#   LEVEL=L3 RUN_ID=20260224_123331 sbatch scripts/slurm/fix_train_ms.sbatch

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
LEVEL=${LEVEL:?ERROR: set LEVEL (L1, L2, or L3)}
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-20}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

declare -A INTEGRATOR_MAP=( [L1]=exact [L2]=milstein [L3]=milstein )
INTEGRATOR=${INTEGRATOR_MAP[$LEVEL]}

H_LIST=(0.125 0.25 0.375 0.5 0.75)
N_LIST=(1 2 3 4)
SEED_LIST=(0 1 2 3 4)
ARCH_LIST=(alin adnn)

# --- Preflight: verify precompute features exist ---
echo "=== Preflight: checking precompute features ==="
FEAT_MISS=0
for H in "${H_LIST[@]}"; do
  HD="H_$(echo $H | sed 's/\./p/')"
  for SEED in "${SEED_LIST[@]}"; do
    FDIR="results/phase2/features/${FEATURE_RUN_ID}/level_${LEVEL}/${HD}/seed_${SEED}/integrator_${INTEGRATOR}"
    if [ ! -f "${FDIR}/windows_meta.json" ]; then
      echo "FATAL: missing features at ${FDIR}"
      FEAT_MISS=$(( FEAT_MISS + 1 ))
    fi
  done
done
if (( FEAT_MISS > 0 )); then
  echo "ERROR: ${FEAT_MISS} feature dirs missing. Cannot proceed."
  exit 1
fi
echo "All 25 feature dirs present. Proceeding."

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
          echo "[fix-train-ms] ${LEVEL} H=${H} s=${SEED} N=${N} a=${ARCH}"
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

echo "[fix-train-ms] ${LEVEL}: launched ${TOTAL}, skipped ${SKIP}, failed ${FAIL}"
if (( FAIL > 0 )); then
  exit 1
fi
echo "=== FIX TRAIN MS ${LEVEL} DONE ==="
