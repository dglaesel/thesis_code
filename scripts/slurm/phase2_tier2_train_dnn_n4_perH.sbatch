#!/bin/bash
#SBATCH --job-name=t2-d4
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=50G
#SBATCH --time=18:00:00
#SBATCH --output=results/slurm/tier2_train_dnn_n4_%j.out
#SBATCH --error=results/slurm/tier2_train_dnn_n4_%j.err

# Tier 2 train — adnn N=4, single H value, 5 seeds.
# Submit once per H: H=0.125, 0.25, 0.375, 0.5, 0.75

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

CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
H=${H:?ERROR: set H}
SPLIT_MODE=${SPLIT_MODE:-index}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

mkdir -p results/slurm

SEED_LIST=(0 1 2 3 4)
FAIL=0

for SEED in "${SEED_LIST[@]}"; do
  (
    echo "[t2-d4] H=${H} seed=${SEED} N=4"
    python scripts/phase2_train.py \
      --config "${CONFIG_PATH}" \
      --level L1 \
      --H "${H}" \
      --seed "${SEED}" \
      --N 4 \
      --arch adnn \
      --integrator exact \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${RUN_ID}" \
      --tier T2 \
      --windows "${WINDOWS}" \
      --hidden "${HIDDEN}" \
      --feature-run-id "${FEATURE_RUN_ID}" \
      --device "cpu" \
      --force \
      --num-epochs 1500
  ) &
done

wait || FAIL=$((FAIL + 1))

echo "[t2-d4] H=${H} completed, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
