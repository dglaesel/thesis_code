#!/bin/bash
#SBATCH --job-name=bench-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=36:00:00
#SBATCH --array=0-0
#SBATCH --output=results/slurm/bench_cpu_%A_%a.out
#SBATCH --error=results/slurm/bench_cpu_%A_%a.err

# CPU benchmark for policy bank training.
# Same as historical_bank_train_array but with configurable epochs
# and a separate run-id to avoid overwriting production data.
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

# --- Configuration ---
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_configs}
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}
NUM_EPOCHS=${NUM_EPOCHS:-2500}
RUN_TAG=${RUN_TAG:-benchmark_cpu}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

CONFIG_PATH="${CONFIG_DIR}/gp_${IDX}.yaml"

echo "============================================"
echo " BENCHMARK CPU"
echo " gp_${IDX}  H=${H}  seed=${SEED}"
echo " epochs=${NUM_EPOCHS}  device=cpu"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

START_TS=$(date +%s)

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --tier T2 \
  --level L1 \
  --integrator exact \
  --H "${H}" \
  --seed "${SEED}" \
  --N 4 \
  --arch adnn \
  --windows "${WINDOWS}" \
  --hidden "${HIDDEN}" \
  --num-epochs "${NUM_EPOCHS}" \
  --run-id "${RUN_TAG}_gp${IDX}" \
  --device cpu \
  --preload \
  --force

END_TS=$(date +%s)
WALL=$((END_TS - START_TS))
echo ""
echo "============================================"
echo " BENCHMARK CPU RESULT"
echo " gp_${IDX}  H=${H}  seed=${SEED}"
echo " wall_seconds=${WALL}"
echo " wall_hours=$(python3 -c "print(f'{${WALL}/3600:.2f}')")"
echo " finished=$(date)"
echo "============================================"
