#!/bin/bash
#SBATCH --job-name=hb-sf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/hb_sf_%A_%a.out
#SBATCH --error=results/slurm/hb_sf_%A_%a.err

# Historical bank SELF-FINANCING — single (grid_point, seed) per array task.
# adnn N=4, 2500 epochs + warm restarts, alpha=0.0, phi=0.005, v_bar=10.0.
# Capital constraint: |Q| <= (W0_spread + W_t) / margin_spread.
# Submitted by resubmit_historical_bank_selffinancing.sh.
#
# Resources: 4 CPUs, 24G — one seed at a time.
# If tasks get stuck on dense-packed nodes, just resubmit (skips completed).
# --preload copies memmapped features into RAM to avoid Lustre random I/O.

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
export PYTHONUNBUFFERED=1

# --- Configuration ---
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_selffinancing_configs}
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

# Read this task's (IDX, H, SEED) from the task list
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$IDX" ] || [ -z "$H" ] || [ -z "$SEED" ]; then
  echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
  echo "LINE='${LINE}'"
  exit 1
fi

CONFIG_PATH="${CONFIG_DIR}/gp_${IDX}.yaml"
if [ ! -f "$CONFIG_PATH" ]; then
  echo "ERROR: config not found: ${CONFIG_PATH}"
  exit 1
fi

echo "============================================"
echo " hb-sf  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " config=${CONFIG_PATH}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_train_selffinancing.py \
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
  --num-epochs 2500 \
  --run-id "hist_bank_sf_gp${IDX}" \
  --feature-run-id "hist_bank_gp${IDX}" \
  --device cpu \
  --preload \
  --force

echo "[hb-sf] gp_${IDX} seed=${SEED} completed $(date)"
