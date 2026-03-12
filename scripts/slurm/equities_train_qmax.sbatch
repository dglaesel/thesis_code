#!/bin/bash
#SBATCH --job-name=eq-qm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/eq_qm_%A_%a.out
#SBATCH --error=results/slurm/eq_qm_%A_%a.err

# Equities (V_MA) Q-MAX constrained training via run_train.py (OOP).
# adnn N=4, 2500 epochs + warm restarts, random Q0.
# Submitted by resubmit script (same pattern as petroleum).
#
# Resources: 4 CPUs, 24G -- one seed at a time.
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
CONFIG_DIR="config/equities_V_MA_qmax_configs"
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}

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

CONFIG="${CONFIG_DIR}/gp_${IDX}.yaml"

echo "============================================"
echo " eq-qm  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " config=${CONFIG}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/run_train.py \
  --config "${CONFIG}" \
  --H "${H}" \
  --seed "${SEED}" \
  --run-id "eq_vma_qm_gp${IDX}" \
  --feature-run-id "eq_vma_gp${IDX}" \
  --preload --force

echo "[eq-qm] gp_${IDX} seed=${SEED} completed $(date)"
