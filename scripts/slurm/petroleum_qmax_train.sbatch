#!/bin/bash
#SBATCH --job-name=pt-qm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-149%75
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/pt_qm_%A_%a.out
#SBATCH --error=results/slurm/pt_qm_%A_%a.err

# Petroleum Q-MAX training via run_train.py (OOP).
# K=70 (10 days hourly), M=524288, 3000 epochs, q_max=3.0.
# Per-grid configs in config/petroleum_qmax_configs/ (tier2 overridden per grid point).
#
# Usage (standalone):
#   sbatch --export=ALL,TASKLIST=config/petroleum_qmax_tasklist.txt \
#          --array=0-149%20 scripts/slurm/petroleum_qmax_train.sbatch
#
# Usage (chained after precompute):
#   JOB_PRE=$(sbatch --parsable scripts/slurm/petro_qmax_precompute.sbatch)
#   sbatch --dependency=afterok:${JOB_PRE} \
#          --export=ALL,TASKLIST=config/petroleum_qmax_tasklist.txt \
#          --array=0-149%20 scripts/slurm/petroleum_qmax_train.sbatch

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
export PYTHONUNBUFFERED=1

# --- Configuration ---
CONFIG_DIR="config/petroleum_qmax_configs"
TASKLIST="${TASKLIST:-config/petroleum_qmax_tasklist.txt}"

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
echo " pt-qm  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " config=${CONFIG}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/run_train.py \
  --config "${CONFIG}" \
  --H "${H}" \
  --seed "${SEED}" \
  --run-id "petro_qm_gp${IDX}" \
  --feature-run-id "petro_qm_gp${IDX}" \
  --preload --force

echo "[pt-qm] gp_${IDX} seed=${SEED} completed $(date)"
