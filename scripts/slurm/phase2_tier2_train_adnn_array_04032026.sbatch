#!/bin/bash
#SBATCH --job-name=t2-adnn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=36:00:00
#SBATCH --output=results/slurm/adnn_%A_%a.out
#SBATCH --error=results/slurm/adnn_%A_%a.err

# Single adnn seed per array task.
# Submitted by resubmit_adnn_04032026.sh — reads (H, seed) from TASKLIST.
# N is passed via environment; --time and --mem overridden per N by the submit script.
#
# Observed runtimes (single seed):
#   N=1: 1.3h – 14.1h    N=2: 1.1h – 11.4h
#   N=3: 6.2h – 23.8h    N=4: 3.4h – 22.5h
#
# SBATCH defaults above are worst-case (N=4); submit script overrides per N.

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

# --- Parameters ---
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
N=${N:?ERROR: set N}
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

# Read this task's (H, seed) from the task list
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
H=$(echo "$LINE" | awk '{print $1}')
SEED=$(echo "$LINE" | awk '{print $2}')

if [ -z "$H" ] || [ -z "$SEED" ]; then
  echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
  echo "LINE='${LINE}'"
  exit 1
fi

echo "============================================"
echo " adnn  N=${N}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " node=$(hostname)"
echo " mem=${SLURM_MEM_PER_NODE:-?}M"
echo " time_limit=${SLURM_JOB_TIME_LIMIT:-?}"
echo " started=$(date)"
echo "============================================"

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --level L1 \
  --H "${H}" \
  --seed "${SEED}" \
  --N "${N}" \
  --arch adnn \
  --integrator exact \
  --split-mode index \
  --run-id "${RUN_ID}" \
  --tier T2 \
  --windows "${WINDOWS}" \
  --hidden "${HIDDEN}" \
  --feature-run-id "${FEATURE_RUN_ID}" \
  --device cpu \
  --force \
  --preload \
  --num-epochs 1500

echo "[adnn] N=${N} H=${H} seed=${SEED} completed $(date)"
