#!/bin/bash
#SBATCH --job-name=t2-alin
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=16:00:00
#SBATCH --output=results/slurm/alin_%A_%a.out
#SBATCH --error=results/slurm/alin_%A_%a.err

# Single alin seed per array task.
# Submitted by resubmit_alin.sh — reads (H, N, seed) from TASKLIST.
#
# Resources: 2 CPUs, 12G (default, overridden per-N by resubmit_alin.sh), 4h.
# --preload copies memmapped features into RAM, eliminating Lustre random I/O.
# Preloaded sizes (M=131072, K=500, d=2, 3 windows, fp32):
#   N=1: ~2.2 GB   N=2: ~3.2 GB   N=3: ~5.1 GB   N=4: ~8.1 GB
# Walltime 4h is conservative (most finish <1h with preload).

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
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}
WINDOWS=${WINDOWS:-5,20,50}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

# Read this task's (H, N, seed) from the task list
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
H=$(echo "$LINE" | awk '{print $1}')
N=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

if [ -z "$H" ] || [ -z "$N" ] || [ -z "$SEED" ]; then
  echo "ERROR: could not parse task ${SLURM_ARRAY_TASK_ID} from ${TASKLIST}"
  echo "LINE='${LINE}'"
  exit 1
fi

echo "============================================"
echo " alin  H=${H}  N=${N}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --level L1 \
  --H "${H}" \
  --seed "${SEED}" \
  --N "${N}" \
  --arch alin \
  --integrator exact \
  --split-mode index \
  --run-id "${RUN_ID}" \
  --tier T2 \
  --windows "${WINDOWS}" \
  --feature-run-id "${FEATURE_RUN_ID}" \
  --device cpu \
  --force \
  --preload \
  --num-epochs 1500

echo "[alin] H=${H} N=${N} seed=${SEED} completed $(date)"
