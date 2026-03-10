#!/bin/bash
#SBATCH --job-name=padj-trn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=60:00:00
#SBATCH --output=results/slurm/padj_trn_%A_%a.out
#SBATCH --error=results/slurm/padj_trn_%A_%a.err

# Petroleum adjusted — Q-MAX training, array job.
# One (grid_point, seed) per array task.
# adnn N=4, 2500 epochs + warm restarts, q_max=3.0.
#
# Prerequisites:
#   - Adjusted features precomputed (petroleum_adjusted_precompute)
#   - Per-grid-point configs in config/historical_bank_adjusted_configs/
#   - Task list at results/historical_adjusted/petroleum/adjusted_tasklist.txt
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   # Generate task list first:
#   python3 -c "
#   import json
#   g = json.load(open('results/historical_adjusted/petroleum/param_grid.json'))
#   with open('results/historical_adjusted/petroleum/adjusted_tasklist.txt','w') as f:
#       for i,gp in enumerate(g['grid_points']):
#           for s in [0,1,2]:
#               f.write(f'{i:03d} {gp[\"H\"]} {s}\n')
#   "
#   N=$(wc -l < results/historical_adjusted/petroleum/adjusted_tasklist.txt)
#   sbatch --array=0-$((N-1))%20 scripts/slurm/petroleum_adjusted_train_qmax.sbatch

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

CONFIG_DIR="config/historical_bank_adjusted_configs"
TASKLIST="results/historical_adjusted/petroleum/adjusted_tasklist.txt"
RUNS_ROOT="results/phase2/runs_adjusted_qmax"
WINDOWS="5,20,50"
HIDDEN=64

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
echo " padj-trn  gp_${IDX}  H=${H}  seed=${SEED}"
echo " array_task=${SLURM_ARRAY_TASK_ID}"
echo " config=${CONFIG_PATH}"
echo " runs_root=${RUNS_ROOT}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_train_qmax.py \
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
    --run-id "hist_adj_gp${IDX}" \
    --runs-root "${RUNS_ROOT}" \
    --device cpu \
    --preload \
    --force

echo "[padj-trn] gp_${IDX} seed=${SEED} completed $(date)"
