#!/bin/bash
#SBATCH --job-name=hb-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/hb_cf_%j.out
#SBATCH --error=results/slurm/hb_cf_%j.err

# Carry-forward evaluation: Q and W persist across episodes.
# Uses the SAME trained policies — no retraining needed.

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
export PYTHONUNBUFFERED=1

OVERLAY=${OVERLAY:-all}
SEEDS=${SEEDS:-0,1,2}
WINDOWS=${WINDOWS:-5,20,50}
RUNS_ROOT=${RUNS_ROOT:-results/phase2/runs}
CONFIG=${CONFIG:-config/historical_bank.yaml}
RUN_ID_PREFIX=${RUN_ID_PREFIX:-hist_bank_gp}
# Set LIQUIDATION_RUNS_ROOT to use conservative policy for the final episode
LIQUIDATION_RUNS_ROOT=${LIQUIDATION_RUNS_ROOT:-}
LIQUIDATION_RUN_ID_PREFIX=${LIQUIDATION_RUN_ID_PREFIX:-hist_bank_gp}

echo "============================================"
echo " Carry-forward evaluation (K=500)"
echo " overlay=${OVERLAY}"
echo " runs_root=${RUNS_ROOT}"
echo " run_id_prefix=${RUN_ID_PREFIX}"
echo " liquidation=${LIQUIDATION_RUNS_ROOT:-none}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

LIQ_FLAG=""
if [ -n "${LIQUIDATION_RUNS_ROOT}" ]; then
  LIQ_FLAG="--liquidation-runs-root ${LIQUIDATION_RUNS_ROOT} --liquidation-run-id-prefix ${LIQUIDATION_RUN_ID_PREFIX}"
fi

python scripts/historical_bank_evaluate_carryforward.py \
  --data-dir data/historical \
  --results-dir results/historical \
  --config "${CONFIG}" \
  --runs-root "${RUNS_ROOT}" \
  --features-root results/phase2/features \
  --pair-name petroleum \
  --N 4 \
  --arch adnn \
  --windows "${WINDOWS}" \
  --hidden 64 \
  --seeds "${SEEDS}" \
  --overlay "${OVERLAY}" \
  --run-id-prefix "${RUN_ID_PREFIX}" \
  ${LIQ_FLAG}

echo "[hb-cf] completed $(date)"
