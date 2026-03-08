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

echo "============================================"
echo " Carry-forward evaluation (K=500)"
echo " overlay=${OVERLAY}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate_carryforward.py \
  --data-dir data/historical \
  --results-dir results/historical \
  --config config/historical_bank.yaml \
  --runs-root results/phase2/runs \
  --features-root results/phase2/features \
  --pair-name petroleum \
  --N 4 \
  --arch adnn \
  --windows "${WINDOWS}" \
  --hidden 64 \
  --seeds "${SEEDS}" \
  --overlay "${OVERLAY}"

echo "[hb-cf] completed $(date)"
