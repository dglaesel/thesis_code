#!/bin/bash
#SBATCH --job-name=hb-eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/hb_eval_%j.out
#SBATCH --error=results/slurm/hb_eval_%j.err

# Historical bank evaluation — chained K=500 walk-forward on real OOS data.
#
# OOS hourly bars are divided into non-overlapping 500-bar windows (matching
# training K=500, T=1.0).  At the start of each window:
#   1. Look up the most recent calibration (backward-looking only)
#   2. Match to nearest grid-point policy in the bank
#   3. Apply risk overlay (uses only past spread)
#   4. Evaluate on 500 real hourly bars
#
# Runs all overlay variants (none, rho_gate, streamlined) by default.
#
# Prerequisites:
#   - Bank training complete (150 tasks from resubmit_historical_bank)
#   - Rolling calibrations: results/historical/petroleum/calibrations.json
#   - Param grid: results/historical/petroleum/param_grid.json
#   - Hourly data: data/historical/petroleum/hourly.csv
#   - Precomputed norm stats: results/phase2/features/hist_bank_gp*/...
#
# Resources: 4 CPUs, 32G RAM, 4h walltime. Light compute — no simulation,
# just loading policies and running rollouts on real data (M=1 per window).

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
export PYTHONUNBUFFERED=1

# --- Configuration ---
OVERLAY=${OVERLAY:-all}
SEEDS=${SEEDS:-0,1,2}
WINDOWS=${WINDOWS:-5,20,50}

echo "============================================"
echo " Historical bank evaluation (K=500 chained)"
echo " overlay=${OVERLAY}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate.py \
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

echo "[hb-eval] completed $(date)"
