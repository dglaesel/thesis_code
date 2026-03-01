#!/bin/bash
#SBATCH --job-name=hest-agg
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/h_estimator_aggregate_%j.out
#SBATCH --error=results/slurm/h_estimator_aggregate_%j.err

# Phase 2: Aggregate all per-H npz files and run comprehensive analysis.
# Depends on h_estimator_workers completing first.

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

RESULTS_DIR="${PROJECT_DIR}/results/h_estimator"

echo "============================================================"
echo "  fBM H-Estimator — Aggregation"
echo "  Python: $(python --version 2>&1)"
echo "  Start:  $(date)"
echo "============================================================"

N_FILES=$(ls "${RESULTS_DIR}"/h_*.npz 2>/dev/null | wc -l)
echo "  NPZ files found: ${N_FILES}"

if (( N_FILES == 0 )); then
    echo "ERROR: No h_*.npz files in ${RESULTS_DIR}. Run workers first."
    exit 1
fi

python scripts/h_estimator_aggregate.py \
    --indir "${RESULTS_DIR}" --outdir "${RESULTS_DIR}" \
    2>&1 | tee "${RESULTS_DIR}/aggregate.log"

echo ""
echo "============================================================"
echo "  Aggregation complete: $(date)"
echo "  Results: ${RESULTS_DIR}/"
echo "============================================================"
