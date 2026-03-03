#!/bin/bash
#SBATCH --job-name=cir-exp
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/cir_experiment_%j.out
#SBATCH --error=results/slurm/cir_experiment_%j.err

# CIR α estimation experiment — standalone comparison of methods.
#
# Tests 7 estimation methods × 3 RV sources (leg-A, spread, H-corrected spread)
# on rolling 252-day windows with quarterly steps.
#
# Expected runtime: ~10-20 min (single-threaded, no heavy optimisation).
#
# Prerequisites:
#   - data/historical/petroleum/hourly.csv must exist
#   - data/historical/petroleum/daily_rv.csv must exist
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/historical_cir_experiment.sbatch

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

DATA_DIR=${DATA_DIR:-data/historical}
OUT_DIR=${OUT_DIR:-results/historical}

echo "============================================"
echo " CIR α Estimation Experiment"
echo "============================================"
echo "  Project dir:  ${PROJECT_DIR}"
echo "  Data dir:     ${DATA_DIR}"
echo "  Output dir:   ${OUT_DIR}"
echo "  Python:       $(python --version)"
echo "  Started:      $(date)"
echo ""

mkdir -p "${OUT_DIR}" results/slurm

# --- Verify input data exists ---
for FILE in hourly.csv daily_rv.csv; do
    if [ ! -f "${DATA_DIR}/petroleum/${FILE}" ]; then
        echo "ERROR: Missing ${DATA_DIR}/petroleum/${FILE}"
        exit 1
    fi
done
echo "[check] All input files present."
echo ""

# --- Run experiment ---
T_START=$(date +%s)

python scripts/historical_cir_experiment.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}"

T_END=$(date +%s)

echo ""
echo "============================================"
echo " CIR Experiment Complete"
echo "============================================"
echo "  Runtime:   $((T_END - T_START))s"
echo "  Output:    ${OUT_DIR}/cir_experiment.json"
echo "  Finished:  $(date)"
echo ""
echo "To download results:"
echo "  scp $(hostname):${PROJECT_DIR}/${OUT_DIR}/cir_experiment.json ."
