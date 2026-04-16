#!/bin/bash
#SBATCH --job-name=pca-eq-p0
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/pca_eq_phase0_%j.out
#SBATCH --error=results/slurm/pca_eq_phase0_%j.err

# PCA Equities Phase 0: compute PCA residuals + run diagnostics.
#
# Prerequisites:
#   1. Download basket data LOCALLY: python scripts/experimental/pca_equities/download_basket.py
#   2. scp the CSV to HPC: scp data/equities/payment_basket/daily_close.csv \
#        ma_dglaesel@uc3.scc.kit.edu:$(ws_find thesis)/thesis-empirical/data/equities/payment_basket/
#   3. Then submit this job: sbatch scripts/slurm/pca_equities_phase0.sbatch
#
# Outputs:
#   results/experimental/pca_equities/pca_residual_k{2,3,4,5}.csv
#   results/experimental/pca_equities/pca_computation_summary.json
#   results/experimental/pca_equities/diagnostics/comparison_table.json
#
# Usage:
#   sbatch scripts/slurm/pca_equities_phase0.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

DATA_DIR="data/equities/payment_basket"
OUT_DIR="results/experimental/pca_equities"

echo "============================================"
echo " PCA Equities — Phase 0"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Verify basket data exists ---
if [ ! -f "${DATA_DIR}/daily_close.csv" ]; then
    echo "ERROR: ${DATA_DIR}/daily_close.csv not found."
    echo "Download locally and scp to HPC first. See header comments."
    exit 1
fi

ROWS=$(wc -l < "${DATA_DIR}/daily_close.csv")
echo "  Basket data: ${ROWS} rows"

# --- Verify dependencies ---
python -c "import statsmodels; print(f'  statsmodels {statsmodels.__version__}')" || {
    echo "ERROR: statsmodels not installed. Run: pip install statsmodels"
    exit 1
}
python -c "import scipy; print(f'  scipy {scipy.__version__}')"

# --- Ensure output dirs ---
mkdir -p "${OUT_DIR}/diagnostics"

# --- Step 1: Compute PCA residuals for k=2,3,4,5 ---
echo ""
echo "=== Step 1: Computing PCA residuals ==="
python scripts/experimental/pca_equities/compute_pca_residual.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}" \
    --k-values "2,3,4,5"

echo ""
echo "  PCA residuals computed at $(date)"

# --- Step 2: Run diagnostics (STOP/GO gate) ---
echo ""
echo "=== Step 2: Diagnostics ==="

# Try to use V/MA eval JSON for baseline comparison if available
VMA_EVAL=""
for candidate in \
    "results/equities/V_MA/eval_1404/carryforward_overlay_none.json" \
    "results/equities/V_MA/eval/carryforward_overlay_none.json"; do
    if [ -f "${candidate}" ]; then
        VMA_EVAL="--vma-eval-json ${candidate}"
        echo "  Using V/MA baseline from: ${candidate}"
        break
    fi
done

# Fallback: try daily CSV
VMA_DAILY=""
if [ -z "${VMA_EVAL}" ]; then
    for candidate in \
        "data/equities/V_MA/daily.csv" \
        "data/equities/processed/V_MA/daily.csv"; do
        if [ -f "${candidate}" ]; then
            VMA_DAILY="--vma-daily-csv ${candidate}"
            echo "  Using V/MA baseline from: ${candidate}"
            break
        fi
    done
fi

python scripts/experimental/pca_equities/diagnostics.py \
    --pca-dir "${OUT_DIR}" \
    ${VMA_EVAL} ${VMA_DAILY} \
    --oos-start "2021-01-01" \
    --out-dir "${OUT_DIR}/diagnostics"

echo ""
echo "  Diagnostics complete at $(date)"

# --- Tar results ---
TAR_NAME="pca_phase0_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/experimental/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUT_DIR}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo ""
echo "  Tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/equities_historical_april/

==============================================================================
EOF

echo "[pca-eq-p0] completed $(date)"
