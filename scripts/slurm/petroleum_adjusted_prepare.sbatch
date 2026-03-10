#!/bin/bash
#SBATCH --job-name=petro-adj-prep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/petro_adj_prep_%j.out
#SBATCH --error=results/slurm/petro_adj_prep_%j.err

# Petroleum backward ratio adjustment + hourly aggregation + verification.
#
# Step 1: Backward ratio adjust raw 1-min CSVs
# Step 2: Re-run hourly aggregation on adjusted data
# Step 3: Verification plots
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/petroleum_adjusted_prepare.sbatch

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

echo "============================================"
echo " Petroleum Adjusted Data Preparation"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm data/historical_adjusted/raw data/historical_adjusted/verification

# --- Step 1: Backward ratio adjustment ---
echo ""
echo "============================================"
echo " Step 1/3: Backward Ratio Adjustment"
echo "============================================"
T1_START=$(date +%s)

python scripts/backward_ratio_adjust.py \
    --raw-dir data/historical/raw \
    --out-dir data/historical_adjusted/raw

T1_END=$(date +%s)
echo "[step1] Ratio adjustment done in $((T1_END - T1_START))s"

# --- Step 2: Re-run hourly aggregation on adjusted data ---
echo ""
echo "============================================"
echo " Step 2/3: Hourly Aggregation (adjusted)"
echo "============================================"
T2_START=$(date +%s)

python scripts/prepare_historical_data.py \
    --raw-dir data/historical_adjusted/raw \
    --out-dir data/historical_adjusted \
    --pairs petroleum

T2_END=$(date +%s)
echo "[step2] Aggregation done in $((T2_END - T2_START))s"

# --- Step 3: Verification plots ---
echo ""
echo "============================================"
echo " Step 3/3: Verification Plots"
echo "============================================"
T3_START=$(date +%s)

python scripts/verify_ratio_adjustment.py \
    --raw-dir data/historical/raw \
    --adj-dir data/historical_adjusted \
    --out-dir data/historical_adjusted/verification

T3_END=$(date +%s)
echo "[step3] Verification done in $((T3_END - T3_START))s"

# --- Auto-tar ---
echo ""
echo "============================================"
echo " Packaging results"
echo "============================================"

OUT="results/historical_adjusted/petroleum_adjusted_prep.tar.gz"
mkdir -p "$(dirname ${OUT})"

tar czf "${OUT}" \
    data/historical_adjusted/petroleum/ \
    data/historical_adjusted/verification/ \
    data/historical_adjusted/raw/adjustment_report.json \
    data/historical_adjusted/preprocessing_report.json \
    2>/dev/null || true

ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"

T_TOTAL=$((T3_END - T1_START))
echo ""
echo "============================================"
echo " Preparation Complete"
echo "============================================"
echo "  Step 1 (ratio adjust):  $((T1_END - T1_START))s"
echo "  Step 2 (aggregation):   $((T2_END - T2_START))s"
echo "  Step 3 (verification):  $((T3_END - T3_START))s"
echo "  Total:                  ${T_TOTAL}s"
echo "  Finished:               $(date)"
