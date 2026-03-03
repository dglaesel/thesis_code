#!/bin/bash
#SBATCH --job-name=hist-pipe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/historical_pipeline_%j.out
#SBATCH --error=results/slurm/historical_pipeline_%j.err

# Historical study pipeline (5 steps):
#   0. Cointegration analysis (full/yearly/monthly)
#   1. H estimation comparison (Whittle vs log_qv vs seg_sig)
#   2. Rolling calibration (H + CIR + ESTAR + hedge ratio)
#   2b. Model validation backtest (forward-simulate from calibrated params)
#   3. PCA + LHS grid construction
#   → tar archive
#
# All steps are sequential, single-process Python scripts.
# Expected runtime: ~30-60 min total (depends on data size).
#
# Prerequisites:
#   - data/historical/{soybean_crush,petroleum}/hourly.csv must exist
#   - data/historical/{soybean_crush,petroleum}/daily_rv.csv must exist
#   (these are produced by scripts/prepare_historical_data.py, run locally)
#
# Usage (from project root on HPC):
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/historical_pipeline.sbatch
#
# Or with custom directories:
#   sbatch --export=ALL,DATA_DIR=data/historical,OUT_DIR=results/historical \
#       scripts/slurm/historical_pipeline.sbatch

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
echo " Historical Study Pipeline"
echo "============================================"
echo "  Project dir:  ${PROJECT_DIR}"
echo "  Data dir:     ${DATA_DIR}"
echo "  Output dir:   ${OUT_DIR}"
echo "  Python:       $(python --version)"
echo "  Started:      $(date)"
echo ""

mkdir -p "${OUT_DIR}" results/slurm

# --- Remove stale tar files from previous (pre-bias-correction) runs ---
rm -f "${OUT_DIR}/historical_results_20260302_023428.tar.gz" \
      "${OUT_DIR}/historical_results_20260302_101358.tar.gz" \
      2>/dev/null || true

# --- Verify input data exists ---
MISSING=0
for PAIR in petroleum; do
    for FILE in hourly.csv daily_rv.csv; do
        if [ ! -f "${DATA_DIR}/${PAIR}/${FILE}" ]; then
            echo "ERROR: Missing ${DATA_DIR}/${PAIR}/${FILE}"
            MISSING=1
        fi
    done
done
if [ "${MISSING}" -eq 1 ]; then
    echo ""
    echo "ERROR: Missing input files. Run prepare_historical_data.py locally first,"
    echo "       then scp data/historical/ to HPC."
    exit 1
fi
echo "[check] All input files present."
echo ""

# ============================================================
# Step 0: Cointegration Analysis (full / yearly / monthly)
# ============================================================
echo "============================================"
echo " Step 0/4: Cointegration Analysis"
echo "============================================"
T0_START=$(date +%s)

python scripts/historical_cointegration.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}"

T0_END=$(date +%s)
echo ""
echo "[step0] Cointegration analysis done in $((T0_END - T0_START))s"
echo ""

# ============================================================
# Step 1: H Estimation Comparison (Whittle vs log_qv vs seg_sig)
# ============================================================
echo "============================================"
echo " Step 1/4: H Estimation Comparison"
echo "============================================"
T1_START=$(date +%s)

python scripts/historical_h_comparison.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}" \
    --lookback 60 \
    --step 5

T1_END=$(date +%s)
echo ""
echo "[step1] H comparison done in $((T1_END - T1_START))s"
echo ""

# ============================================================
# Step 2: Rolling Calibration (H + CIR + ESTAR + hedge ratio)
# ============================================================
echo "============================================"
echo " Step 2/4: Rolling Calibration"
echo "============================================"
T2_START=$(date +%s)

python scripts/historical_calibrate.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}"

T2_END=$(date +%s)
echo ""
echo "[step2] Calibration done in $((T2_END - T2_START))s"
echo ""

# ============================================================
# Step 2b: Model Validation Backtest
# ============================================================
echo "============================================"
echo " Step 2b/4: Model Validation Backtest"
echo "============================================"
T2B_START=$(date +%s)

python scripts/historical_backtest.py \
    --data-dir "${DATA_DIR}" --results-dir "${OUT_DIR}" \
    --n-eval 200 --n-paths 1000 --seed 42

T2B_END=$(date +%s)
echo ""
echo "[step2b] Backtest done in $((T2B_END - T2B_START))s"
echo ""

# ============================================================
# Step 3: PCA + LHS Grid Construction
# ============================================================
echo "============================================"
echo " Step 3/4: Grid Construction"
echo "============================================"
T3_START=$(date +%s)

python scripts/historical_grid.py \
    --results-dir "${OUT_DIR}" \
    --out-dir "${OUT_DIR}" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42

T3_END=$(date +%s)
echo ""
echo "[step3] Grid construction done in $((T3_END - T3_START))s"
echo ""

# ============================================================
# Create tar archive
# ============================================================
echo "============================================"
echo " Packaging results"
echo "============================================"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAR_NAME="historical_results_${TIMESTAMP}.tar.gz"
BASE_DIR="$(basename ${OUT_DIR})"

tar -czf "${OUT_DIR}/${TAR_NAME}" \
    -C "$(dirname ${OUT_DIR})" \
    "${BASE_DIR}/petroleum/cointegration.json" \
    "${BASE_DIR}/petroleum/cointegration_yearly.csv" \
    "${BASE_DIR}/petroleum/cointegration_monthly.csv" \
    "${BASE_DIR}/petroleum/h_comparison.csv" \
    "${BASE_DIR}/petroleum/calibrations.json" \
    "${BASE_DIR}/petroleum/backtest.json" \
    "${BASE_DIR}/petroleum/param_grid.json" \
    "${BASE_DIR}/cointegration_summary.json" \
    "${BASE_DIR}/h_comparison_summary.json" \
    2>/dev/null || true

# Fallback: tar everything if specific file list fails
if [ ! -f "${OUT_DIR}/${TAR_NAME}" ] || [ ! -s "${OUT_DIR}/${TAR_NAME}" ]; then
    echo "[tar] Specific file list failed, archiving full output directory..."
    tar -czf "${OUT_DIR}/${TAR_NAME}" \
        -C "$(dirname ${OUT_DIR})" \
        "${BASE_DIR}"
fi

TAR_SIZE=$(du -h "${OUT_DIR}/${TAR_NAME}" | cut -f1)
echo "[tar] Created ${OUT_DIR}/${TAR_NAME} (${TAR_SIZE})"

# ============================================================
# Summary
# ============================================================
T_TOTAL=$((T3_END - T0_START))
echo ""
echo "============================================"
echo " Pipeline Complete"
echo "============================================"
echo "  Step 0  (cointegration): $((T0_END - T0_START))s"
echo "  Step 1  (H comparison):  $((T1_END - T1_START))s"
echo "  Step 2  (calibration):   $((T2_END - T2_START))s"
echo "  Step 2b (backtest):      $((T2B_END - T2B_START))s"
echo "  Step 3  (grid):          $((T3_END - T3_START))s"
echo "  Total:                   ${T_TOTAL}s"
echo "  Tar:                    ${OUT_DIR}/${TAR_NAME}"
echo "  Finished:               $(date)"
echo ""
echo "To download results:"
echo "  scp $(hostname):${PROJECT_DIR}/${OUT_DIR}/${TAR_NAME} ."
