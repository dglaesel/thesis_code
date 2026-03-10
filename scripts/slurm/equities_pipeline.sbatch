#!/bin/bash
#SBATCH --job-name=eq-pipe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/eq_pipe_%j.out
#SBATCH --error=results/slurm/eq_pipe_%j.err

# Equities pipeline (per selected pair):
#   Step 1: Prepare data (if intraday Databento data available)
#   Step 2: Calibrate
#   Step 3: Backtest (model validation)
#   Step 4: Grid construction
#   → Auto-tar + scp command
#
# Set PAIR_NAME before submission:
#   sbatch --export=ALL,PAIR_NAME=XLE_VDE scripts/slurm/equities_pipeline.sbatch
#
# Prerequisites:
#   - Equity data in data/equities/${PAIR_NAME}/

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

PAIR_NAME=${PAIR_NAME:?ERROR: set PAIR_NAME (e.g. XLE_VDE)}
DATA_DIR="data/equities/${PAIR_NAME}"
RESULTS_DIR="results/equities/${PAIR_NAME}"

echo "============================================"
echo " Equities Pipeline: ${PAIR_NAME}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${RESULTS_DIR}"

if [ ! -d "${DATA_DIR}" ]; then
    echo "ERROR: ${DATA_DIR} not found"
    exit 1
fi

# --- Step 1: Calibrate ---
echo ""
echo "========== Step 1/3: Calibrate =========="
T1_START=$(date +%s)
python scripts/equities_calibrate.py \
    --data-dir "${DATA_DIR}" \
    --out-dir "${RESULTS_DIR}" \
    --pair-name "${PAIR_NAME}"
T1_END=$(date +%s)
echo "[step1] done in $((T1_END - T1_START))s"

# --- Step 2: Backtest ---
echo ""
echo "========== Step 2/3: Backtest =========="
T2_START=$(date +%s)
python scripts/historical_backtest_v2.py \
    --data-dir "data/equities" \
    --results-dir "results/equities" \
    --n-eval 400 --n-paths 1000 --seed 42 \
    --horizons "5,10"
T2_END=$(date +%s)
echo "[step2] done in $((T2_END - T2_START))s"

# --- Step 3: Grid ---
echo ""
echo "========== Step 3/3: Grid Construction =========="
T3_START=$(date +%s)
python scripts/historical_grid.py \
    --results-dir "results/equities" \
    --out-dir "results/equities" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42
T3_END=$(date +%s)
echo "[step3] done in $((T3_END - T3_START))s"

# --- Auto-tar ---
OUT="results/equities/${PAIR_NAME}_pipeline_results.tar.gz"
tar czf "${OUT}" "${RESULTS_DIR}/" 2>/dev/null || true

ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"

T_TOTAL=$((T3_END - T1_START))
echo ""
echo "============================================"
echo " Equities Pipeline Complete: ${PAIR_NAME}"
echo "  Total: ${T_TOTAL}s"
echo "  Finished: $(date)"
echo "============================================"
