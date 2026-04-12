#!/bin/bash
#SBATCH --job-name=pt-eq
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=results/slurm/pt_eq_%j.out
#SBATCH --error=results/slurm/pt_eq_%j.err

###############################################################################
# V/MA (Visa/Mastercard) Pretraining Pipeline — 2D Kalman
#
# V/MA beta is ultra-stable (<0.5% drift at K=500), so no frozen-beta
# needed. We still run the full pipeline for completeness and to generate
# the frozen-beta analysis plot confirming this.
#
# Steps:
#   1. (skip — no contract rolls for equities)
#   2. Calibrate with 2D Kalman (alpha + beta)
#   3. Frozen-beta analysis (confirms K=500 is fine)
#   4. Cointegration + stationarity battery
#   5. Roughness diagnostics
#   6. Model validation backtest
#   7. CIR bias correction
#   8. Grid construction
#   9. Q-MAX derivation
#  10. Per-grid-point config generation + tasklist
#
# Prerequisites:
#   - data/equities/processed/V_MA/15min/aligned.csv (from equities_prepare_data.py)
#   - data/equities/V_MA/daily.csv (from equities_download_yahoo.py)
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/pretraining_equities.sbatch
###############################################################################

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

# --- Paths ---
PAIR="V_MA"
FREQ="15min"
DATA_DIR="data/equities/processed"
RESULTS_DIR="results/equities"
QMAX_CONFIG="config/historical_bank_equities_qmax.yaml"
CONFIG_DIR="config/equities_${PAIR}_qmax_configs"
TASKLIST="results/equities/${PAIR}/tasklist_qmax.txt"
IS_CUTOFF="2021-01-01"
OOS_START="2021-01-01"

# --- Trap ---
tar_results() {
    echo ""
    echo "========== Packaging results =========="
    OUT="${RESULTS_DIR}/equities_pretraining_results.tar.gz"
    tar czf "${OUT}" "${RESULTS_DIR}/${PAIR}/" "${CONFIG_DIR}/" 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} ."
    fi
}
trap tar_results EXIT

echo "============================================"
echo " V/MA Pretraining Pipeline (2D Kalman)"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm "${RESULTS_DIR}/${PAIR}/${FREQ}"
PIPELINE_START=$(date +%s)

# ============================================================
# Step 2: Calibrate (2D Kalman)
# ============================================================
echo ""
echo "========== Step 2/10: Calibrate (2D Kalman) =========="
T_START=$(date +%s)
python scripts/equities_calibrate.py \
    --pair "${PAIR}" --freq "${FREQ}" \
    --data-dir "${DATA_DIR}" --out-dir "${RESULTS_DIR}" \
    --is-cutoff "${IS_CUTOFF}"
echo "[step2] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 3: Frozen-beta analysis
# ============================================================
echo ""
echo "========== Step 3/10: Frozen-Beta Analysis =========="
T_START=$(date +%s)
python scripts/analyze_frozen_beta.py \
    --asset-class equities --pair-name "${PAIR}" --freq "${FREQ}" \
    --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" \
    --oos-start "${OOS_START}" \
    --output-dir "${RESULTS_DIR}/${PAIR}/${FREQ}/frozen_beta"
echo "[step3] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 4: Cointegration battery
# ============================================================
echo ""
echo "========== Step 4/10: Cointegration Battery =========="
T_START=$(date +%s)
python scripts/equities_screening.py \
    --pair "${PAIR}" --data-dir "${DATA_DIR}" \
    --out-dir "${RESULTS_DIR}/${PAIR}/${FREQ}" \
    || echo "[step4] WARNING: cointegration/screening failed"
echo "[step4] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 5: Roughness diagnostics
# ============================================================
echo ""
echo "========== Step 5/10: Roughness Diagnostics =========="
T_START=$(date +%s)
BAR_FILE="${DATA_DIR}/${PAIR}/${FREQ}/aligned.csv"
if [ -f "${BAR_FILE}" ]; then
    python -m scripts.pretraining.run_roughness_diagnostics \
        --data "${BAR_FILE}" \
        --output "${RESULTS_DIR}/${PAIR}/${FREQ}/roughness" \
        --pair-name "${PAIR}" --freq "${FREQ}" \
        || echo "[step5] WARNING: roughness failed"
fi
echo "[step5] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 6: Model validation backtest
# ============================================================
echo ""
echo "========== Step 6/10: Model Validation Backtest =========="
T_START=$(date +%s)
python scripts/historical_backtest_v2.py \
    --asset-class equities --pair-name "${PAIR}" --freq "${FREQ}" \
    --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" \
    --n-eval 200 --n-paths 1000 --seed 42 \
    --horizons "1,5,10"
echo "[step6] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 7: CIR bias correction
# ============================================================
echo ""
echo "========== Step 7/10: CIR Bias Correction =========="
T_START=$(date +%s)
CAL_FILE="${RESULTS_DIR}/${PAIR}/${FREQ}/calibrations.json"
BT_FILE="${RESULTS_DIR}/${PAIR}/${FREQ}/backtest_v2.json"
if [ -f "${CAL_FILE}" ] && [ -f "${BT_FILE}" ]; then
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${CAL_FILE}" --backtest "${BT_FILE}" \
        --output "${RESULTS_DIR}/${PAIR}/${FREQ}/cir_fixes" \
        --asset-class equities --n-obs 252 \
        --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" \
        || echo "[step7] WARNING: CIR bias correction failed"
fi
echo "[step7] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 8: Grid construction
# ============================================================
echo ""
echo "========== Step 8/10: Grid Construction =========="
T_START=$(date +%s)
python scripts/equities_grid.py \
    --pair "${PAIR}" --freq "${FREQ}" \
    --results-dir "${RESULTS_DIR}" --out-dir "${RESULTS_DIR}" \
    --is-cutoff "${IS_CUTOFF}"
echo "[step8] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 9: Q-MAX derivation
# ============================================================
echo ""
echo "========== Step 9/10: Q-MAX Derivation =========="
T_START=$(date +%s)
python scripts/run_derive_qmax.py \
    --bar-file "${DATA_DIR}/${PAIR}/${FREQ}/aligned.csv" \
    --cal-path "${RESULTS_DIR}/${PAIR}/${FREQ}/calibrations.json" \
    --close-a close_a --close-b close_b --time-col timestamp \
    --tz "America/New_York" \
    --is-cutoff "${IS_CUTOFF}" \
    --output-dir "${RESULTS_DIR}/${PAIR}" \
    || echo "[step9] WARNING: Q-MAX failed"
echo "[step9] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 10: Config generation + tasklist
# ============================================================
echo ""
echo "========== Step 10/10: Config Generation =========="
T_START=$(date +%s)
GRID_JSON="${RESULTS_DIR}/${PAIR}/${FREQ}/param_grid.json"
if [ -f "${GRID_JSON}" ]; then
    python scripts/historical_bank_generate_configs.py \
        --grid "${GRID_JSON}" \
        --base-config "${QMAX_CONFIG}" \
        --out-dir "${CONFIG_DIR}"

    python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
with open('${TASKLIST}', 'w') as f:
    for gp in g['grid_points']:
        for seed in [0, 1, 2]:
            f.write(f'{gp[\"idx\"]:03d} {gp[\"H\"]} {seed}\n')
n = len(g['grid_points']) * 3
print(f'  Wrote {n} tasks to ${TASKLIST}')
"
    N_TASKS=$(wc -l < "${TASKLIST}")
    echo "  Next: sbatch --export=ALL,TASKLIST=${TASKLIST} --array=0-$((N_TASKS - 1))%20 scripts/slurm/equities_train_qmax.sbatch"
fi
echo "[step10] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Summary Report
# ============================================================
echo ""
echo "========== Generating Summary Report =========="
python scripts/pretraining_report.py \
    --asset-class equities \
    --results-dir "${RESULTS_DIR}" \
    --pair-name "${PAIR}" --freq "${FREQ}" \
    --output "${RESULTS_DIR}/${PAIR}/${FREQ}/pretraining_report.txt" \
    || echo "[report] WARNING: report generation failed"

PIPELINE_END=$(date +%s)
echo ""
echo "============================================"
echo " V/MA Pretraining Complete"
echo " Total: $(( PIPELINE_END - PIPELINE_START ))s"
echo " Finished: $(date)"
echo "============================================"
