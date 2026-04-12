#!/bin/bash
#SBATCH --job-name=pt-petro
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=results/slurm/pt_petro_%j.out
#SBATCH --error=results/slurm/pt_petro_%j.err

###############################################################################
# Petroleum (HO/RB) Pretraining Pipeline — 2D Kalman + Frozen-Beta
#
# Steps:
#   1. Backward ratio adjustment (contract rolls)
#   2. Aggregate to hourly + 15-min bars
#   3. Recalibrate with 2D Kalman (alpha + beta)
#   4. Frozen-beta analysis (determine optimal episode K)
#   5. Cointegration + stationarity battery
#   6. Roughness diagnostics (noise-robust Hurst, MF-DFA)
#   7. Model validation backtest (forward sim vs realized)
#   8. CIR bias correction (Tang & Chen bootstrap)
#   9. Grid construction (PCA + LHS, 50 points)
#  10. Q-MAX derivation (IS 99% VaR)
#  11. Per-grid-point config generation + tasklist
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/pretraining_petroleum.sbatch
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

# --- Paths (all baked in) ---
RAW_DIR="data/historical/raw"
ADJ_DATA="data/historical_adjusted"
ADJ_RESULTS="results/historical_adjusted"
PAIR="petroleum"
QMAX_CONFIG="config/historical_bank_qmax.yaml"
CONFIG_DIR="config/petroleum_qmax_configs"
TASKLIST="results/historical_adjusted/petroleum/tasklist_qmax.txt"
IS_CUTOFF="2021-01-01"

# --- Trap: tar results on EXIT ---
tar_results() {
    echo ""
    echo "========== Packaging results (trap) =========="
    OUT="${ADJ_RESULTS}/petroleum_pretraining_results.tar.gz"
    tar czf "${OUT}" \
        "${ADJ_DATA}/petroleum/" \
        "${ADJ_RESULTS}/petroleum/" \
        "${CONFIG_DIR}/" \
        2>/dev/null || tar czf "${OUT}" "${ADJ_DATA}" "${ADJ_RESULTS}" 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} ."
    fi
}
trap tar_results EXIT

echo "============================================"
echo " Petroleum Pretraining Pipeline (2D Kalman)"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${ADJ_DATA}" "${ADJ_RESULTS}/petroleum"

PIPELINE_START=$(date +%s)

# ============================================================
# Step 1: Backward ratio adjustment
# ============================================================
echo ""
echo "========== Step 1/11: Backward Ratio Adjustment =========="
T_START=$(date +%s)
python scripts/backward_ratio_adjust.py \
    --raw-dir "${RAW_DIR}" \
    --out-dir "${ADJ_DATA}/raw"
echo "[step1] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 2: Aggregate to hourly + 15-min
# ============================================================
echo ""
echo "========== Step 2/11: Aggregate Bars (hourly + 15min) =========="
T_START=$(date +%s)
python scripts/prepare_historical_data.py \
    --raw-dir "${ADJ_DATA}/raw" \
    --out-dir "${ADJ_DATA}" \
    --pairs petroleum \
    --extra-freqs 15min
echo "[step2] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 3: Recalibrate (2D Kalman)
# ============================================================
echo ""
echo "========== Step 3/11: Recalibrate (2D Kalman) =========="
T_START=$(date +%s)
python scripts/historical_calibrate.py \
    --data-dir "${ADJ_DATA}" \
    --out-dir "${ADJ_RESULTS}"
echo "[step3] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 4: Frozen-beta analysis
# ============================================================
echo ""
echo "========== Step 4/11: Frozen-Beta Analysis =========="
T_START=$(date +%s)
python scripts/analyze_frozen_beta.py \
    --asset-class petroleum \
    --data-dir "${ADJ_DATA}" \
    --results-dir "${ADJ_RESULTS}" \
    --output-dir "${ADJ_RESULTS}/petroleum/frozen_beta"
echo "[step4] done in $(( $(date +%s) - T_START ))s"

# Also run on 15-min data
if [ -f "${ADJ_DATA}/petroleum/15min.csv" ]; then
    echo "  Running frozen-beta on 15-min bars..."
    python scripts/analyze_frozen_beta.py \
        --asset-class petroleum --freq 15min \
        --data-dir "${ADJ_DATA}" \
        --results-dir "${ADJ_RESULTS}" \
        --output-dir "${ADJ_RESULTS}/petroleum/frozen_beta_15min"
fi

# ============================================================
# Step 5: Cointegration + stationarity battery
# ============================================================
echo ""
echo "========== Step 5/11: Cointegration Battery =========="
T_START=$(date +%s)
python scripts/petroleum_seasonal_cointegration.py \
    --data-dir "${ADJ_DATA}" \
    --results-dir "${ADJ_RESULTS}" \
    --out-dir "${ADJ_RESULTS}/petroleum" \
    || echo "[step5] WARNING: cointegration failed, continuing..."
echo "[step5] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 6: Roughness diagnostics
# ============================================================
echo ""
echo "========== Step 6/11: Roughness Diagnostics =========="
T_START=$(date +%s)
python -m scripts.pretraining.run_roughness_diagnostics \
    --data "${ADJ_DATA}/petroleum/hourly.csv" \
    --output "${ADJ_RESULTS}/petroleum/roughness" \
    --pair-name "HO_RB" \
    --freq "1h" \
    || echo "[step6] WARNING: roughness diagnostics failed, continuing..."
echo "[step6] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 7: Model validation backtest
# ============================================================
echo ""
echo "========== Step 7/11: Model Validation Backtest =========="
T_START=$(date +%s)
python scripts/historical_backtest_v2.py \
    --asset-class petroleum \
    --data-dir "${ADJ_DATA}" \
    --results-dir "${ADJ_RESULTS}" \
    --n-eval 400 --n-paths 1000 --seed 42 \
    --horizons "1,5,10"
echo "[step7] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 8: CIR bias correction
# ============================================================
echo ""
echo "========== Step 8/11: CIR Bias Correction =========="
T_START=$(date +%s)
python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${ADJ_RESULTS}/petroleum/calibrations.json" \
    --backtest "${ADJ_RESULTS}/petroleum/backtest_v2.json" \
    --output "${ADJ_RESULTS}/petroleum/cir_fixes" \
    --asset-class petroleum \
    --n-obs 252 \
    --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    || echo "[step8] WARNING: CIR bias correction failed, continuing..."
echo "[step8] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 9: Grid construction
# ============================================================
echo ""
echo "========== Step 9/11: Grid Construction =========="
T_START=$(date +%s)
python scripts/historical_grid.py \
    --results-dir "${ADJ_RESULTS}" \
    --out-dir "${ADJ_RESULTS}" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42
echo "[step9] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 10: Q-MAX derivation
# ============================================================
echo ""
echo "========== Step 10/11: Q-MAX Derivation =========="
T_START=$(date +%s)
python scripts/run_derive_qmax.py \
    --bar-file "${ADJ_DATA}/petroleum/hourly.csv" \
    --cal-path "${ADJ_RESULTS}/petroleum/calibrations.json" \
    --close-a close_HO --close-b close_RB --time-col hour_bin \
    --tz "America/Chicago" \
    --is-cutoff "${IS_CUTOFF}" \
    --output-dir "${ADJ_RESULTS}/petroleum" \
    || echo "[step10] WARNING: Q-MAX derivation failed, continuing..."
echo "[step10] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 11: Per-grid-point config generation
# ============================================================
echo ""
echo "========== Step 11/11: Config Generation =========="
T_START=$(date +%s)

GRID_JSON="${ADJ_RESULTS}/petroleum/param_grid.json"
if [ -f "${GRID_JSON}" ]; then
    python scripts/historical_bank_generate_configs.py \
        --grid "${GRID_JSON}" \
        --base-config "${QMAX_CONFIG}" \
        --out-dir "${CONFIG_DIR}"

    # Generate tasklist
    N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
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
    echo ""
    echo "  Next: submit training array:"
    N_TASKS=$(wc -l < "${TASKLIST}")
    echo "  sbatch --export=ALL,TASKLIST=${TASKLIST} --array=0-$((N_TASKS - 1))%20 scripts/slurm/petroleum_qmax_train.sbatch"
else
    echo "  SKIP: param_grid.json not found"
fi
echo "[step11] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Summary Report
# ============================================================
echo ""
echo "========== Generating Summary Report =========="
python scripts/pretraining_report.py \
    --asset-class petroleum \
    --results-dir "${ADJ_RESULTS}" \
    --pair-name petroleum \
    --output "${ADJ_RESULTS}/petroleum/pretraining_report.txt" \
    || echo "[report] WARNING: report generation failed"

PIPELINE_END=$(date +%s)
echo ""
echo "============================================"
echo " Petroleum Pretraining Complete"
echo " Total: $(( PIPELINE_END - PIPELINE_START ))s"
echo " Finished: $(date)"
echo "============================================"
