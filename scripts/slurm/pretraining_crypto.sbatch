#!/bin/bash
#SBATCH --job-name=pt-crypto
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=results/slurm/pt_crypto_%j.out
#SBATCH --error=results/slurm/pt_crypto_%j.err

###############################################################################
# BTC/ETH Crypto Pretraining Pipeline — 2D Kalman + Frozen-Beta
#
# Steps:
#   1. Prepare data (5-min bars from Binance monthly CSVs)
#   2. Calibrate with 2D Kalman (alpha + beta on log-price levels)
#   3. Frozen-beta analysis (determine optimal episode K)
#   4. Cointegration + stationarity battery
#   5. Roughness diagnostics (noise-robust Hurst, MF-DFA)
#   6. Model validation backtest (3/2 vol + CIR)
#   7. CIR bias correction
#   8. Grid construction (PCA + LHS, 50 points)
#   9. Q-MAX derivation
#  10. Per-grid-point config generation + tasklist
#
# Prerequisites:
#   - data/crypto/raw/BTCUSDT/ and data/crypto/raw/ETHUSDT/ populated
#     (monthly 5-min klines from Binance)
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/pretraining_crypto.sbatch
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
PAIR="BTC_ETH"
DATA_DIR="data/crypto/processed"
RESULTS_DIR="results/crypto"
CONFIG_YAML="config/crypto_btc_eth.yaml"
QMAX_CONFIG="config/crypto_btc_eth.yaml"
CONFIG_DIR="config/crypto_${PAIR}_qmax_configs"
TASKLIST="results/crypto/${PAIR}/tasklist_qmax.txt"
IS_CUTOFF="2023-01-01"

# --- Trap ---
tar_results() {
    echo ""
    echo "========== Packaging results =========="
    OUT="${RESULTS_DIR}/crypto_pretraining_results.tar.gz"
    tar czf "${OUT}" \
        "${RESULTS_DIR}/${PAIR}/" \
        "${DATA_DIR}/${PAIR}/" \
        "${CONFIG_DIR}/" \
        2>/dev/null || tar czf "${OUT}" "${RESULTS_DIR}" 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} ."
    fi
}
trap tar_results EXIT

echo "============================================"
echo " BTC/ETH Pretraining Pipeline (2D Kalman)"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm "${RESULTS_DIR}/${PAIR}" "${DATA_DIR}/${PAIR}"
PIPELINE_START=$(date +%s)

# ============================================================
# Step 1: Prepare data (5-min bars)
# ============================================================
echo ""
echo "========== Step 1/10: Prepare Data =========="
T_START=$(date +%s)
python scripts/crypto/crypto_prepare_data.py --config "${CONFIG_YAML}" \
    || echo "[step1] WARNING: prepare_data failed"
echo "[step1] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 2: Calibrate (2D Kalman)
# ============================================================
echo ""
echo "========== Step 2/10: Calibrate (2D Kalman) =========="
T_START=$(date +%s)
python scripts/crypto/crypto_calibrate.py --config "${CONFIG_YAML}"
echo "[step2] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 3: Frozen-beta analysis
# ============================================================
echo ""
echo "========== Step 3/10: Frozen-Beta Analysis =========="
T_START=$(date +%s)
python scripts/analyze_frozen_beta.py \
    --asset-class crypto --pair-name "${PAIR}" \
    --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" \
    --oos-start "${IS_CUTOFF}" \
    --output-dir "${RESULTS_DIR}/${PAIR}/frozen_beta"
echo "[step3] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 4: Cointegration battery
# ============================================================
echo ""
echo "========== Step 4/10: Cointegration Battery =========="
T_START=$(date +%s)
python scripts/crypto/crypto_cointegration.py --config "${CONFIG_YAML}" \
    --frequencies "5min,15min,30min,1h,daily" \
    || echo "[step4] WARNING: cointegration failed"
echo "[step4] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 5: Roughness diagnostics
# ============================================================
echo ""
echo "========== Step 5/10: Roughness Diagnostics =========="
T_START=$(date +%s)
BAR_FILE="${DATA_DIR}/${PAIR}/bars_5m.csv"
if [ -f "${BAR_FILE}" ]; then
    python -m scripts.pretraining.run_roughness_diagnostics \
        --data "${BAR_FILE}" \
        --output "${RESULTS_DIR}/${PAIR}/roughness" \
        --pair-name "${PAIR}" --freq "5min" \
        || echo "[step5] WARNING: roughness failed"
fi
echo "[step5] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 6: Model validation backtest (3/2 + CIR)
# ============================================================
echo ""
echo "========== Step 6/10: Model Validation Backtest =========="
T_START=$(date +%s)

# 3/2 vol model
python scripts/historical_backtest_v2.py \
    --asset-class crypto --pair-name "${PAIR}" --vol-model three_halves \
    --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" \
    --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42 \
    || echo "[step6a] WARNING: backtest 3/2 failed"

# CIR vol model
python scripts/historical_backtest_v2.py \
    --asset-class crypto --pair-name "${PAIR}" --vol-model cir \
    --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" \
    --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42 \
    || echo "[step6b] WARNING: backtest CIR failed"

echo "[step6] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Step 7: CIR bias correction
# ============================================================
echo ""
echo "========== Step 7/10: CIR Bias Correction =========="
T_START=$(date +%s)
CAL_FILE="${RESULTS_DIR}/${PAIR}/calibrations.json"
BT_FILE="${RESULTS_DIR}/${PAIR}/backtest_v2.json"
if [ -f "${CAL_FILE}" ] && [ -f "${BT_FILE}" ]; then
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${CAL_FILE}" --backtest "${BT_FILE}" \
        --output "${RESULTS_DIR}/${PAIR}/cir_fixes" \
        --asset-class crypto \
        --horizons "horizon_1d" "horizon_3d" \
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
python scripts/crypto_grid.py \
    --pair "${PAIR}" \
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
    --bar-file "${DATA_DIR}/${PAIR}/bars_5m.csv" \
    --cal-path "${RESULTS_DIR}/${PAIR}/calibrations.json" \
    --close-a close_a --close-b close_b --time-col timestamp \
    --tz UTC \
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
GRID_JSON="${RESULTS_DIR}/${PAIR}/param_grid.json"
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
    echo "  Next: sbatch --export=ALL,TASKLIST=${TASKLIST} --array=0-$((N_TASKS - 1))%20 scripts/slurm/crypto_train_array.sbatch"
fi
echo "[step10] done in $(( $(date +%s) - T_START ))s"

# ============================================================
# Screening (bonus: run pair_screener for thesis report)
# ============================================================
echo ""
echo "========== Bonus: Pair Screening =========="
python -m scripts.pretraining.run_crypto_screening \
    --output "${RESULTS_DIR}/screening" \
    --no-download \
    --data-dir "${DATA_DIR}" \
    --pairs "${PAIR}" \
    || echo "[screening] WARNING: screening failed"

# ============================================================
# Summary Report
# ============================================================
echo ""
echo "========== Generating Summary Report =========="
python scripts/pretraining_report.py \
    --asset-class crypto \
    --results-dir "${RESULTS_DIR}" \
    --pair-name "${PAIR}" \
    --output "${RESULTS_DIR}/${PAIR}/pretraining_report.txt" \
    || echo "[report] WARNING: report generation failed"

PIPELINE_END=$(date +%s)
echo ""
echo "============================================"
echo " BTC/ETH Pretraining Complete"
echo " Total: $(( PIPELINE_END - PIPELINE_START ))s"
echo " Finished: $(date)"
echo "============================================"
