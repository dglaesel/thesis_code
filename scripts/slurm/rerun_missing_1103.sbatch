#!/bin/bash
#SBATCH --job-name=rerun-1103
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/rerun_missing_1103_%j.out
#SBATCH --error=results/slurm/rerun_missing_1103_%j.err

###############################################################################
# Rerun ONLY what's missing/failed from the 1103 session:
#
#   1. Petroleum:  CIR bias correction → re-backtest with corrected params
#   2. Equities:   CIR bias correction → re-backtest with corrected params
#   3. Crypto:     Re-screening (JSON fix) + roughness + CIR + re-backtest
#
# For each asset class the flow is:
#   corrected_calibrations.json ← CIR bootstrap (parallelized)
#   backtest_v2_corrected.json  ← re-backtest using corrected params
#   → Compare original vs corrected in thesis
#
# Submit:
#   sbatch scripts/slurm/rerun_missing_1103.sbatch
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
export PYTHONUNBUFFERED=1

WORKERS="${SLURM_CPUS_PER_TASK:-8}"

# --- Trap: tar results on EXIT/TIMEOUT ---
tar_results() {
    echo ""
    echo "========== Packaging results (trap) =========="
    OUT="results/rerun_missing_1103.tar.gz"
    tar czf "${OUT}" \
        results/historical_adjusted/petroleum/cir_fixes/ \
        results/historical_adjusted/petroleum/backtest_v2_corrected.json \
        results/equities/V_MA/*/cir_fixes/ \
        results/equities/V_MA/*/backtest_v2_corrected.json \
        results/equities/XLF_VFH/*/cir_fixes/ \
        results/equities/XLF_VFH/*/backtest_v2_corrected.json \
        results/crypto/screening/ \
        results/crypto/BTC_ETH/ \
        results/crypto/ETH_BNB/ \
        results/crypto/ARB_OP/ \
        results/crypto/AAVE_UNI/ \
        2>/dev/null || tar czf "${OUT}" \
            results/historical_adjusted/petroleum/cir_fixes/ \
            results/equities/ \
            results/crypto/ \
            2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1103_v1\\"
    fi
}
trap tar_results EXIT

echo "============================================"
echo " Rerun Missing Steps (1103 session)"
echo " node=$(hostname)"
echo " workers=${WORKERS}"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm

# ==================================================================
# 1. PETROLEUM — CIR correction + re-backtest
# ==================================================================
echo ""
echo "############################################################"
echo " 1/3  PETROLEUM: CIR Correction → Re-Backtest"
echo "############################################################"
T1_START=$(date +%s)

ADJ_DATA="data/historical_adjusted"
ADJ_RESULTS="results/historical_adjusted"
PETRO_CAL="${ADJ_RESULTS}/petroleum/calibrations.json"
PETRO_BT="${ADJ_RESULTS}/petroleum/backtest_v2.json"
PETRO_CIR_DIR="${ADJ_RESULTS}/petroleum/cir_fixes"

if [ -f "${PETRO_CAL}" ]; then
    # Step A: CIR bias correction (parallelized)
    echo "  --- CIR bias correction (${WORKERS} workers) ---"
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${PETRO_CAL}" \
        --backtest "${PETRO_BT}" \
        --output "${PETRO_CIR_DIR}" \
        --asset-class petroleum \
        --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
        --workers "${WORKERS}" \
        || echo "[petroleum] WARNING: CIR bias correction failed"

    # Step B: Re-backtest with corrected params
    CORR_CAL="${PETRO_CIR_DIR}/corrected_calibrations.json"
    if [ -f "${CORR_CAL}" ]; then
        echo ""
        echo "  --- Re-backtest with corrected CIR params ---"
        python scripts/historical_backtest_v2.py \
            --asset-class petroleum \
            --data-dir "${ADJ_DATA}" \
            --results-dir "${ADJ_RESULTS}" \
            --horizons "1,5,10" --n-eval 400 --n-paths 1000 --seed 42 \
            --calibrations-override "${CORR_CAL}" \
            --output-suffix "_corrected" \
            || echo "[petroleum] WARNING: corrected backtest failed"
    else
        echo "[petroleum] SKIP re-backtest: corrected_calibrations.json not found"
    fi
else
    echo "[petroleum] SKIP: calibrations.json not found"
fi

T1_END=$(date +%s)
echo "[petroleum] done in $((T1_END - T1_START))s"

# ==================================================================
# 2. EQUITIES — CIR correction + re-backtest (per pair/freq)
# ==================================================================
echo ""
echo "############################################################"
echo " 2/3  EQUITIES: CIR Correction → Re-Backtest"
echo "############################################################"
T2_START=$(date +%s)

PAIRS="V_MA XLF_VFH"
FREQS="5min 15min 30min"

for PAIR in ${PAIRS}; do
    for FREQ in ${FREQS}; do
        CAL_FILE="results/equities/${PAIR}/${FREQ}/calibrations.json"
        BT_FILE="results/equities/${PAIR}/${FREQ}/backtest_v2.json"
        CIR_DIR="results/equities/${PAIR}/${FREQ}/cir_fixes"

        if [ ! -f "${CAL_FILE}" ]; then
            echo "  SKIP ${PAIR}/${FREQ}: no calibrations.json"
            continue
        fi

        # Step A: CIR bias correction
        echo ""
        echo "  --- CIR fixes: ${PAIR} @ ${FREQ} (${WORKERS} workers) ---"
        python -m scripts.pretraining.run_cir_fixes \
            --calibrations "${CAL_FILE}" \
            --backtest "${BT_FILE}" \
            --output "${CIR_DIR}" \
            --asset-class equities \
            --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
            --workers "${WORKERS}" \
            || { echo "  CIR fixes failed for ${PAIR}/${FREQ}"; continue; }

        # Step B: Re-backtest with corrected params
        CORR_CAL="${CIR_DIR}/corrected_calibrations.json"
        if [ -f "${CORR_CAL}" ]; then
            echo "  --- Re-backtest: ${PAIR} @ ${FREQ} (corrected) ---"
            python scripts/historical_backtest_v2.py \
                --asset-class equities --pair-name "${PAIR}" --freq "${FREQ}" \
                --data-dir data/equities/processed \
                --results-dir results/equities \
                --horizons "1,5,10" --n-eval 200 --n-paths 1000 --seed 42 \
                --calibrations-override "${CORR_CAL}" \
                --output-suffix "_corrected" \
                || echo "  Corrected backtest failed for ${PAIR}/${FREQ}"
        fi
    done
done

T2_END=$(date +%s)
echo "[equities] done in $((T2_END - T2_START))s"

# ==================================================================
# 3. CRYPTO — Re-screening + Roughness + CIR + Re-Backtest
# ==================================================================
echo ""
echo "############################################################"
echo " 3/3  CRYPTO: Screening + Roughness + CIR + Re-Backtest"
echo "############################################################"
T3_START=$(date +%s)

CRYPTO_PAIRS=("BTC_ETH" "ETH_BNB" "ARB_OP" "AAVE_UNI")

# --- 3a. Re-run screening with relaxed thresholds + JSON fix ---
echo ""
echo "========== Crypto Screening (relaxed thresholds) =========="

HAS_DATA=false
for PAIR in "${CRYPTO_PAIRS[@]}"; do
    if [ -f "data/crypto/processed/${PAIR}/bars_5m.csv" ]; then
        HAS_DATA=true
        break
    fi
done

if [ "${HAS_DATA}" = true ]; then
    python -m scripts.pretraining.run_crypto_screening \
        --output results/crypto/screening/ \
        --no-download \
        --data-dir data/crypto/processed/ \
        --pairs "${CRYPTO_PAIRS[@]}" \
        || echo "[crypto] WARNING: screening failed"
else
    echo "[crypto] SKIP screening: no processed bars found"
fi

# --- 3b. Roughness diagnostics (per pair) ---
echo ""
echo "========== Crypto Roughness Diagnostics =========="

for PAIR in "${CRYPTO_PAIRS[@]}"; do
    BARS_FILE="data/crypto/processed/${PAIR}/bars_5m.csv"
    if [ -f "${BARS_FILE}" ]; then
        echo "  --- Roughness: ${PAIR} ---"
        python -m scripts.pretraining.run_roughness_diagnostics \
            --data "${BARS_FILE}" \
            --output "results/crypto/${PAIR}/roughness" \
            --pair-name "${PAIR}" \
            --freq "5min" \
            || echo "  Roughness failed for ${PAIR}"
    else
        echo "  SKIP ${PAIR}: no bars_5m.csv"
    fi
done

# --- 3c. CIR bias correction + re-backtest (per pair) ---
echo ""
echo "========== Crypto CIR Correction + Re-Backtest =========="

for PAIR in "${CRYPTO_PAIRS[@]}"; do
    CAL_FILE="results/crypto/${PAIR}/calibrations.json"
    CIR_DIR="results/crypto/${PAIR}/cir_fixes"

    if [ ! -f "${CAL_FILE}" ]; then
        echo "  SKIP ${PAIR}: no calibrations.json"
        continue
    fi

    # Determine which backtest file to use for ACI
    BT_FILE="results/crypto/${PAIR}/backtest_v2.json"
    if [ ! -f "${BT_FILE}" ]; then
        BT_FILE="results/crypto/${PAIR}/backtest_v2_three_halves.json"
    fi

    # Step A: CIR bias correction
    echo ""
    echo "  --- CIR fixes: ${PAIR} (${WORKERS} workers) ---"
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${CAL_FILE}" \
        --backtest "${BT_FILE}" \
        --output "${CIR_DIR}" \
        --asset-class crypto \
        --horizons "horizon_1d" "horizon_3d" \
        --workers "${WORKERS}" \
        || { echo "  CIR fixes failed for ${PAIR}"; continue; }

    # Step B: Re-backtest with corrected params (CIR vol model)
    CORR_CAL="${CIR_DIR}/corrected_calibrations.json"
    if [ -f "${CORR_CAL}" ]; then
        echo "  --- Re-backtest: ${PAIR} (CIR corrected) ---"
        python scripts/historical_backtest_v2.py \
            --asset-class crypto --pair-name "${PAIR}" \
            --vol-model cir \
            --data-dir data/crypto/processed \
            --results-dir results/crypto \
            --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42 \
            --calibrations-override "${CORR_CAL}" \
            --output-suffix "_corrected" \
            || echo "  Corrected backtest failed for ${PAIR}"
    fi
done

T3_END=$(date +%s)
echo "[crypto] done in $((T3_END - T3_START))s"

# ==================================================================
# FINAL SUMMARY
# ==================================================================
echo ""
echo "============================================"
echo " Rerun Complete"
echo "============================================"
echo "  Petroleum (CIR + backtest):  $((T1_END - T1_START))s"
echo "  Equities  (CIR + backtest):  $((T2_END - T2_START))s"
echo "  Crypto    (screen+rough+CIR+bt): $((T3_END - T3_START))s"
echo "  Total:          $(( $(date +%s) - T1_START ))s"
echo "  Finished:       $(date)"
echo ""
echo "  Output files per asset class:"
echo "    Petroleum: ${ADJ_RESULTS}/petroleum/cir_fixes/ + backtest_v2_corrected.json"
echo "    Equities:  results/equities/{pair}/{freq}/cir_fixes/ + backtest_v2_corrected.json"
echo "    Crypto:    results/crypto/{pair}/cir_fixes/ + backtest_v2_cir_corrected.json"
