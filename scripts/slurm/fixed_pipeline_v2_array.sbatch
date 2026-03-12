#!/bin/bash
#SBATCH --job-name=fix-cir-v2
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/fix_cir_v2_%A_%a.out
#SBATCH --error=results/slurm/fix_cir_v2_%A_%a.err

###############################################################################
# CIR bias correction v2: fixes n_obs=60 bug and dt mismatch.
#
# Bug fixes applied in this run:
#   1. n_obs: 60 -> 252 (match actual lookback_cir window size)
#   2. dt: petroleum 1/(252*7) -> 1/252 (CIR fitted on daily RV, not hourly)
#
# Previous run (1203_v1) grid + original backtest are UNCHANGED.
# This only re-runs:
#   D. CIR bias correction (with --n-obs 252, corrected dt)
#   E. Re-backtest with corrected CIR params
#
#   Task 0: Petroleum          (~25 min)
#   Task 1: V_MA / 5min        (~15 min)
#   Task 2: V_MA / 15min       (~15 min)
#   Task 3: V_MA / 30min       (~15 min)
#
# Submit:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch --array=0-3 scripts/slurm/fixed_pipeline_v2_array.sbatch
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
TASK_ID="${SLURM_ARRAY_TASK_ID}"

# --- Task dispatch ---
case "${TASK_ID}" in
    0)
        LABEL="petroleum"
        ASSET_CLASS="petroleum"
        CAL_FILE="results/historical_adjusted/petroleum/calibrations.json"
        BT_ARGS="--asset-class petroleum --data-dir data/historical_adjusted --results-dir results/historical_adjusted --horizons 1,5,10 --n-eval 400 --n-paths 1000 --seed 42"
        BT_FILE="results/historical_adjusted/petroleum/backtest_v2.json"
        CIR_DIR="results/historical_adjusted/petroleum/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        N_OBS=252
        TAR_OUT="results/fix_cir_v2_petroleum.tar.gz"
        TAR_CONTENTS="results/historical_adjusted/petroleum/cir_fixes/ results/historical_adjusted/petroleum/backtest_v2_corrected.json"
        ;;
    1)
        LABEL="V_MA/5min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/5min/calibrations.json"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 5min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/5min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/5min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        N_OBS=252
        TAR_OUT="results/fix_cir_v2_v_ma_5min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/5min/cir_fixes/ results/equities/V_MA/5min/backtest_v2_corrected.json"
        ;;
    2)
        LABEL="V_MA/15min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/15min/calibrations.json"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 15min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/15min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/15min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        N_OBS=252
        TAR_OUT="results/fix_cir_v2_v_ma_15min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/15min/cir_fixes/ results/equities/V_MA/15min/backtest_v2_corrected.json"
        ;;
    3)
        LABEL="V_MA/30min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/30min/calibrations.json"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 30min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/30min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/30min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        N_OBS=252
        TAR_OUT="results/fix_cir_v2_v_ma_30min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/30min/cir_fixes/ results/equities/V_MA/30min/backtest_v2_corrected.json"
        ;;
    *)
        echo "ERROR: unknown task ID ${TASK_ID}"
        exit 1
        ;;
esac

# --- Trap: tar results on EXIT ---
tar_results() {
    echo ""
    echo "========== Packaging results (${LABEL}) =========="
    tar czf "${TAR_OUT}" ${TAR_CONTENTS} 2>/dev/null || true
    if [ -f "${TAR_OUT}" ] && [ -s "${TAR_OUT}" ]; then
        ls -lh "${TAR_OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${TAR_OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1203_v2\\"
    fi
}
trap tar_results EXIT

echo "============================================"
echo " CIR Bias Correction v2: ${LABEL}"
echo " task_id=${TASK_ID}  workers=${WORKERS}  n_obs=${N_OBS}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm

if [ ! -f "${CAL_FILE}" ]; then
    echo "SKIP: ${CAL_FILE} not found"
    exit 0
fi

# ============================================================
# Step D: CIR bias correction (fixed: n_obs=252, dt=1/252)
# ============================================================
T_START=$(date +%s)
echo ""
echo "  --- Step D: CIR bias correction (${WORKERS} workers, n_obs=${N_OBS}) ---"

# Clear old cir_fixes to avoid mixing v1/v2 results
rm -rf "${CIR_DIR}"
mkdir -p "${CIR_DIR}"

python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${CAL_FILE}" \
    --backtest "${BT_FILE}" \
    --output "${CIR_DIR}" \
    --asset-class "${ASSET_CLASS}" \
    --n-obs "${N_OBS}" \
    --horizons ${BT_HORIZONS} \
    --workers "${WORKERS}"

T_D=$(date +%s)
echo "  [Step D] done in $(( T_D - T_START ))s"

# ============================================================
# Step E: Re-backtest with corrected CIR params
# ============================================================
CORR_CAL="${CIR_DIR}/corrected_calibrations.json"
if [ -f "${CORR_CAL}" ]; then
    echo ""
    echo "  --- Step E: Re-backtest with corrected CIR params ---"
    python scripts/historical_backtest_v2.py \
        ${BT_ARGS} \
        --calibrations-override "${CORR_CAL}" \
        --output-suffix "_corrected"
else
    echo "  [Step E] SKIP: corrected_calibrations.json not found"
fi

T_E=$(date +%s)
echo "  [Step E] done in $(( T_E - T_D ))s"

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================"
echo " ${LABEL} complete"
echo "  Step D (CIR correction): $(( T_D - T_START ))s"
echo "  Step E (re-backtest):    $(( T_E - T_D ))s"
echo "  Total:                   $(( T_E - T_START ))s"
echo "  Finished:                $(date)"
echo "============================================"
