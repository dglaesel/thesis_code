#!/bin/bash
#SBATCH --job-name=cir-fix
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/cir_fix_%A_%a.out
#SBATCH --error=results/slurm/cir_fix_%A_%a.err

###############################################################################
# CIR bias correction + re-backtest — array job (4 tasks).
#
#   Task 0: Petroleum (3,349 calibrations, ~1.5h @ 48 CPUs)
#   Task 1: V_MA / 5min  (1,868 calibrations, ~50min @ 48 CPUs)
#   Task 2: V_MA / 15min (1,868 calibrations, ~50min @ 48 CPUs)
#   Task 3: V_MA / 30min (1,868 calibrations, ~50min @ 48 CPUs)
#
# Each task: CIR bootstrap correction → re-backtest with corrected params
#            → tar its own results.
#
# Submit:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch --array=0-3 scripts/slurm/cir_fixes_array.sbatch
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
        BT_FILE="results/historical_adjusted/petroleum/backtest_v2.json"
        CIR_DIR="results/historical_adjusted/petroleum/cir_fixes"
        BT_ARGS="--asset-class petroleum --data-dir data/historical_adjusted --results-dir results/historical_adjusted --horizons 1,5,10 --n-eval 400 --n-paths 1000 --seed 42"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/cir_fix_petroleum.tar.gz"
        TAR_CONTENTS="results/historical_adjusted/petroleum/cir_fixes/"
        ;;
    1)
        LABEL="V_MA/5min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/5min/calibrations.json"
        BT_FILE="results/equities/V_MA/5min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/5min/cir_fixes"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 5min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/cir_fix_v_ma_5min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/5min/cir_fixes/"
        ;;
    2)
        LABEL="V_MA/15min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/15min/calibrations.json"
        BT_FILE="results/equities/V_MA/15min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/15min/cir_fixes"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 15min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/cir_fix_v_ma_15min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/15min/cir_fixes/"
        ;;
    3)
        LABEL="V_MA/30min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/30min/calibrations.json"
        BT_FILE="results/equities/V_MA/30min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/30min/cir_fixes"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 30min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/cir_fix_v_ma_30min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/30min/cir_fixes/"
        ;;
    *)
        echo "ERROR: unknown task ID ${TASK_ID}"
        exit 1
        ;;
esac

# --- Trap: tar partial results on EXIT/TIMEOUT ---
tar_partial() {
    echo ""
    echo "========== Packaging results (${LABEL}) =========="
    tar czf "${TAR_OUT}" ${TAR_CONTENTS} 2>/dev/null || true
    if [ -f "${TAR_OUT}" ] && [ -s "${TAR_OUT}" ]; then
        ls -lh "${TAR_OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${TAR_OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1103_v1\\"
    fi
}
trap tar_partial EXIT

echo "============================================"
echo " CIR Fix: ${LABEL}"
echo " task_id=${TASK_ID}  workers=${WORKERS}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm

if [ ! -f "${CAL_FILE}" ]; then
    echo "SKIP: ${CAL_FILE} not found"
    exit 0
fi

# --- Step A: CIR bias correction ---
T_START=$(date +%s)
echo "  --- CIR bias correction (${WORKERS} workers) ---"

python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${CAL_FILE}" \
    --backtest "${BT_FILE}" \
    --output "${CIR_DIR}" \
    --asset-class "${ASSET_CLASS}" \
    --horizons ${BT_HORIZONS} \
    --workers "${WORKERS}"

T_CIR=$(date +%s)
echo "[${LABEL}] CIR correction done in $(( T_CIR - T_START ))s"

# --- Step B: Re-backtest with corrected params ---
CORR_CAL="${CIR_DIR}/corrected_calibrations.json"
if [ -f "${CORR_CAL}" ]; then
    echo ""
    echo "  --- Re-backtest with corrected CIR params ---"
    python scripts/historical_backtest_v2.py \
        ${BT_ARGS} \
        --calibrations-override "${CORR_CAL}" \
        --output-suffix "_corrected" \
        || echo "[${LABEL}] WARNING: corrected backtest failed"
else
    echo "[${LABEL}] SKIP re-backtest: corrected_calibrations.json not found"
fi

T_END=$(date +%s)
echo ""
echo "============================================"
echo " ${LABEL} complete"
echo "  CIR correction:  $(( T_CIR - T_START ))s"
echo "  Re-backtest:      $(( T_END - T_CIR ))s"
echo "  Total:            $(( T_END - T_START ))s"
echo "  Finished:         $(date)"
echo "============================================"
