#!/bin/bash
#SBATCH --job-name=cir-rebt
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/cir_rebt_%A_%a.out
#SBATCH --error=results/slurm/cir_rebt_%A_%a.err

###############################################################################
# CIR re-backtest — fixes bare-list JSON format from first run.
#
# For each task:
#   - If corrected_calibrations.json exists as bare list → re-wrap it
#     in {"calibrations": [...]} format, then re-backtest.
#   - If corrected_calibrations.json is missing → run full CIR + backtest.
#
#   Task 0: Petroleum
#   Task 1: V_MA / 5min
#   Task 2: V_MA / 15min
#   Task 3: V_MA / 30min
#
# Submit:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch --array=0-3 scripts/slurm/cir_rebacktest_array.sbatch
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
        TAR_OUT="results/cir_rebt_petroleum.tar.gz"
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
        TAR_OUT="results/cir_rebt_v_ma_5min.tar.gz"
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
        TAR_OUT="results/cir_rebt_v_ma_15min.tar.gz"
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
        TAR_OUT="results/cir_rebt_v_ma_30min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/30min/cir_fixes/"
        ;;
    *)
        echo "ERROR: unknown task ID ${TASK_ID}"
        exit 1
        ;;
esac

# --- Trap: tar results on EXIT ---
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
echo " CIR Re-backtest: ${LABEL}"
echo " task_id=${TASK_ID}  workers=${WORKERS}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm

CORR_CAL="${CIR_DIR}/corrected_calibrations.json"

if [ -f "${CORR_CAL}" ]; then
    # Check if it's a bare list (bug from first run) and re-wrap it
    FIRST_CHAR=$(head -c 1 "${CORR_CAL}")
    if [ "${FIRST_CHAR}" = "[" ]; then
        echo "  Detected bare-list format in ${CORR_CAL}, re-wrapping..."
        python -c "
import json, sys
with open('${CAL_FILE}') as f:
    orig = json.load(f)
with open('${CORR_CAL}') as f:
    corrected = json.load(f)
wrapped = {**orig, 'calibrations': corrected}
with open('${CORR_CAL}', 'w') as f:
    json.dump(wrapped, f, indent=2)
print(f'  Re-wrapped {len(corrected)} calibrations')
"
    else
        echo "  ${CORR_CAL} already in dict format, skipping re-wrap"
    fi
else
    echo "  ${CORR_CAL} not found — running full CIR correction first"
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${CAL_FILE}" \
        --backtest "${BT_FILE}" \
        --output "${CIR_DIR}" \
        --asset-class "${ASSET_CLASS}" \
        --horizons ${BT_HORIZONS} \
        --workers "${WORKERS}"
fi

# --- Re-backtest with corrected params ---
T_START=$(date +%s)
echo ""
echo "  --- Re-backtest with corrected CIR params ---"
python scripts/historical_backtest_v2.py \
    ${BT_ARGS} \
    --calibrations-override "${CORR_CAL}" \
    --output-suffix "_corrected"

T_END=$(date +%s)
echo ""
echo "============================================"
echo " ${LABEL} complete"
echo "  Re-backtest: $(( T_END - T_START ))s"
echo "  Finished:    $(date)"
echo "============================================"
