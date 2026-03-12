#!/bin/bash
#SBATCH --job-name=fix-pipe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/fix_pipe_%A_%a.out
#SBATCH --error=results/slurm/fix_pipe_%A_%a.err

###############################################################################
# Fixed pipeline re-run: grid mismatch fixes applied.
#
# Code fixes already in place:
#   1. H ensemble: {H_dfa, H_rs, H_variogram, H_gph} (grid + backtest)
#   2. Data-driven PARAM_BOUNDS from IS calibration percentiles
#   3. kappa0_structural capped at 87.3 (half-life >= 2 trading days)
#   4. Matching distance + OOB logging
#
# Per task:
#   A. Post-process calibrations.json (cap kappa0_structural)
#   B. Rebuild grid (data-driven bounds + corrected H)
#   C. Backtest v2 (original calibrations, fixed H ensemble)
#   D. CIR bias correction (96 workers)
#   E. Re-backtest with corrected CIR params
#   F. Tar ALL results (grid + backtest + cir_fixes)
#
#   Task 0: Petroleum          (~35 min)
#   Task 1: V_MA / 5min        (~20 min)
#   Task 2: V_MA / 15min       (~20 min)
#   Task 3: V_MA / 30min       (~20 min)
#
# Submit:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch --array=0-3 scripts/slurm/fixed_pipeline_array.sbatch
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
        RESULTS_DIR="results/historical_adjusted"
        GRID_CMD="python scripts/historical_grid.py --results-dir results/historical_adjusted --out-dir results/historical_adjusted --var-threshold 0.90 --margin 0.15 --seed 42"
        BT_ARGS="--asset-class petroleum --data-dir data/historical_adjusted --results-dir results/historical_adjusted --horizons 1,5,10 --n-eval 400 --n-paths 1000 --seed 42"
        BT_FILE="results/historical_adjusted/petroleum/backtest_v2.json"
        CIR_DIR="results/historical_adjusted/petroleum/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/fix_pipe_petroleum.tar.gz"
        TAR_CONTENTS="results/historical_adjusted/petroleum/"
        ;;
    1)
        LABEL="V_MA/5min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/5min/calibrations.json"
        RESULTS_DIR="results/equities"
        GRID_CMD="python scripts/equities_grid.py --pair V_MA --freq 5min --results-dir results/equities --out-dir results/equities --is-cutoff 2021-01-01"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 5min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/5min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/5min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/fix_pipe_v_ma_5min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/5min/"
        ;;
    2)
        LABEL="V_MA/15min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/15min/calibrations.json"
        RESULTS_DIR="results/equities"
        GRID_CMD="python scripts/equities_grid.py --pair V_MA --freq 15min --results-dir results/equities --out-dir results/equities --is-cutoff 2021-01-01"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 15min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/15min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/15min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/fix_pipe_v_ma_15min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/15min/"
        ;;
    3)
        LABEL="V_MA/30min"
        ASSET_CLASS="equities"
        CAL_FILE="results/equities/V_MA/30min/calibrations.json"
        RESULTS_DIR="results/equities"
        GRID_CMD="python scripts/equities_grid.py --pair V_MA --freq 30min --results-dir results/equities --out-dir results/equities --is-cutoff 2021-01-01"
        BT_ARGS="--asset-class equities --pair-name V_MA --freq 30min --data-dir data/equities/processed --results-dir results/equities --horizons 1,5,10 --n-eval 200 --n-paths 1000 --seed 42"
        BT_FILE="results/equities/V_MA/30min/backtest_v2.json"
        CIR_DIR="results/equities/V_MA/30min/cir_fixes"
        BT_HORIZONS="horizon_1d horizon_5d horizon_10d"
        TAR_OUT="results/fix_pipe_v_ma_30min.tar.gz"
        TAR_CONTENTS="results/equities/V_MA/30min/"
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
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${TAR_OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1203_v1\\"
    fi
}
trap tar_results EXIT

echo "============================================"
echo " Fixed Pipeline: ${LABEL}"
echo " task_id=${TASK_ID}  workers=${WORKERS}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm

if [ ! -f "${CAL_FILE}" ]; then
    echo "SKIP: ${CAL_FILE} not found"
    exit 0
fi

# ============================================================
# Step A: Post-process calibrations (cap kappa0_structural)
# ============================================================
T_START=$(date +%s)
echo ""
echo "  --- Step A: Post-process calibrations (kappa0 cap) ---"

python -c "
import json, sys

KAPPA0_CAP = 87.3  # half-life >= 2 trading days

with open('${CAL_FILE}') as f:
    data = json.load(f)

cals = data.get('calibrations', data if isinstance(data, list) else [])
n_capped = 0
for c in cals:
    k = c.get('kappa0_structural')
    if k is not None and k > KAPPA0_CAP:
        c['kappa0_structural'] = KAPPA0_CAP
        n_capped += 1

# Write back
with open('${CAL_FILE}', 'w') as f:
    json.dump(data, f, indent=2)
print(f'  Capped {n_capped}/{len(cals)} calibrations (kappa0_structural > {KAPPA0_CAP})')
"

T_A=$(date +%s)
echo "  [Step A] done in $(( T_A - T_START ))s"

# ============================================================
# Step B: Rebuild grid (data-driven bounds + corrected H)
# ============================================================
echo ""
echo "  --- Step B: Rebuild grid ---"

${GRID_CMD}

T_B=$(date +%s)
echo "  [Step B] done in $(( T_B - T_A ))s"

# ============================================================
# Step C: Backtest v2 (with fixed H ensemble)
# ============================================================
echo ""
echo "  --- Step C: Backtest v2 ---"

python scripts/historical_backtest_v2.py ${BT_ARGS}

T_C=$(date +%s)
echo "  [Step C] done in $(( T_C - T_B ))s"

# ============================================================
# Step D: CIR bias correction (96 workers)
# ============================================================
echo ""
echo "  --- Step D: CIR bias correction (${WORKERS} workers) ---"

python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${CAL_FILE}" \
    --backtest "${BT_FILE}" \
    --output "${CIR_DIR}" \
    --asset-class "${ASSET_CLASS}" \
    --horizons ${BT_HORIZONS} \
    --workers "${WORKERS}"

T_D=$(date +%s)
echo "  [Step D] done in $(( T_D - T_C ))s"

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
echo "  Step A (kappa0 cap):    $(( T_A - T_START ))s"
echo "  Step B (grid):          $(( T_B - T_A ))s"
echo "  Step C (backtest):      $(( T_C - T_B ))s"
echo "  Step D (CIR correction):$(( T_D - T_C ))s"
echo "  Step E (re-backtest):   $(( T_E - T_D ))s"
echo "  Total:                  $(( T_E - T_START ))s"
echo "  Finished:               $(date)"
echo "============================================"
