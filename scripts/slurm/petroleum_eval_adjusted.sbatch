#!/bin/bash
#SBATCH --job-name=pt-eval-adj
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_eval_adj_%j.out
#SBATCH --error=results/slurm/pt_eval_adj_%j.err

# Petroleum evaluation with backward-ratio-adjusted prices.
# Removes futures roll gaps from dp_HO / dp_RB for realistic dollar PnL.
#
# Pipeline:
#   1. Backward ratio adjust raw 1-min CSVs (if not already done)
#   2. Hourly aggregation on adjusted data (if not already done)
#   3. Re-run eval with --data-dir data/historical_adjusted
#
# Uses SAME calibrations, grid, and policies as eval_1404 (from unadjusted
# data). Only the price arrays change. Within episodes the spread dZ is
# identical (ratio factor is constant); at roll bars the spurious jump is
# removed.
#
# Usage:
#   sbatch scripts/slurm/petroleum_eval_adjusted.sbatch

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
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

ADJ_DATA="data/historical_adjusted"

echo "============================================"
echo " Petroleum eval (ratio-adjusted prices)"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Step 1: Backward ratio adjustment (skip if already done) ---
if [ ! -f "${ADJ_DATA}/raw/HO_1m.csv" ] || [ ! -f "${ADJ_DATA}/raw/RB_1m.csv" ]; then
    echo ""
    echo "=== Step 1: Backward ratio adjustment ==="
    mkdir -p "${ADJ_DATA}/raw"
    python scripts/backward_ratio_adjust.py \
        --raw-dir data/historical/raw \
        --out-dir "${ADJ_DATA}/raw"
    echo "  done at $(date)"
else
    echo "  Adjusted 1-min CSVs already exist, skipping step 1."
fi

# --- Step 2: Hourly aggregation (skip if already done) ---
if [ ! -f "${ADJ_DATA}/petroleum/hourly.csv" ]; then
    echo ""
    echo "=== Step 2: Hourly aggregation ==="
    python scripts/prepare_historical_data.py \
        --raw-dir "${ADJ_DATA}/raw" \
        --out-dir "${ADJ_DATA}" \
        --pairs petroleum
    echo "  done at $(date)"
else
    echo "  Adjusted hourly.csv already exists, skipping step 2."
fi

# Verify adjusted hourly exists
if [ ! -f "${ADJ_DATA}/petroleum/hourly.csv" ]; then
    echo "ERROR: ${ADJ_DATA}/petroleum/hourly.csv not found after adjustment."
    exit 1
fi
ADJ_ROWS=$(wc -l < "${ADJ_DATA}/petroleum/hourly.csv")
RAW_ROWS=$(wc -l < "data/historical/petroleum/hourly.csv")
echo "  Adjusted hourly.csv: ${ADJ_ROWS} rows (raw: ${RAW_ROWS})"

# --- Step 3: Eval (episodic + carryforward) ---
# Same calibrations/grid/policies as eval_1404, only price arrays change.
OUTPUT_DIR="results/historical/petroleum/eval_1404_adjusted"
mkdir -p "${OUTPUT_DIR}"

echo ""
echo "=== Step 3: Evaluation with adjusted prices ==="
python scripts/run_eval_1104.py \
    --asset-class petroleum \
    --pair-name petroleum \
    --data-dir "${ADJ_DATA}" \
    --results-dir results/historical \
    --config config/historical_bank_qmax.yaml \
    --runs-root results/phase2/runs_qmax \
    --features-root results/phase2/features \
    --N 4 \
    --arch adnn \
    --hidden 64 \
    --seeds 0,1,2 \
    --run-id-prefix petro_qm_gp \
    --feature-id-prefix petro_qm_gp \
    --oos-start 2021-01-01 \
    --output-dir "${OUTPUT_DIR}" \
    --modes both

echo ""
echo "[eval] done at $(date)"

# --- Tar + download ---
TAR_NAME="petroleum_eval_adjusted_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

==============================================================================
EOF

echo "[pt-eval-adj] completed $(date)"
