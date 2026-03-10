#!/bin/bash
#SBATCH --job-name=eq-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/eq_cf_%j.out
#SBATCH --error=results/slurm/eq_cf_%j.err

# Equities — carry-forward evaluation for selected pair.
# Q and W persist across episodes. q_max=3.0.
#
# Usage:
#   sbatch --export=ALL,PAIR_NAME=XLE_VDE scripts/slurm/equities_carryforward.sbatch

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

PAIR_NAME=${PAIR_NAME:?ERROR: set PAIR_NAME}
RESULTS_DIR="results/equities/${PAIR_NAME}"
RUNS_ROOT="${RESULTS_DIR}/runs"
FEATURES_ROOT="${RESULTS_DIR}/features"

echo "============================================"
echo " Equities Carry-forward: ${PAIR_NAME}"
echo " q_max=3.0"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate_carryforward.py \
    --data-dir "data/equities" \
    --results-dir "results/equities" \
    --config "config/equities_${PAIR_NAME}.yaml" \
    --runs-root "${RUNS_ROOT}" \
    --features-root "${FEATURES_ROOT}" \
    --pair-name "${PAIR_NAME}" \
    --N 4 \
    --arch adnn \
    --windows "5,20,50" \
    --hidden 64 \
    --seeds "0,1,2" \
    --overlay all \
    --run-id-prefix "eq_${PAIR_NAME}_gp" \
    --q-max 3.0 \
    --output-dir "${RESULTS_DIR}/qmax"

echo "[eq-cf] ${PAIR_NAME} evaluation completed $(date)"

# --- Auto-tar ---
OUT="results/equities/${PAIR_NAME}_carryforward_results.tar.gz"
FILES=()

for f in "${RESULTS_DIR}"/qmax/bank_eval_carryforward_overlay_*.json; do
    [ -f "$f" ] && FILES+=("$f")
done

if [ -d "${RUNS_ROOT}" ]; then
    while IFS= read -r -d '' f; do
        FILES+=("$f")
    done < <(find "${RUNS_ROOT}" \( -name "policy.pt" -o -name "summary.json" \) -print0)
fi

if [ ${#FILES[@]} -gt 0 ]; then
    tar czf "${OUT}" "${FILES[@]}"
    echo "Done: ${OUT}"
    ls -lh "${OUT}"
    echo ""
    echo "Download with:"
    echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

echo "[eq-cf] all done $(date)"
