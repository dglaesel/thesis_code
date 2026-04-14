#!/bin/bash
#SBATCH --job-name=eq-eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/eq_eval_1404_%j.out
#SBATCH --error=results/slurm/eq_eval_1404_%j.err

# Equities V/MA Q-MAX evaluation (April 2026).
# Uses run_eval_1104.py (v2 evaluator with frozen beta/alpha per episode).
# Runs BOTH episodic and carry-forward modes.
#
# Usage:
#   sbatch scripts/slurm/equities_qmax_eval_1404.sbatch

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

OUTPUT_DIR="results/equities/V_MA/eval_1404"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Equities V/MA Q-MAX evaluation (1404)"
echo " node=$(hostname)"
echo " started=$(date)"
echo " output=${OUTPUT_DIR}"
echo "============================================"

python scripts/run_eval_1104.py \
    --asset-class equities \
    --pair-name V_MA \
    --data-dir data/equities/processed \
    --results-dir results/equities \
    --config config/historical_bank_equities_qmax.yaml \
    --runs-root results/equities/V_MA/runs_qmax \
    --features-root results/equities/V_MA/features \
    --N 4 \
    --arch adnn \
    --hidden 64 \
    --seeds 0,1,2 \
    --run-id-prefix eq_vma_qm_gp \
    --feature-id-prefix eq_vma_qm_gp \
    --oos-start 2021-01-01 \
    --output-dir "${OUTPUT_DIR}" \
    --modes both

echo ""
echo "[eq-eval] python runner done at $(date)"

TAR_NAME="equities_qmax_eval_1404_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/equities/${TAR_NAME}"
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

echo "[eq-eval] completed $(date)"
