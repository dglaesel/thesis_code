#!/bin/bash
#SBATCH --job-name=pt-eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_eval_1404_%j.out
#SBATCH --error=results/slurm/pt_eval_1404_%j.err

# Petroleum Q-MAX evaluation (April 2026, corrected calibration + IS 2015-2020).
# Uses run_eval_1104.py (v2 evaluator with frozen beta/alpha per episode).
# Runs BOTH episodic and carry-forward modes.
#
# Usage:
#   sbatch scripts/slurm/petroleum_qmax_eval_1404.sbatch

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

OUTPUT_DIR="results/historical/petroleum/eval_1404"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Petroleum Q-MAX evaluation (1404)"
echo " node=$(hostname)"
echo " started=$(date)"
echo " output=${OUTPUT_DIR}"
echo "============================================"

python scripts/run_eval_1104.py \
    --asset-class petroleum \
    --pair-name petroleum \
    --data-dir data/historical \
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
echo "[pt-eval] python runner done at $(date)"

TAR_NAME="petroleum_qmax_eval_1404_$(date +%Y%m%d_%H%M%S).tar.gz"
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

echo "[pt-eval] completed $(date)"
