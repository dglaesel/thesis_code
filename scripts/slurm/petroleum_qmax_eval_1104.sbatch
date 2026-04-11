#!/bin/bash
#SBATCH --job-name=pt-eval-1104
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/pt_eval_1104_%j.out
#SBATCH --error=results/slurm/pt_eval_1104_%j.err

# Petroleum Q-MAX evaluation v2 (April 2026 reset).
#
# Runs BOTH episodic and carry-forward evaluators on the April training
# (K=70, alpha=0.05) and writes both result JSONs plus a combined summary
# into historicalstudy_petro/results/qmax_1104/.
#
# Key differences from the March evaluation:
#   - K is read from the training YAML (fixes the K_EVAL=500 hardcode bug)
#   - Episodic mode applies training alpha=0.05 at every episode end
#   - Carry-forward mode applies training alpha=0.05 ONLY at the final end
#   - Both report W and J for every strategy, every episode
#   - Episodic adds Wilcoxon signed-rank, bootstrap CI, binomial tests
#     for every (policy vs baseline) pair
#   - Carry-forward adds per-episode W delta distribution and max drawdown
#     on the cumulative trajectory
#   - No overlays (just overlay=none for this first pass)
#   - LSTM deferred (stub in place, --enable-lstm not used)
#
# Auto-tars the output directory and prints the scp command for manual
# download. Does NOT run scp automatically.
#
# Usage:
#   sbatch scripts/slurm/petroleum_qmax_eval_1104.sbatch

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
# Disable .pyc writes — same Lustre race defense as the training sbatches.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR="historicalstudy_petro/results/qmax_1104"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Petroleum Q-MAX evaluation v2 (1104)"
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
    --oos-start 2018-01-01 \
    --output-dir "${OUTPUT_DIR}" \
    --modes both

echo ""
echo "[pt-eval-1104] python runner done at $(date)"

# ---------------------------------------------------------------------------
# Auto-tar the output directory
# ---------------------------------------------------------------------------
TAR_NAME="petroleum_qmax_eval_1104_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
mkdir -p "$(dirname "${TAR_PATH}")"

echo ""
echo "[pt-eval-1104] tar-ing results -> ${TAR_PATH}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball size: ${TAR_SIZE} bytes"

# ---------------------------------------------------------------------------
# Print the scp command the user can run manually from their local machine
# ---------------------------------------------------------------------------
cat <<EOF

==============================================================================
 DOWNLOAD COMMAND (copy-paste on your local machine)
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

After download:
  tar xzf ${TAR_NAME}
  ls historicalstudy_petro/results/qmax_1104/
==============================================================================
EOF

echo ""
echo "[pt-eval-1104] completed $(date)"
