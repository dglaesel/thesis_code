#!/bin/bash
#SBATCH --job-name=eq-cf-sweep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/eq_cf_sweep_%j.out
#SBATCH --error=results/slurm/eq_cf_sweep_%j.err

# Equities V/MA carry-forward overlay sweep: inventory decay + momentum filter.
# Runs carry-forward ONLY (no episodic) for each parameter combo.
# Baseline (no overlay) already exists from eval_1404.
#
# Usage:
#   sbatch scripts/slurm/equities_cf_overlay_sweep.sbatch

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

COMMON_ARGS="--asset-class equities \
    --pair-name V_MA \
    --data-dir data/equities/processed \
    --results-dir results/equities \
    --config config/historical_bank_equities_qmax.yaml \
    --runs-root results/equities/V_MA/runs_qmax \
    --features-root results/equities/V_MA/features \
    --N 4 --arch adnn --hidden 64 --seeds 0,1,2 \
    --run-id-prefix eq_vma_qm_gp \
    --feature-id-prefix eq_vma_qm_gp \
    --oos-start 2021-01-01 \
    --output-dir ${OUTPUT_DIR} \
    --modes carryforward"

echo "============================================"
echo " Equities V/MA CF overlay sweep"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# 1. Inventory decay sweep
for LAMBDA in 0.05 0.10 0.20; do
    TAG="decay_${LAMBDA}"
    echo ""
    echo "--- Running: ${TAG} ---"
    python scripts/run_eval_1104.py ${COMMON_ARGS} \
        --inventory-decay ${LAMBDA} \
        --output-tag "${TAG}"
    echo "  done: ${TAG} at $(date)"
done

# 2. Momentum filter only
for MW in 10 20; do
    TAG="momentum_${MW}"
    echo ""
    echo "--- Running: ${TAG} ---"
    python scripts/run_eval_1104.py ${COMMON_ARGS} \
        --momentum-window ${MW} \
        --momentum-threshold 0.0 \
        --output-tag "${TAG}"
    echo "  done: ${TAG} at $(date)"
done

# 3. Combined: decay + momentum
TAG="decay_0.10_momentum_20"
echo ""
echo "--- Running: ${TAG} ---"
python scripts/run_eval_1104.py ${COMMON_ARGS} \
    --inventory-decay 0.10 \
    --momentum-window 20 \
    --momentum-threshold 0.0 \
    --output-tag "${TAG}"
echo "  done: ${TAG} at $(date)"

echo ""
echo "=== All sweeps complete ==="
echo ""
ls -la "${OUTPUT_DIR}"/carryforward_overlay_none*.json
echo ""

TAR_NAME="equities_cf_sweep_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/equities/${TAR_NAME}"
tar czf "${TAR_PATH}" ${OUTPUT_DIR}/carryforward_overlay_none_*.json
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

==============================================================================
EOF

echo "[eq-cf-sweep] completed $(date)"
