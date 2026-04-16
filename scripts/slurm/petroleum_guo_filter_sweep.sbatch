#!/bin/bash
#SBATCH --job-name=pt-guo-sweep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_guo_sweep_%j.out
#SBATCH --error=results/slurm/pt_guo_sweep_%j.err

# Petroleum carry-forward evaluation with Guo et al. segmented signature
# overlay sweep.  Tests whether the 2D pair-level filter (on raw log HO/RB
# prices) improves carry-forward performance.
#
# Sweeps: threshold × require_d × block_mode
# Baseline (overlay=none) already exists from eval_1404.
#
# Usage:
#   sbatch scripts/slurm/petroleum_guo_filter_sweep.sbatch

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

OUTPUT_DIR="results/historical/petroleum/eval_guo_sweep"
mkdir -p "${OUTPUT_DIR}"

COMMON_ARGS="--asset-class petroleum \
    --pair-name petroleum \
    --data-dir data/historical \
    --results-dir results/historical \
    --config config/historical_bank_qmax.yaml \
    --runs-root results/phase2/runs_qmax \
    --features-root results/phase2/features \
    --N 4 --arch adnn --hidden 64 --seeds 0,1,2 \
    --run-id-prefix petro_qm_gp \
    --feature-id-prefix petro_qm_gp \
    --oos-start 2021-01-01 \
    --output-dir ${OUTPUT_DIR} \
    --modes carryforward"

echo "============================================"
echo " Petroleum Guo filter sweep"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Sweep segmented_sig overlay parameters ---
# Threshold: fraction of rolling C mean below which we trade
# require_d: also require D > 0 (both assets same direction)
# block_mode: hard (v_bar=0) vs soft (v_bar scaled down)

for THRESH in 0.50 0.75 1.00 1.25 1.50; do
    for REQ_D in false true; do
        for MODE in hard soft; do
            TAG="guo_t${THRESH}_d${REQ_D}_${MODE}"
            echo ""
            echo "--- Running: ${TAG} ---"
            python scripts/run_eval_1104.py ${COMMON_ARGS} \
                --overlay segmented_sig \
                --overlay-kwargs threshold ${THRESH} \
                    require_d_positive ${REQ_D} \
                    block_mode ${MODE} \
                    short_window 60 \
                    long_window 500 \
                    sizing_when_blocked 0.3 \
                --output-tag "${TAG}"
            echo "  done: ${TAG} at $(date)"
        done
    done
done

echo ""
echo "=== All sweeps complete ==="

TAR_NAME="petroleum_guo_sweep_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/

==============================================================================
EOF

echo "[pt-guo-sweep] completed $(date)"
