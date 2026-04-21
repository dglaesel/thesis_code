#!/bin/bash
#SBATCH --job-name=pt-guo-mom
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_guo_mom_%j.out
#SBATCH --error=results/slurm/pt_guo_mom_%j.err

# Combined Guo segmented signature + momentum_20 overlay.
# Tests whether the two orthogonal signals stack:
#   - Guo (bar-level): scales v_bar by 0.3 when pair decorrelates
#   - Momentum (episode-level): scales v_bar down when rolling Sharpe < 0
#
# Uses the best Guo settings from the sweep: t=1.50, D>0, soft
# Combined with momentum_20 (the best standalone overlay).
#
# Usage:
#   sbatch scripts/slurm/petroleum_guo_plus_momentum.sbatch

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

OUTPUT_DIR="results/historical/petroleum/eval_guo_plus_momentum"
mkdir -p "${OUTPUT_DIR}"

COMMON="--asset-class petroleum \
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
echo " Guo + Momentum combined overlay"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# 1. Best Guo (t=1.50+D>0+soft) + momentum_20
echo ""
echo "--- guo_t1.50_dtrue_soft + momentum_20 ---"
python scripts/run_eval_1104.py ${COMMON} \
    --overlay segmented_sig \
    --overlay-kwargs threshold 1.50 require_d_positive true block_mode soft short_window 60 long_window 500 sizing_when_blocked 0.3 \
    --momentum-window 20 \
    --momentum-threshold 0.0 \
    --output-tag "guo_best_plus_momentum_20"
echo "  done $(date)"

# 2. Second-best Guo (t=1.00+D>0+soft) + momentum_20
echo ""
echo "--- guo_t1.00_dtrue_soft + momentum_20 ---"
python scripts/run_eval_1104.py ${COMMON} \
    --overlay segmented_sig \
    --overlay-kwargs threshold 1.00 require_d_positive true block_mode soft short_window 60 long_window 500 sizing_when_blocked 0.3 \
    --momentum-window 20 \
    --momentum-threshold 0.0 \
    --output-tag "guo_t1.00_plus_momentum_20"
echo "  done $(date)"

# 3. Best Guo + momentum_10 (tighter momentum)
echo ""
echo "--- guo_t1.50_dtrue_soft + momentum_10 ---"
python scripts/run_eval_1104.py ${COMMON} \
    --overlay segmented_sig \
    --overlay-kwargs threshold 1.50 require_d_positive true block_mode soft short_window 60 long_window 500 sizing_when_blocked 0.3 \
    --momentum-window 10 \
    --momentum-threshold 0.0 \
    --output-tag "guo_best_plus_momentum_10"
echo "  done $(date)"

echo ""
echo "=== All runs complete ==="
ls -la "${OUTPUT_DIR}"/*.json

TAR_NAME="guo_plus_momentum_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
echo "  Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/guo_sweep/

==============================================================================
EOF

echo "[pt-guo-mom] completed $(date)"
