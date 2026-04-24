#!/bin/bash
#SBATCH --job-name=pt-lstm-ev
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_lstm_eval_%j.out
#SBATCH --error=results/slurm/pt_lstm_eval_%j.err

# Petroleum LSTM carry-forward evaluation.
# Same protocol as the signature eval (eval_1404): frozen beta, daily
# recalibration, nearest-grid-point LSTM selection, carry-forward Q/W.
#
# The LSTM policy bank is in the same runs_root as the sig bank
# (results/phase2/runs_qmax), just under arch_alstm instead of arch_adnn.
#
# Usage:
#   sbatch scripts/slurm/petro_lstm_eval.sbatch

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

OUTPUT_DIR="results/historical/petroleum/eval_lstm"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Petroleum LSTM carry-forward evaluation"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

python scripts/run_eval_1104.py \
    --asset-class petroleum \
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
    --output-dir "${OUTPUT_DIR}" \
    --modes carryforward \
    --enable-lstm

echo ""
echo "[pt-lstm-ev] done at $(date)"

TAR_PATH="results/historical/petro_lstm_eval.tar.gz"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
echo "  Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/petro_lstm/

==============================================================================
EOF
