#!/bin/bash
#SBATCH --job-name=hb-eval-np
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/hb_eval_np_%j.out
#SBATCH --error=results/slurm/hb_eval_np_%j.err

# Episodic evaluation of NO-PENALTY policy bank.
# Same format as the conservative eval (bank_eval_results_overlay_*.json)
# but using nopenalty policies (alpha=0, phi=0.005, v_bar=10).
#
# Outputs to results/historical/nopenalty/petroleum/bank_eval_results_overlay_*.json
# to avoid overwriting the conservative results.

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

OVERLAY=${OVERLAY:-all}
SEEDS=${SEEDS:-0,1,2}
WINDOWS=${WINDOWS:-5,20,50}

# Create output dir (separate from conservative results)
OUTPUT_DIR="results/historical/nopenalty/petroleum"
mkdir -p "${OUTPUT_DIR}"

echo "============================================"
echo " Episodic eval — NO-PENALTY policy bank"
echo " overlay=${OVERLAY}"
echo " runs_root=results/phase2/runs_nopenalty"
echo " output=${OUTPUT_DIR}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate.py \
  --data-dir data/historical \
  --results-dir results/historical \
  --config config/historical_bank_nopenalty.yaml \
  --runs-root results/phase2/runs_nopenalty \
  --features-root results/phase2/features \
  --pair-name petroleum \
  --N 4 \
  --arch adnn \
  --windows "${WINDOWS}" \
  --hidden 64 \
  --seeds "${SEEDS}" \
  --overlay "${OVERLAY}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id-prefix hist_bank_np_gp

echo "[hb-eval-np] completed $(date)"
