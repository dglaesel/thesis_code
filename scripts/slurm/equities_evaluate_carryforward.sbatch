#!/bin/bash
#SBATCH --job-name=eq-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/eq_cf_%j.out
#SBATCH --error=results/slurm/eq_cf_%j.err

# Equities (V_MA) carry-forward evaluation via run_evaluate_carryforward.py (OOP).
# Q/W persist across episodes, terminal penalty only at end.
# One sbatch = one command. All config baked in.

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "============================================"
echo " Equities V_MA — Carry-forward evaluation"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/run_evaluate_carryforward.py \
  --asset-class equities \
  --pair-name V_MA \
  --data-dir data/equities/processed \
  --results-dir results/equities \
  --config config/historical_bank_equities_qmax.yaml \
  --runs-root results/equities/V_MA/runs_qmax \
  --features-root results/equities/V_MA/features \
  --windows 12,26,130 \
  --seeds 0,1,2 \
  --oos-start 2021-01-01 \
  --run-id-prefix eq_vma_qm_gp \
  --feature-id-prefix eq_vma_gp \
  --overlay all \
  --q-max 4.5 \
  --output-dir results/equities/V_MA/eval_carryforward

echo "[eq-cf] completed $(date)"

# --- Auto-tar + scp command ---
TARBALL="results/equities/equities_cf_results.tar.gz"
tar czf "${TARBALL}" results/equities/V_MA/eval_carryforward/
echo ""
echo "Download results:"
echo "  scp $(whoami)@uc3.scc.kit.edu:${PROJECT_DIR}/${TARBALL} ."
