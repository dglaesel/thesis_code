#!/bin/bash
#SBATCH --job-name=pt-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --exclude=uc3n001,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_cf_%j.out
#SBATCH --error=results/slurm/pt_cf_%j.err

# Petroleum Q-MAX carry-forward evaluation via run_evaluate_carryforward.py (OOP).
# Q/W persist across episodes, terminal penalty only at end.
# One sbatch = one command. All config baked in.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "============================================"
echo " Petroleum — Q-max carry-forward evaluation"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/run_evaluate_carryforward.py \
  --asset-class petroleum \
  --data-dir data/historical \
  --results-dir results/historical \
  --config config/historical_bank_qmax.yaml \
  --runs-root results/phase2/runs_qmax \
  --features-root results/phase2/features \
  --windows 3,7,35 \
  --seeds 0,1,2 \
  --oos-start 2021-01-01 \
  --run-id-prefix petro_qm_gp \
  --overlay all \
  --q-max 3.0 \
  --output-dir results/historical/petroleum/eval_qmax_carryforward

echo "[pt-cf] completed $(date)"

# --- Auto-tar + scp command ---
TARBALL="results/historical/petroleum_cf_qmax_results.tar.gz"
tar czf "${TARBALL}" results/historical/petroleum/eval_qmax_carryforward/
echo ""
echo "Download results:"
echo "  scp $(whoami)@uc3.scc.kit.edu:${PROJECT_DIR}/${TARBALL} ."
