#!/bin/bash
#SBATCH --job-name=hb-cf-np
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/hb_cf_np_%j.out
#SBATCH --error=results/slurm/hb_cf_np_%j.err

# Carry-forward evaluation with NO-PENALTY policies.
# Q and W persist across episodes.
# Final episode uses conservative (alpha=1.0) policy for orderly liquidation.
#
# Usage: sbatch scripts/slurm/historical_bank_carryforward_nopenalty.sbatch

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

echo "============================================"
echo " Carry-forward: NO-PENALTY policies"
echo " + conservative liquidation on final ep"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate_carryforward.py \
  --data-dir data/historical \
  --results-dir results/historical \
  --config config/historical_bank_nopenalty.yaml \
  --runs-root results/phase2/runs_nopenalty \
  --features-root results/phase2/features \
  --pair-name petroleum \
  --N 4 \
  --arch adnn \
  --windows "5,20,50" \
  --hidden 64 \
  --seeds "0,1,2" \
  --overlay all \
  --run-id-prefix hist_bank_np_gp \
  --liquidation-runs-root results/phase2/runs \
  --liquidation-run-id-prefix hist_bank_gp

echo "[hb-cf-np] evaluation completed $(date)"

# --- Auto-tar results ---
echo "============================================"
echo " Tarring carry-forward results..."
echo "============================================"

OUT="results/historical/historical_cf_nopenalty_results.tar.gz"
FILES=()

# Carry-forward eval JSONs
for f in results/historical/petroleum/bank_eval_carryforward_overlay_*.json; do
  [ -f "$f" ] && FILES+=("$f")
done

# SLURM logs for this job
for f in results/slurm/hb_cf_np_${SLURM_JOB_ID}.out results/slurm/hb_cf_np_${SLURM_JOB_ID}.err; do
  [ -f "$f" ] && FILES+=("$f")
done

if [ ${#FILES[@]} -eq 0 ]; then
  echo "WARNING: no carry-forward results found to tar"
else
  tar czf "${OUT}" "${FILES[@]}"
  echo "Done: ${OUT}"
  ls -lh "${OUT}"
  echo ""
  echo "Download with:"
  echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

echo "[hb-cf-np] all done $(date)"
