#!/bin/bash
#SBATCH --job-name=hb-cf-qm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/hb_cf_qm_%j.out
#SBATCH --error=results/slurm/hb_cf_qm_%j.err

# Carry-forward evaluation with Q-MAX constrained policies.
# Q and W persist across episodes.
# Hard position limit |Q| <= 3.0 enforced on all strategies.
# alpha=0.05 provides soft terminal penalty (no liquidation bank needed).
#
# Usage: sbatch scripts/slurm/historical_bank_carryforward_qmax.sbatch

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
echo " Carry-forward: Q-MAX policies (q_max=3.0)"
echo " alpha=0.05, phi=0.005, v_bar=10.0"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate_carryforward.py \
  --data-dir data/historical \
  --results-dir results/historical \
  --config config/historical_bank_qmax.yaml \
  --runs-root results/phase2/runs_qmax \
  --features-root results/phase2/features \
  --pair-name petroleum \
  --N 4 \
  --arch adnn \
  --windows "5,20,50" \
  --hidden 64 \
  --seeds "0,1,2" \
  --overlay all \
  --run-id-prefix hist_bank_qm_gp \
  --q-max 3.0 \
  --output-dir results/historical/petroleum/qmax

echo "[hb-cf-qm] evaluation completed $(date)"

# --- Auto-tar results + policies ---
echo "============================================"
echo " Tarring carry-forward qmax results + policies..."
echo "============================================"

OUT="results/historical/historical_cf_qmax_results.tar.gz"
FILES=()

# Carry-forward eval JSONs
for f in results/historical/petroleum/qmax/bank_eval_carryforward_overlay_*.json; do
  [ -f "$f" ] && FILES+=("$f")
done

# Trained policies: policy.pt, summary.json, training_curve.csv, wealth_fan.png
# (skip pathwise/*.npy to keep tarball manageable)
POLICY_ROOT="results/phase2/runs_qmax"
if [ -d "${POLICY_ROOT}" ]; then
  while IFS= read -r -d '' f; do
    FILES+=("$f")
  done < <(find "${POLICY_ROOT}" \( -name "policy.pt" -o -name "summary.json" -o -name "training_curve.csv" -o -name "wealth_fan.png" \) -print0)
  echo "  Found ${#FILES[@]} files (eval JSONs + policy bank)"
else
  echo "  WARNING: ${POLICY_ROOT} not found"
fi

# SLURM logs for this job
for f in results/slurm/hb_cf_qm_${SLURM_JOB_ID}.out results/slurm/hb_cf_qm_${SLURM_JOB_ID}.err; do
  [ -f "$f" ] && FILES+=("$f")
done

if [ ${#FILES[@]} -eq 0 ]; then
  echo "WARNING: no carry-forward qmax results found to tar"
else
  tar czf "${OUT}" "${FILES[@]}"
  echo "Done: ${OUT}"
  ls -lh "${OUT}"
  echo ""
  echo "Download with:"
  echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

echo "[hb-cf-qm] all done $(date)"
