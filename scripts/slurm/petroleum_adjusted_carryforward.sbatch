#!/bin/bash
#SBATCH --job-name=padj-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/padj_cf_%j.out
#SBATCH --error=results/slurm/padj_cf_%j.err

# Petroleum adjusted — carry-forward evaluation with Q-MAX policies.
# Q and W persist across episodes.
# Hard position limit |Q| <= 3.0. alpha=0.05 soft terminal penalty.
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/petroleum_adjusted_carryforward.sbatch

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
echo " Carry-forward: Adjusted Q-MAX policies"
echo " alpha=0.05, phi=0.005, v_bar=10.0, q_max=3.0"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/historical_bank_evaluate_carryforward.py \
    --data-dir data/historical_adjusted \
    --results-dir results/historical_adjusted \
    --config config/historical_bank_qmax.yaml \
    --runs-root results/phase2/runs_adjusted_qmax \
    --features-root results/phase2/features_adjusted \
    --pair-name petroleum \
    --N 4 \
    --arch adnn \
    --windows "5,20,50" \
    --hidden 64 \
    --seeds "0,1,2" \
    --overlay all \
    --run-id-prefix hist_adj_gp \
    --q-max 3.0 \
    --output-dir results/historical_adjusted/petroleum/qmax

echo "[padj-cf] evaluation completed $(date)"

# --- Auto-tar results ---
echo "============================================"
echo " Tarring adjusted carry-forward results..."
echo "============================================"

OUT="results/historical_adjusted/petroleum_adjusted_cf_qmax.tar.gz"
FILES=()

for f in results/historical_adjusted/petroleum/qmax/bank_eval_carryforward_overlay_*.json; do
    [ -f "$f" ] && FILES+=("$f")
done

POLICY_ROOT="results/phase2/runs_adjusted_qmax"
if [ -d "${POLICY_ROOT}" ]; then
    while IFS= read -r -d '' f; do
        FILES+=("$f")
    done < <(find "${POLICY_ROOT}" \( -name "policy.pt" -o -name "summary.json" -o -name "training_curve.csv" \) -print0)
    echo "  Found ${#FILES[@]} files"
fi

for f in results/slurm/padj_cf_${SLURM_JOB_ID}.out results/slurm/padj_cf_${SLURM_JOB_ID}.err; do
    [ -f "$f" ] && FILES+=("$f")
done

if [ ${#FILES[@]} -eq 0 ]; then
    echo "WARNING: no results found to tar"
else
    tar czf "${OUT}" "${FILES[@]}"
    echo "Done: ${OUT}"
    ls -lh "${OUT}"
    echo ""
    echo "Download with:"
    echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

echo "[padj-cf] all done $(date)"
