#!/bin/bash
#SBATCH --job-name=crypto-cf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/crypto_cf_%j.out
#SBATCH --error=results/slurm/crypto_cf_%j.err

# Crypto SOL/ETH — carry-forward evaluation.
# Q and W persist across evaluation windows.
# c=0.0009 (Binance taker fee), q_max=3.0.
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/crypto_carryforward.sbatch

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

CONFIG="config/crypto.yaml"
RESULTS="results/crypto/SOL_ETH"
RUNS_ROOT="${RESULTS}/runs"

echo "============================================"
echo " Crypto SOL/ETH — Carry-forward Evaluation"
echo " c=0.0009, q_max=3.0"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python scripts/crypto/crypto_walk_forward.py \
    --config "${CONFIG}" \
    --runs-root "${RUNS_ROOT}" \
    --q-max 3.0

echo "[crypto-cf] evaluation completed $(date)"

# --- Auto-tar ---
OUT="results/crypto/crypto_carryforward_results.tar.gz"
FILES=()

for f in "${RESULTS}"/walk_forward*.json "${RESULTS}"/carryforward*.json; do
    [ -f "$f" ] && FILES+=("$f")
done

if [ -d "${RUNS_ROOT}" ]; then
    while IFS= read -r -d '' f; do
        FILES+=("$f")
    done < <(find "${RUNS_ROOT}" \( -name "policy.pt" -o -name "summary.json" \) -print0)
fi

for f in results/slurm/crypto_cf_${SLURM_JOB_ID}.out results/slurm/crypto_cf_${SLURM_JOB_ID}.err; do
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

echo "[crypto-cf] all done $(date)"
