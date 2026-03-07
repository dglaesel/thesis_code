#!/bin/bash
# SLURM array job for precomputing simulation paths + log-signatures.
# Submit AFTER crypto_pipeline completes:
#   sbatch --array=0-99 scripts/crypto/slurm_crypto_precompute.sh
#
# Each task precomputes one OOS window (~5-15 min each).
# Adjust --array range based on number of windows (check pipeline output).

#SBATCH --job-name=crypto_pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/crypto_pre_%A_%a.out
#SBATCH --error=logs/crypto_pre_%A_%a.err

set -euo pipefail

if [ -f .python_module ]; then
    module load "$(cat .python_module)"
else
    module load devel/python/3.11 2>/dev/null || module load devel/python/3.12
fi

source venv/bin/activate

python -c "import iisignature; assert hasattr(iisignature, 'logsigjoin'), 'logsigjoin missing'"

N=${CRYPTO_N:-2}

echo "Precompute window ${SLURM_ARRAY_TASK_ID}: N=${N}"

python scripts/crypto/crypto_precompute.py \
    --config config/crypto.yaml \
    --N "$N" \
    --window-idx "$SLURM_ARRAY_TASK_ID"

echo "Done: window ${SLURM_ARRAY_TASK_ID}"
