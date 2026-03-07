#!/bin/bash
# SLURM array job for walk-forward training + evaluation.
# Submit AFTER crypto_precompute completes:
#   sbatch --array=0-99 scripts/crypto/slurm_crypto_walkforward.sh
#
# Each task trains a policy on precomputed features and evaluates on real OOS data.
# Adjust --array range to match precompute (same number of windows).

#SBATCH --job-name=crypto_wf
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/crypto_wf_%A_%a.out
#SBATCH --error=logs/crypto_wf_%A_%a.err

set -euo pipefail

if [ -f .python_module ]; then
    module load "$(cat .python_module)"
else
    module load devel/python/3.11 2>/dev/null || module load devel/python/3.12
fi

source venv/bin/activate

python -c "import iisignature; assert hasattr(iisignature, 'logsigjoin'), 'logsigjoin missing'"

N=${CRYPTO_N:-2}
ARCH=${CRYPTO_ARCH:-A_lin}
OVERLAY=${CRYPTO_OVERLAY:-none}

echo "Window ${SLURM_ARRAY_TASK_ID}: N=${N}, arch=${ARCH}, overlay=${OVERLAY}"

python scripts/crypto/crypto_walk_forward.py \
    --config config/crypto.yaml \
    --N "$N" \
    --arch "$ARCH" \
    --overlay "$OVERLAY" \
    --window-idx "$SLURM_ARRAY_TASK_ID"

echo "Done: window ${SLURM_ARRAY_TASK_ID}"
