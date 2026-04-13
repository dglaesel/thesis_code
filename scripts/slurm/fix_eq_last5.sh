#!/bin/bash
# Fix the last 5 equities grid points with incomplete windowed logsig pools.
# Reruns precompute (14G), then chains training after.
# Usage: bash scripts/slurm/fix_eq_last5.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

EXCLUDE="uc3n001,uc3n022,uc3n048,uc3n062"

echo "Rerunning precompute for gp_010,022,030,038,043 (14G)..."
PRECOMP=$(sbatch --parsable --array=10,22,30,38,43 --mem=14G --exclude=${EXCLUDE} \
    scripts/slurm/equities_qmax_precompute_array.sbatch)
echo "  Precompute: ${PRECOMP}"

echo "Chaining training after precompute..."
sbatch --dependency=afterok:${PRECOMP} \
    --array=30,66,90,114,129 --mem=16G --time=02:00:00 --exclude=${EXCLUDE} \
    scripts/slurm/equities_qmax_train.sbatch
echo "  Training chained."
echo "Done."
