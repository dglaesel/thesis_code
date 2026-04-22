#!/bin/bash
# tar_momentum_grid.sh — Tar the full momentum+guo grid results (including fine sweep).
# Deletes the old partial tarball.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_momentum_grid.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

SRC="results/historical/petroleum/eval_guo_momentum_grid"

if [ ! -d "${SRC}" ]; then
    echo "ERROR: ${SRC} not found"
    exit 1
fi

N_JSON=$(find "${SRC}" -name "*.json" | wc -l)
echo "Found ${N_JSON} JSON files in ${SRC}"

# Delete old partial tarball
OLD="results/historical/guo_momentum_grid_20260422_021827.tar.gz"
if [ -f "${OLD}" ]; then
    echo "Deleting old tarball: ${OLD}"
    rm "${OLD}"
fi

TAR_PATH="results/historical/momentum_grid_full.tar.gz"
tar czf "${TAR_PATH}" "${SRC}"
echo "Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/guo_sweep/

EOF
