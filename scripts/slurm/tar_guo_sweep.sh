#!/bin/bash
# tar_guo_sweep.sh — Tar the Guo filter sweep results for download.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_guo_sweep.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

SRC="results/historical/petroleum/eval_guo_sweep"

if [ ! -d "${SRC}" ]; then
    echo "ERROR: ${SRC} not found"
    exit 1
fi

N_JSON=$(find "${SRC}" -name "*.json" | wc -l)
echo "Found ${N_JSON} JSON files in ${SRC}"

TAR_PATH="results/historical/guo_sweep_results.tar.gz"
tar czf "${TAR_PATH}" "${SRC}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "Tarball: ${TAR_PATH} (${TAR_SIZE} bytes, $(( TAR_SIZE / 1024 )) KB)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/guo_sweep/

EOF
