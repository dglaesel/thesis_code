#!/bin/bash
# tar_t1_multiscale.sh — Tar T1 multi-scale L1 sig results only.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_t1_multiscale.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

RUN_ID="20260224_123331"
SRC="results/phase2/runs/${RUN_ID}/level_L1"

if [ ! -d "${SRC}" ]; then
    echo "ERROR: ${SRC} not found"
    exit 1
fi

N_SUMMARY=$(find "${SRC}" -name "summary.json" -not -path "*/arch_alstm/*" | wc -l)
echo "T1 L1 multi-scale sig: ${N_SUMMARY} summaries in ${SRC}"

TAR_PATH="results/t1_multiscale_L1_${RUN_ID}.tar.gz"
tar czf "${TAR_PATH}" --exclude='pathwise' -C "results/phase2/runs/${RUN_ID}" level_L1
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "Tarball: ${TAR_PATH} ($(( TAR_SIZE / 1024 )) KB)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/synthetic_t1_multiscale/

EOF
