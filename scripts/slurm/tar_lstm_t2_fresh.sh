#!/bin/bash
# tar_lstm_t2_fresh.sh — Tar the completed T2 LSTM results.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_lstm_t2_fresh.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEAT_T2="20260301_141024"
SRC="results/phase2/runs/${FEAT_T2}/tier_T2/level_L1"

N_SUMMARY=$(find "${SRC}" -name "summary.json" -path "*/arch_alstm/*" | wc -l)
echo "T2 LSTM: ${N_SUMMARY} summaries"

DATE_TAG=$(date +%Y%m%d)
TAR_PATH="results/lstm_t2_results_${DATE_TAG}.tar.gz"

tar czf "${TAR_PATH}" -C "${SRC}" \
    $(find "${SRC}" -type d -name "arch_alstm" | sed "s|${SRC}/||" | sort)

echo "Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t2/

EOF
