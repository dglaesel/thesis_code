#!/bin/bash
# tar_petro_lstm.sh — Tar petroleum LSTM benchmark results.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_petro_lstm.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

N=$(find results/phase2/runs_qmax -path "*/arch_alstm/summary.json" | wc -l)
echo "Petro LSTM: ${N}/150 summaries"

DATE_TAG=$(date +%Y%m%d)
TAR_PATH="results/petro_lstm_results_${DATE_TAG}.tar.gz"

# Tar only arch_alstm directories under runs_qmax
tar czf "${TAR_PATH}" \
    $(find results/phase2/runs_qmax -type d -name "arch_alstm" | sort)

echo "Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/petro_lstm/

EOF
