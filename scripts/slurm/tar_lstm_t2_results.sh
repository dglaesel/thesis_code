#!/bin/bash
# Tar LSTM tier2 results for download.
# Run on the LOGIN NODE (not sbatch).
#
# Usage (from project root):
#   bash scripts/slurm/tar_lstm_t2_results.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEATURE_RUN_ID="20260301_141024"
RUNS_ROOT="results/phase2/runs"
T2_BASE="${RUNS_ROOT}/${FEATURE_RUN_ID}/tier_T2/level_L1"

echo "Scanning LSTM tier2 results..."

FILES=$(find "${T2_BASE}" -path "*/arch_alstm/summary.json" 2>/dev/null)
N_FILES=$(echo "$FILES" | grep -c "summary.json" || true)

if [ "$N_FILES" -eq 0 ]; then
    echo "ERROR: no summary.json files found"
    exit 1
fi

echo "  found ${N_FILES} summary.json files (25 = complete, 24 = one missing)"

TAR_NAME="lstm_t2_results.tar.gz"
TAR_PATH="results/${TAR_NAME}"

cd "${T2_BASE}"
tar czf "${PROJECT_DIR}/${TAR_PATH}" \
    $(find . -path "*/arch_alstm/summary.json") \
    2>/dev/null
cd "${PROJECT_DIR}"

TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo ""
echo "  tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"
echo "  contents:"
tar tzf "${TAR_PATH}" | head -30 | sed 's/^/    /'
TOTAL=$(tar tzf "${TAR_PATH}" | wc -l)
echo "    ... (${TOTAL} files total)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND:
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t2/

==============================================================================

EOF
