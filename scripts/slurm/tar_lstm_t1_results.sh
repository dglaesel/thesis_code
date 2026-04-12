#!/bin/bash
# Tar LSTM tier1 results for download.
# Run on the LOGIN NODE (not sbatch — it's fast, just tarring JSONs).
#
# Usage (from project root on HPC):
#   bash scripts/slurm/tar_lstm_t1_results.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEATURE_RUN_ID="20260224_123331"
RUNS_ROOT="results/phase2/runs"
T1_BASE="${RUNS_ROOT}/${FEATURE_RUN_ID}/level_L1"

echo "Scanning LSTM tier1 results..."

# Find all summary.json files under arch_alstm
FILES=$(find "${T1_BASE}" -path "*/arch_alstm/summary.json" 2>/dev/null)
N_FILES=$(echo "$FILES" | grep -c "summary.json" || true)

if [ "$N_FILES" -eq 0 ]; then
    echo "ERROR: no summary.json files found under ${T1_BASE}/*/arch_alstm/"
    exit 1
fi

echo "  found ${N_FILES} summary.json files"

# Also grab training loss curves if they exist
LOSS_FILES=$(find "${T1_BASE}" -path "*/arch_alstm/training_loss.npy" 2>/dev/null | head -1)
if [ -n "$LOSS_FILES" ]; then
    echo "  training_loss.npy files also present — including them"
    PATTERN="*/arch_alstm/{summary.json,training_loss.npy}"
else
    PATTERN="*/arch_alstm/summary.json"
fi

TAR_NAME="lstm_t1_results.tar.gz"
TAR_PATH="results/${TAR_NAME}"

# Tar all arch_alstm directories (summary.json + any other small files)
cd "${T1_BASE}"
tar czf "${PROJECT_DIR}/${TAR_PATH}" \
    $(find . -path "*/arch_alstm/summary.json") \
    $(find . -path "*/arch_alstm/training_loss.npy" 2>/dev/null) \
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
 DOWNLOAD COMMAND — run on your local machine:
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t1/

After download:
  cd C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t1/
  tar xzf ${TAR_NAME}

==============================================================================

EOF
