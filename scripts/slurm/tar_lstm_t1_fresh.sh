#!/bin/bash
# tar_lstm_t1_fresh.sh — Tar the current (non-stale) LSTM T1 results.
# Creates a timestamped tarball and prints the scp command.
#
# Usage (on HPC):
#   bash scripts/slurm/tar_lstm_t1_fresh.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEAT_T1="20260224_123331"
RUNS_ROOT="results/phase2/runs"
SRC="${RUNS_ROOT}/${FEAT_T1}/level_L1"

H_VALUES="0.125 0.25 0.375 0.5 0.75"
SEEDS="0 1 2 3 4"

format_h_tag() {
    python3 -c "
x = float('${1}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
"
}

echo "=== LSTM T1 results check ==="

N_OK=0
N_MISS=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        S="${SRC}/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm/summary.json"
        if [ -f "${S}" ]; then
            J=$(python3 -c "import json; print(f'{json.load(open(\"${S}\")).get(\"test_J\",0):.4f}')")
            echo "  OK  H=${H} seed=${SEED}  test_J=${J}"
            N_OK=$((N_OK + 1))
        else
            echo "  MISS  H=${H} seed=${SEED}"
            N_MISS=$((N_MISS + 1))
        fi
    done
done

echo ""
echo "  Complete: ${N_OK}/25, Missing: ${N_MISS}/25"

if [ "${N_MISS}" -gt 0 ]; then
    echo "  WARNING: ${N_MISS} tasks still missing. Tarring what we have."
fi

DATE_TAG=$(date +%Y%m%d)
TAR_PATH="results/lstm_t1_results_${DATE_TAG}.tar.gz"

# Tar only the arch_alstm directories (skip other arch dirs if any)
tar czf "${TAR_PATH}" -C "${SRC}" \
    $(for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        for SEED in ${SEEDS}; do
            D="H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
            if [ -d "${SRC}/${D}" ]; then
                echo "${D}"
            fi
        done
    done)

TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo ""
echo "  Tarball: ${TAR_PATH} (${TAR_SIZE} bytes, $(( TAR_SIZE / 1024 )) KB)"

cat <<EOF

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t1/

EOF
