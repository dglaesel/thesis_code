#!/bin/bash
# Copy tasklist from grid output path to where training expects it,
# then submit precompute. One command.
#
# The grid already ran (job 3914181, 50 points). It wrote the tasklist
# to results/historical/petroleum/tasklist_qmax.txt but the training
# sbatch reads from config/petroleum_qmax_tasklist.txt.
#
# Usage (from project root on HPC):
#   bash scripts/slurm/petroleum_grid_and_precompute.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

SRC="results/historical/petroleum/tasklist_qmax.txt"
DST="config/petroleum_qmax_tasklist.txt"

if [ -f "${SRC}" ]; then
    cp "${SRC}" "${DST}"
    echo "Copied tasklist: ${SRC} -> ${DST}"
    echo "  $(wc -l < "${DST}") tasks"
elif [ -f "${DST}" ]; then
    echo "Tasklist already at ${DST} ($(wc -l < "${DST}") tasks)"
else
    echo "ERROR: no tasklist found at ${SRC} or ${DST}"
    echo "Run: sbatch scripts/slurm/petroleum_grid_rebuild.sbatch"
    exit 1
fi

echo ""
echo "Submitting precompute..."
sbatch scripts/slurm/historical_bank_precompute.sbatch

echo ""
echo "After precompute completes, submit training:"
echo "  sbatch scripts/slurm/petroleum_qmax_train.sbatch"
