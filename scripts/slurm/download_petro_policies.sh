#!/bin/bash
# Run this ON the HPC to tar only petroleum Q-max policy summaries.
# Then SCP the tarball to your local machine.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

# Only petro_qm_gp* — NOT hist_bank_qm_gp* or anything else
TMPLIST=$(mktemp)
find results/phase2/runs_qmax -path "*/petro_qm_gp*/summary.json" > "${TMPLIST}"
N=$(wc -l < "${TMPLIST}")

echo "Found ${N} policy summaries (expect 150 = 50 GPs x 3 seeds)"

if [ "$N" -eq 0 ]; then
    echo "ERROR: no petro_qm_gp* summaries found!"
    rm "${TMPLIST}"
    exit 1
fi

# Also grab the param grid
GRID="results/historical/petroleum/param_grid.json"
if [ -f "${GRID}" ]; then
    echo "${GRID}" >> "${TMPLIST}"
    echo "Including param_grid.json"
else
    echo "WARNING: ${GRID} not found — grid point details won't be available"
fi

TARBALL="results/petro_policy_summaries.tar.gz"
tar czf "${TARBALL}" -T "${TMPLIST}"
rm "${TMPLIST}"

echo "Created ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TARBALL} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1303_v1\\with_qmax\\"
