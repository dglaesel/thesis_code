#!/bin/bash
# Run this ON the HPC to tar petroleum Q-max policy weights (policy.pt).
# These are the actual trained model weights — ~25KB each, ~4MB total.
# Then SCP the tarball to your local machine.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

# Only petro_qm_gp* policy.pt files
TMPLIST=$(mktemp)
find results/phase2/runs_qmax -path "*/petro_qm_gp*/policy.pt" > "${TMPLIST}"
N=$(wc -l < "${TMPLIST}")

echo "Found ${N} policy weight files (expect 150 = 50 GPs x 3 seeds)"

if [ "$N" -eq 0 ]; then
    echo "ERROR: no petro_qm_gp* policy.pt files found!"
    rm "${TMPLIST}"
    exit 1
fi

# Also grab norm_stats if they exist alongside the policies
find results/phase2/runs_qmax -path "*/petro_qm_gp*/norm_stats.json" >> "${TMPLIST}" 2>/dev/null || true
N2=$(wc -l < "${TMPLIST}")
echo "Total files (weights + norm_stats): ${N2}"

TARBALL="results/petro_policy_weights.tar.gz"
tar czf "${TARBALL}" -T "${TMPLIST}"
rm "${TMPLIST}"

echo "Created ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TARBALL} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1303_v1\\with_qmax\\"
