#!/bin/bash
#SBATCH --job-name=tar-eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm/tar_eval_1404_%j.out
#SBATCH --error=results/slurm/tar_eval_1404_%j.err

# Tar the three completed eval_1404 result sets into a single archive:
#   1. Petroleum eval (ratio-adjusted prices)
#   2. Petroleum carry-forward overlay sweep
#   3. Equities carry-forward overlay sweep
#
# Usage:
#   sbatch scripts/slurm/tar_eval_1404.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "============================================"
echo " Tar eval_1404 results"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Verify all output directories exist ---
PETRO_ADJ="results/historical/petroleum/eval_1404_adjusted"
PETRO_SWEEP="results/historical/petroleum/eval_1404"
EQ_SWEEP="results/equities/V_MA/eval_1404"

MISSING=0
for DIR in "${PETRO_ADJ}" "${PETRO_SWEEP}" "${EQ_SWEEP}"; do
    if [ ! -d "${DIR}" ]; then
        echo "ERROR: ${DIR} not found"
        MISSING=1
    else
        N_FILES=$(find "${DIR}" -name "*.json" | wc -l)
        echo "  OK: ${DIR} (${N_FILES} JSON files)"
    fi
done

if [ "${MISSING}" -eq 1 ]; then
    echo "Aborting — missing directories."
    exit 1
fi

# --- Create combined tarball ---
TAR_PATH="results/eval_1404_all_$(date +%Y%m%d_%H%M%S).tar.gz"

echo ""
echo "Creating ${TAR_PATH} ..."
tar czf "${TAR_PATH}" \
    "${PETRO_ADJ}" \
    "${PETRO_SWEEP}" \
    "${EQ_SWEEP}"

TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball size: ${TAR_SIZE} bytes ($(( TAR_SIZE / 1024 )) KB)"

# --- List contents ---
echo ""
echo "Contents:"
tar tzf "${TAR_PATH}" | head -40
echo "  ..."
echo "  ($(tar tzf "${TAR_PATH}" | wc -l) entries total)"

# --- Print download commands ---
cat <<EOF

==============================================================================
 DOWNLOAD COMMANDS (copy-paste on your local machine)
==============================================================================

# Combined tarball (all 3 eval sets):
scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/

# After download:
#   cd C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/
#   tar xzf eval_1404_all_*.tar.gz
#   -> results/historical/petroleum/eval_1404_adjusted/   (petro adjusted)
#   -> results/historical/petroleum/eval_1404/             (petro CF sweep)
#   -> results/equities/V_MA/eval_1404/                   (equities CF sweep)

# Or download individually (tarballs from the original jobs):
scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/results/historical/petroleum_eval_adjusted_*.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/
scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/results/historical/petroleum_cf_sweep_*.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/
scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/results/equities/equities_cf_sweep_*.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/equities_historical_april/

==============================================================================
EOF

echo "[tar-eval] completed $(date)"
