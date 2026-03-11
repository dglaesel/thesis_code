#!/bin/bash
#SBATCH --job-name=tar-all
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm/tar_all_partial_%j.out
#SBATCH --error=results/slurm/tar_all_partial_%j.err

###############################################################################
# Tar ALL partial results from the 3 timed-out/failed pipelines into one
# archive.  Run as a 10-minute throwaway job so it won't eat walltime.
#
# Submit:
#   sbatch scripts/slurm/tar_all_partial_1103.sbatch
###############################################################################

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

OUT="results/partial_results_1103.tar.gz"

echo "============================================"
echo " Tar all partial results (1103)"
echo " $(date)"
echo "============================================"

# Collect everything that exists into one archive
tar czf "${OUT}" \
    data/historical_adjusted/                               \
    results/historical_adjusted/                            \
    results/equities/                                       \
    data/equities/processed/V_MA/preprocessing_report.json  \
    data/equities/processed/XLF_VFH/preprocessing_report.json \
    results/crypto/                                         \
    data/crypto/processed/                                  \
    results/slurm/petro_adj_full_3457699.*                  \
    results/slurm/eq_v_ma_3457156.*                         \
    results/slurm/crypto_cand_3455012.*                     \
    2>/dev/null || true

if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
    ls -lh "${OUT}"
    echo ""
    echo "Download with:"
    echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\1103_v1\\"
else
    echo "ERROR: tar produced empty or no file"
    # Fallback: tar whatever directories exist
    tar czf "${OUT}" \
        data/historical_adjusted/ \
        results/historical_adjusted/ \
        results/equities/ \
        results/crypto/ \
        2>/dev/null || echo "Fallback tar also failed"
    ls -lh "${OUT}" 2>/dev/null || true
fi

echo ""
echo "Done. $(date)"
