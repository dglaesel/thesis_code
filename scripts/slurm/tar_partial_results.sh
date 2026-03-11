#!/bin/bash
# Tar partial results from any pipeline that timed out.
# Run this on HPC after a TIMEOUT to package whatever finished.
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/tar_partial_results.sh [petroleum|equities|crypto|all]

set -uo pipefail

TARGET="${1:-all}"

echo "============================================"
echo " Packaging partial results"
echo " target: ${TARGET}"
echo " $(date)"
echo "============================================"

# --- Petroleum ---
if [ "${TARGET}" = "petroleum" ] || [ "${TARGET}" = "all" ]; then
    OUT="results/historical_adjusted/petroleum_adjusted_full_pipeline.tar.gz"
    if [ -d "results/historical_adjusted/petroleum" ] || [ -d "data/historical_adjusted/petroleum" ]; then
        echo ""
        echo "=== Petroleum ==="
        tar czf "${OUT}" \
            data/historical_adjusted/petroleum/ \
            data/historical_adjusted/verification/ \
            data/historical_adjusted/preprocessing_report.json \
            results/historical_adjusted/petroleum/ \
            2>/dev/null || tar czf "${OUT}" data/historical_adjusted results/historical_adjusted 2>/dev/null || true
        if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
            ls -lh "${OUT}"
            echo "scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
        else
            echo "  No petroleum results to tar."
        fi
    fi
fi

# --- Equities ---
if [ "${TARGET}" = "equities" ] || [ "${TARGET}" = "all" ]; then
    OUT="results/equities/equities_pre_training.tar.gz"
    if [ -d "results/equities" ]; then
        echo ""
        echo "=== Equities ==="
        tar czf "${OUT}" \
            results/equities/ \
            data/equities/processed/V_MA/preprocessing_report.json \
            data/equities/processed/XLF_VFH/preprocessing_report.json \
            2>/dev/null || tar czf "${OUT}" results/equities/ 2>/dev/null || true
        if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
            ls -lh "${OUT}"
            echo "scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
        else
            echo "  No equities results to tar."
        fi
    fi
fi

# --- Crypto ---
if [ "${TARGET}" = "crypto" ] || [ "${TARGET}" = "all" ]; then
    OUT="results/crypto/crypto_candidate_results.tar.gz"
    if [ -d "results/crypto" ]; then
        echo ""
        echo "=== Crypto ==="
        tar czf "${OUT}" \
            results/crypto/ \
            2>/dev/null || true
        if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
            ls -lh "${OUT}"
            echo "scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
        else
            echo "  No crypto results to tar."
        fi
    fi
fi

echo ""
echo "Done."
