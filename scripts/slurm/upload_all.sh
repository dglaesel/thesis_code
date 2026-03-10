#!/bin/bash
# Upload DATA to HPC (scripts and configs go via git push).
#
# Usage (from local machine, in empiricalstudy_clean/):
#   bash scripts/slurm/upload_all.sh              # all data
#   bash scripts/slurm/upload_all.sh --petro       # petroleum only
#   bash scripts/slurm/upload_all.sh --equities    # equities only
#   bash scripts/slurm/upload_all.sh --crypto      # crypto only

set -euo pipefail

HPC_USER="ma_dglaesel"
HPC_HOST="uc3.scc.kit.edu"
WS="/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical"
DEST="${HPC_USER}@${HPC_HOST}:${WS}"

MODE="${1:-all}"

upload_petro_data() {
    echo "=== Petroleum raw data ==="
    if [ -d "data/historical/raw" ]; then
        echo "  Uploading HO_1m.csv + RB_1m.csv (~4 GB total, may take a while)..."
        scp data/historical/raw/HO_1m.csv data/historical/raw/RB_1m.csv \
            "${DEST}/data/historical/raw/"
        echo "  Done."
    else
        echo "  SKIP: data/historical/raw/ not found"
    fi
}

upload_equity_data() {
    echo "=== Equity data ==="
    # Yahoo daily data (7 pairs)
    for PAIR_DIR in data/equities/*/; do
        [ ! -d "${PAIR_DIR}" ] && continue
        if [ -f "${PAIR_DIR}daily.csv" ]; then
            scp -r "${PAIR_DIR}" "${DEST}/${PAIR_DIR}"
            echo "  Uploaded ${PAIR_DIR}"
        fi
    done
    # Databento 1-min data
    if [ -d "data/equities/databento_1m" ]; then
        echo "  Uploading Databento 1-min CSVs (~390 MB)..."
        scp -r data/equities/databento_1m/ "${DEST}/data/equities/databento_1m/"
        echo "  Done (databento_1m)."
    else
        echo "  SKIP: data/equities/databento_1m/ not found"
    fi
}

upload_crypto_data() {
    echo "=== Crypto data ==="
    if [ -d "data/crypto/raw" ]; then
        scp -r data/crypto/raw/ "${DEST}/data/crypto/raw/"
        echo "  Done (raw)."
    else
        echo "  SKIP: data/crypto/raw/ not found (run crypto_download_data.py first)"
    fi
    if [ -d "data/crypto/processed" ]; then
        scp -r data/crypto/processed/ "${DEST}/data/crypto/processed/"
        echo "  Done (processed)."
    else
        echo "  SKIP: data/crypto/processed/ not found"
    fi
}

case "${MODE}" in
    all)
        upload_petro_data
        upload_equity_data
        upload_crypto_data
        ;;
    --petro)
        upload_petro_data
        ;;
    --equities)
        upload_equity_data
        ;;
    --crypto)
        upload_crypto_data
        ;;
    *)
        echo "Usage: $0 [all|--petro|--equities|--crypto]"
        exit 1
        ;;
esac

echo ""
echo "=== Data upload complete ==="
echo "  Target: ${DEST}"
echo ""
echo "Scripts/configs: use 'git push' (HPC repo tracks origin)"
