#!/bin/bash
# Create tar archives of H-estimator results.
# Run from thesis-empirical directory:
#   bash scripts/slurm/tar_h_estimator.sh
#
# Creates two archives in results/:
#   h_estimator_data.tar.gz     — 97 npz files (~1 GB compressed)
#   h_estimator_analysis.tar.gz — json, png, logs (few MB)

set -euo pipefail

DEST=results
SRC=results/h_estimator

echo "============================================"
echo "  H-Estimator: prepare download"
echo "============================================"
echo ""

# ------------------------------------------------------------------
# 1. Completeness check
# ------------------------------------------------------------------
echo "=== Step 1: Checking completeness ==="
NPZ_COUNT=$(ls ${SRC}/h_*.npz 2>/dev/null | wc -l)
LOG_COUNT=$(ls ${SRC}/worker_*.log 2>/dev/null | wc -l)
PNG_COUNT=$(ls ${SRC}/*.png 2>/dev/null | wc -l)
echo "  NPZ files:  ${NPZ_COUNT}/97"
echo "  Worker logs: ${LOG_COUNT}/97"
echo "  PNG plots:   ${PNG_COUNT}"
echo "  JSON:        $(ls ${SRC}/*.json 2>/dev/null | wc -l)"
echo ""

if [ "$NPZ_COUNT" -lt 97 ]; then
    echo "  WARNING: Expected 97 npz files, found ${NPZ_COUNT}"
    echo "  Missing H values:"
    for h in $(seq 2 98 | xargs -I{} printf "0.%02d\n" {}); do
        tag=$(echo "$h" | sed 's/\./_/; s/_/p/')
        tag2="h_$(printf '%sp%s' "${h%.*}" "${h#*.}").npz"
        tag3="h_0p$(printf '%02d' "${h#*.}").npz"
        [ ! -f "${SRC}/${tag3}" ] && echo "    H=${h}"
    done
    echo ""
fi

# ------------------------------------------------------------------
# 2. Remove stale tar files
# ------------------------------------------------------------------
echo "=== Step 2: Removing stale tar files ==="
for F in ${DEST}/h_estimator_data.tar.gz ${DEST}/h_estimator_analysis.tar.gz; do
    if [ -f "$F" ]; then
        echo "  Removing $F ($(du -h "$F" | cut -f1))"
        rm "$F"
    fi
done
echo ""

# ------------------------------------------------------------------
# 3. Create tar archives
# ------------------------------------------------------------------
echo "=== Step 3: Creating tar archives ==="

# Data archive: all npz files (bulk)
echo "  Packing data (npz files)..."
find ${SRC} -maxdepth 1 -name '*.npz' | sort | \
    tar czf ${DEST}/h_estimator_data.tar.gz -T -
echo "    -> $(du -h ${DEST}/h_estimator_data.tar.gz | cut -f1)"

# Analysis archive: everything except npz (json, png, logs — small)
echo "  Packing analysis (json, png, logs)..."
tar czf ${DEST}/h_estimator_analysis.tar.gz \
    --exclude='*.npz' \
    -C results h_estimator
echo "    -> $(du -h ${DEST}/h_estimator_analysis.tar.gz | cut -f1)"

echo ""

# ------------------------------------------------------------------
# 4. Verify
# ------------------------------------------------------------------
echo "=== Step 4: Verifying archives ==="
DATA_NPZ=$(tar tzf ${DEST}/h_estimator_data.tar.gz | grep -c '\.npz$')
ANAL_PNG=$(tar tzf ${DEST}/h_estimator_analysis.tar.gz | grep -c '\.png$' || true)
ANAL_JSON=$(tar tzf ${DEST}/h_estimator_analysis.tar.gz | grep -c '\.json$' || true)
ANAL_LOGS=$(tar tzf ${DEST}/h_estimator_analysis.tar.gz | grep -c 'worker_.*\.log$' || true)

printf "  %-35s %3d npz files   (expect 97)\n" "h_estimator_data.tar.gz" "$DATA_NPZ"
printf "  %-35s %3d png, %d json, %d logs\n" "h_estimator_analysis.tar.gz" "$ANAL_PNG" "$ANAL_JSON" "$ANAL_LOGS"
echo ""

if [ "$DATA_NPZ" -eq 97 ]; then
    echo "  ALL COMPLETE"
else
    echo "  *** INCOMPLETE — ${DATA_NPZ}/97 npz files"
fi
echo ""

# ------------------------------------------------------------------
# 5. Print SCP commands
# ------------------------------------------------------------------
WS=/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical
LOCAL='C:\Users\danie\Documents\Dateien_Lenovo\thesis_claude\24022026\'

echo "=== Step 5: Download from local machine (PowerShell) ==="
echo ""
echo "# Run each line separately in PowerShell (no linebreaks mid-command):"
echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:${WS}/results/h_estimator_data.tar.gz ${LOCAL}"
echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:${WS}/results/h_estimator_analysis.tar.gz ${LOCAL}"
echo ""
echo "Done."
