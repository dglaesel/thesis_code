#!/bin/bash
# Tar only the policy bank files (policy.pt, summary.json, norm_stats)
# from results/phase2/, ignoring all other Phase 2 run data.
#
# Run from project root on HPC:
#   bash scripts/tar_policy_bank.sh

set -euo pipefail

OUTFILE="results/policy_bank.tar.gz"

echo "Collecting policy bank files..."

# Find policy.pt and summary.json from hist_bank_gp* runs
# Find norm_stats from hist_bank_gp* features
# This excludes all the old 20260220_* etc. run directories and
# all precomputed feature arrays (memmap files, logsig pools)

find results/phase2/runs/hist_bank_gp*/  \
    \( -name "policy.pt" -o -name "summary.json" \) \
    -print > /tmp/policy_bank_files.txt

find results/phase2/features/hist_bank_gp*/ \
    -name "norm_stats_*.npz" \
    -print >> /tmp/policy_bank_files.txt

# Also grab the grid metadata
if [ -f results/historical/petroleum/param_grid.json ]; then
    echo "results/historical/petroleum/param_grid.json" >> /tmp/policy_bank_files.txt
fi
if [ -f results/historical/petroleum/calibrations.json ]; then
    echo "results/historical/petroleum/calibrations.json" >> /tmp/policy_bank_files.txt
fi

N_FILES=$(wc -l < /tmp/policy_bank_files.txt)
echo "  Found $N_FILES files to archive"

tar czf "$OUTFILE" -T /tmp/policy_bank_files.txt
rm /tmp/policy_bank_files.txt

SIZE=$(du -h "$OUTFILE" | cut -f1)
echo "  Created $OUTFILE ($SIZE)"
echo "Done."
