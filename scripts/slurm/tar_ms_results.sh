#!/bin/bash
# Create tar archives of all multi-scale results (excluding pathwise/).
# Run from thesis-empirical directory:
#   bash scripts/slurm/tar_ms_results.sh
# Then SCP the files from /tmp/ to local machine.

set -euo pipefail

RUN=20260224_123331
DEST=results

# --- Clean up stale tar files from previous (23022026) run ---
echo "=== Cleaning up old tar files in results/ ==="
for OLD in results/L1_results.tar.gz results/L2_results.tar.gz results/L3_results.tar.gz; do
  if [ -f "$OLD" ]; then
    echo "  Removing ${OLD} ($(du -h "$OLD" | cut -f1))"
    rm "$OLD"
  fi
done
echo ""

echo "=== Creating tar archives (excluding pathwise) ==="

# Main training (per level for manageable size)
for L in L1 L2 L3; do
  echo "Packing ${L}..."
  tar czf ${DEST}/ms_${L}_${RUN}.tar.gz \
    --exclude='pathwise' \
    -C results/phase2/runs/${RUN} level_${L}
  echo "  -> ${DEST}/ms_${L}_${RUN}.tar.gz ($(du -h ${DEST}/ms_${L}_${RUN}.tar.gz | cut -f1))"
done

# Riccati
echo "Packing riccati..."
tar czf ${DEST}/ms_riccati_${RUN}.tar.gz \
  --exclude='pathwise' \
  -C results/phase2/runs ${RUN}_riccati_ms
echo "  -> ${DEST}/ms_riccati_${RUN}.tar.gz ($(du -h ${DEST}/ms_riccati_${RUN}.tar.gz | cut -f1))"

# Robustness
for LBL in low_kappa high_sigma; do
  echo "Packing robust_${LBL}..."
  tar czf ${DEST}/ms_robust_${LBL}_${RUN}.tar.gz \
    --exclude='pathwise' \
    -C results/phase2/runs ${RUN}_robust_${LBL}
  echo "  -> ${DEST}/ms_robust_${LBL}_${RUN}.tar.gz ($(du -h ${DEST}/ms_robust_${LBL}_${RUN}.tar.gz | cut -f1))"
done

# Factorial experiment (auto-discover timestamp-prefixed dirs)
FACT_A_DIR=$(find results/phase2/runs -maxdepth 1 -name '*_factorial_A' -type d 2>/dev/null | head -1)
FACT_B_DIR=$(find results/phase2/runs -maxdepth 1 -name '*_factorial_B' -type d 2>/dev/null | head -1)

if [ -n "${FACT_A_DIR}" ]; then
  FACT_A_NAME=$(basename "${FACT_A_DIR}")
  echo "Packing factorial_A (${FACT_A_NAME})..."
  tar czf ${DEST}/ms_factorial_A.tar.gz \
    --exclude='pathwise' \
    -C results/phase2/runs "${FACT_A_NAME}"
  echo "  -> ${DEST}/ms_factorial_A.tar.gz ($(du -h ${DEST}/ms_factorial_A.tar.gz | cut -f1))"
else
  echo "WARNING: factorial_A directory not found, skipping"
fi

if [ -n "${FACT_B_DIR}" ]; then
  FACT_B_NAME=$(basename "${FACT_B_DIR}")
  echo "Packing factorial_B (${FACT_B_NAME})..."
  tar czf ${DEST}/ms_factorial_B.tar.gz \
    --exclude='pathwise' \
    -C results/phase2/runs "${FACT_B_NAME}"
  echo "  -> ${DEST}/ms_factorial_B.tar.gz ($(du -h ${DEST}/ms_factorial_B.tar.gz | cut -f1))"
else
  echo "WARNING: factorial_B directory not found, skipping"
fi

echo ""
echo "=== All archives created ==="
echo "Summary counts:"
for L in L1 L2 L3; do
  echo "  ${L}: $(tar tzf ${DEST}/ms_${L}_${RUN}.tar.gz | grep summary.json | wc -l) summary.json"
done
echo "  Riccati: $(tar tzf ${DEST}/ms_riccati_${RUN}.tar.gz | grep summary.json | wc -l) summary.json"
echo "  Robust lk: $(tar tzf ${DEST}/ms_robust_low_kappa_${RUN}.tar.gz | grep summary.json | wc -l) summary.json"
echo "  Robust hs: $(tar tzf ${DEST}/ms_robust_high_sigma_${RUN}.tar.gz | grep summary.json | wc -l) summary.json"
[ -f ${DEST}/ms_factorial_A.tar.gz ] && echo "  Factorial A: $(tar tzf ${DEST}/ms_factorial_A.tar.gz | grep summary.json | wc -l) summary.json"
[ -f ${DEST}/ms_factorial_B.tar.gz ] && echo "  Factorial B: $(tar tzf ${DEST}/ms_factorial_B.tar.gz | grep summary.json | wc -l) summary.json"
echo ""
echo "Now run this on your LOCAL machine (PowerShell) to pull the tar files:"
echo "  scp \"ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical/results/ms_*.tar.gz\" C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\24022026\\"
