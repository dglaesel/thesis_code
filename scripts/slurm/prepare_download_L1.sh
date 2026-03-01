#!/bin/bash
# Verify L1, Riccati, and Robustness results are complete, then create
# fresh tar archives in results/ ready for SCP download.
#
# Run from thesis-empirical directory on HPC:
#   bash scripts/slurm/prepare_download_L1.sh
#
# Only covers L1 + Riccati + Robustness (L2/L3 deliberately skipped).
set -euo pipefail

RUN=20260224_123331
DEST=results
FAIL=0

echo "============================================"
echo "  Phase 2 multi-scale: prepare L1 download"
echo "  RUN_ID: ${RUN}"
echo "============================================"
echo ""

# ------------------------------------------------------------------
# 1. Completeness check
# ------------------------------------------------------------------
echo "=== Step 1: Checking completeness ==="

# --- L1 training (200 expected) ---
L1_COUNT=$(find results/phase2/runs/${RUN}/level_L1 -name summary.json 2>/dev/null | wc -l)
echo "  L1 training:     ${L1_COUNT}/200"
if [ "$L1_COUNT" -lt 200 ]; then
  echo "  WARNING: L1 incomplete (${L1_COUNT}/200)"
  # Show what's missing
  for H in 0.125 0.25 0.375 0.5 0.75; do
    HD="H_$(echo $H | sed 's/\./p/')"
    for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
      [ ! -f "results/phase2/runs/${RUN}/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json" ] \
        && echo "    MISSING: L1 H=${H} s=${S} N=${N} a=${A}"
    done; done; done
  done
  FAIL=1
fi

# --- Riccati (40 expected) ---
RIC_COUNT=$(find results/phase2/runs/${RUN}_riccati_ms -name summary.json 2>/dev/null | wc -l)
echo "  Riccati:          ${RIC_COUNT}/40"
if [ "$RIC_COUNT" -lt 40 ]; then
  echo "  WARNING: Riccati incomplete (${RIC_COUNT}/40)"
  for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
    [ ! -f "results/phase2/runs/${RUN}_riccati_ms/level_L1/H_0p5/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json" ] \
      && echo "    MISSING: s=${S} N=${N} a=${A}"
  done; done; done
  FAIL=1
fi

# --- Robustness low_kappa (12 expected) ---
RLK_COUNT=$(find results/phase2/runs/${RUN}_robust_low_kappa -name summary.json 2>/dev/null | wc -l)
echo "  Robust low_kappa: ${RLK_COUNT}/12"
if [ "$RLK_COUNT" -lt 12 ]; then
  echo "  WARNING: Robust low_kappa incomplete (${RLK_COUNT}/12)"
  FAIL=1
fi

# --- Robustness high_sigma (12 expected) ---
RHS_COUNT=$(find results/phase2/runs/${RUN}_robust_high_sigma -name summary.json 2>/dev/null | wc -l)
echo "  Robust high_sigma: ${RHS_COUNT}/12"
if [ "$RHS_COUNT" -lt 12 ]; then
  echo "  WARNING: Robust high_sigma incomplete (${RHS_COUNT}/12)"
  FAIL=1
fi

echo ""

if [ "$FAIL" -eq 1 ]; then
  echo "*** Some results are missing. Tar files will be created anyway"
  echo "    but counts will be lower than expected."
  echo ""
  read -p "Continue anyway? [y/N] " REPLY
  [ "${REPLY,,}" != "y" ] && { echo "Aborted."; exit 1; }
  echo ""
fi

# ------------------------------------------------------------------
# 2. Remove stale tar files
# ------------------------------------------------------------------
echo "=== Step 2: Removing stale tar files ==="
for F in \
  ${DEST}/ms_L1_${RUN}.tar.gz \
  ${DEST}/ms_riccati_${RUN}.tar.gz \
  ${DEST}/ms_robust_low_kappa_${RUN}.tar.gz \
  ${DEST}/ms_robust_high_sigma_${RUN}.tar.gz; do
  if [ -f "$F" ]; then
    echo "  Removing $F ($(du -h "$F" | cut -f1))"
    rm "$F"
  fi
done
echo ""

# ------------------------------------------------------------------
# 3. Create tar archives (excluding pathwise/ subdirs)
# ------------------------------------------------------------------
echo "=== Step 3: Creating tar archives ==="

echo "  Packing L1..."
tar czf ${DEST}/ms_L1_${RUN}.tar.gz \
  --exclude='pathwise' \
  -C results/phase2/runs/${RUN} level_L1
echo "    -> $(du -h ${DEST}/ms_L1_${RUN}.tar.gz | cut -f1)"

echo "  Packing riccati..."
tar czf ${DEST}/ms_riccati_${RUN}.tar.gz \
  --exclude='pathwise' \
  -C results/phase2/runs ${RUN}_riccati_ms
echo "    -> $(du -h ${DEST}/ms_riccati_${RUN}.tar.gz | cut -f1)"

echo "  Packing robust_low_kappa..."
tar czf ${DEST}/ms_robust_low_kappa_${RUN}.tar.gz \
  --exclude='pathwise' \
  -C results/phase2/runs ${RUN}_robust_low_kappa
echo "    -> $(du -h ${DEST}/ms_robust_low_kappa_${RUN}.tar.gz | cut -f1)"

echo "  Packing robust_high_sigma..."
tar czf ${DEST}/ms_robust_high_sigma_${RUN}.tar.gz \
  --exclude='pathwise' \
  -C results/phase2/runs ${RUN}_robust_high_sigma
echo "    -> $(du -h ${DEST}/ms_robust_high_sigma_${RUN}.tar.gz | cut -f1)"

echo ""

# ------------------------------------------------------------------
# 4. Verify archive contents
# ------------------------------------------------------------------
echo "=== Step 4: Verifying archives ==="
L1_TAR=$(tar tzf ${DEST}/ms_L1_${RUN}.tar.gz | grep -c summary.json)
RIC_TAR=$(tar tzf ${DEST}/ms_riccati_${RUN}.tar.gz | grep -c summary.json)
RLK_TAR=$(tar tzf ${DEST}/ms_robust_low_kappa_${RUN}.tar.gz | grep -c summary.json)
RHS_TAR=$(tar tzf ${DEST}/ms_robust_high_sigma_${RUN}.tar.gz | grep -c summary.json)

printf "  %-30s %3d summary.json  (expect 200)\n" "ms_L1_${RUN}.tar.gz"   "$L1_TAR"
printf "  %-30s %3d summary.json  (expect  40)\n" "ms_riccati_${RUN}.tar.gz" "$RIC_TAR"
printf "  %-30s %3d summary.json  (expect  12)\n" "ms_robust_low_kappa.tar.gz" "$RLK_TAR"
printf "  %-30s %3d summary.json  (expect  12)\n" "ms_robust_high_sigma.tar.gz" "$RHS_TAR"
echo ""

TOTAL=$((L1_TAR + RIC_TAR + RLK_TAR + RHS_TAR))
echo "  Total: ${TOTAL} summary.json files archived (expect 264)"

# Quick pass/fail
if [ "$L1_TAR" -eq 200 ] && [ "$RIC_TAR" -eq 40 ] && \
   [ "$RLK_TAR" -eq 12 ] && [ "$RHS_TAR" -eq 12 ]; then
  echo "  ALL COMPLETE"
else
  echo "  *** INCOMPLETE — check missing list above"
fi
echo ""

# ------------------------------------------------------------------
# 5. Print SCP commands for local download
# ------------------------------------------------------------------
WS=/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical
LOCAL='C:\Users\danie\Documents\Dateien_Lenovo\thesis_claude\24022026\'

echo "=== Step 5: Download from local machine (PowerShell) ==="
echo ""
echo "# All four files in one SCP session:"
echo "scp \"ma_dglaesel@uc3.scc.kit.edu:${WS}/results/{ms_L1_${RUN}.tar.gz,ms_riccati_${RUN}.tar.gz,ms_robust_low_kappa_${RUN}.tar.gz,ms_robust_high_sigma_${RUN}.tar.gz}\" ${LOCAL}"
echo ""
echo "# Or one by one:"
for F in ms_L1_${RUN}.tar.gz ms_riccati_${RUN}.tar.gz \
         ms_robust_low_kappa_${RUN}.tar.gz ms_robust_high_sigma_${RUN}.tar.gz; do
  echo "scp \"ma_dglaesel@uc3.scc.kit.edu:${WS}/results/${F}\" ${LOCAL}"
done
echo ""
echo "Done."
