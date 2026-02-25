#!/bin/bash
# Run from thesis-empirical directory on HPC:
#   bash scripts/slurm/check_missing_ms.sh
RUN=20260224_123331

echo "=== SUMMARY.JSON COUNTS ==="
for L in L1 L2 L3; do
  echo "$L: $(find results/phase2/runs/${RUN}/level_${L} -name summary.json 2>/dev/null | wc -l)/200"
done
echo "Riccati: $(find results/phase2/runs/${RUN}_riccati_ms -name summary.json 2>/dev/null | wc -l)/40"
echo "Robust lk: $(find results/phase2/runs/${RUN}_robust_low_kappa -name summary.json 2>/dev/null | wc -l)/12"
echo "Robust hs: $(find results/phase2/runs/${RUN}_robust_high_sigma -name summary.json 2>/dev/null | wc -l)/12"

echo ""
echo "=== PRECOMPUTE FEATURES CHECK ==="
# Main: 75 feature dirs (3 levels x 5 H x 5 seeds)
for LEVEL in L1 L2 L3; do
  if [ "$LEVEL" = "L1" ]; then INT=exact; else INT=milstein; fi
  OK=0; MISS=0
  for H in 0.125 0.25 0.375 0.5 0.75; do
    HD="H_$(echo $H | sed 's/\./p/')"
    for S in 0 1 2 3 4; do
      D="results/phase2/features/${RUN}/level_${LEVEL}/${HD}/seed_${S}/integrator_${INT}"
      if [ -f "${D}/windows_meta.json" ] && [ -f "${D}/pool_logsig_N4_w5_fp32.npy" ]; then
        OK=$((OK+1))
      else
        MISS=$((MISS+1))
        echo "  MISSING FEATURES: ${LEVEL} ${HD} seed_${S}"
      fi
    done
  done
  echo "Features ${LEVEL}: ${OK}/25 ok, ${MISS} missing"
done
# Riccati features
OK=0; MISS=0
for S in 0 1 2 3 4; do
  D="results/phase2/features/${RUN}_riccati_ms/level_L1/H_0p5/seed_${S}/integrator_exact"
  if [ -f "${D}/windows_meta.json" ]; then OK=$((OK+1)); else MISS=$((MISS+1)); echo "  MISSING: riccati seed_${S}"; fi
done
echo "Features riccati: ${OK}/5 ok, ${MISS} missing"
# Robustness features
for LBL in low_kappa high_sigma; do
  OK=0; MISS=0
  for H in 0.25 0.5; do
    HD="H_$(echo $H | sed 's/\./p/')"
    for S in 0 1 2; do
      D="results/phase2/features/${RUN}_robust_${LBL}/level_L1/${HD}/seed_${S}/integrator_exact"
      if [ -f "${D}/windows_meta.json" ]; then OK=$((OK+1)); else MISS=$((MISS+1)); echo "  MISSING: ${LBL} ${HD} seed_${S}"; fi
    done
  done
  echo "Features ${LBL}: ${OK}/6 ok, ${MISS} missing"
done

echo ""
echo "=== MISSING MAIN TRAINING ==="
TOTAL_MISS=0
for LEVEL in L1 L2 L3; do
  if [ "$LEVEL" = "L1" ]; then INT=exact; else INT=milstein; fi
  LMISS=0
  for H in 0.125 0.25 0.375 0.5 0.75; do
    HD="H_$(echo $H | sed 's/\./p/')"
    for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
      [ ! -f "results/phase2/runs/${RUN}/level_${LEVEL}/${HD}/seed_${S}/integrator_${INT}/N_${N}/arch_${A}/summary.json" ] && { echo "${LEVEL} H=${H} s=${S} N=${N} a=${A}"; LMISS=$((LMISS+1)); }
    done; done; done
  done
  echo "--- ${LEVEL} missing: ${LMISS} ---"
  TOTAL_MISS=$((TOTAL_MISS+LMISS))
done
echo "Total main missing: ${TOTAL_MISS}"

echo ""
echo "=== MISSING RICCATI ==="
RMISS=0
for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
  [ ! -f "results/phase2/runs/${RUN}_riccati_ms/level_L1/H_0p5/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json" ] && { echo "s=${S} N=${N} a=${A}"; RMISS=$((RMISS+1)); }
done; done; done
echo "Riccati missing: ${RMISS}"

echo ""
echo "=== MISSING ROBUSTNESS ==="
ROBMISS=0
for LBL in low_kappa high_sigma; do for H in 0.25 0.5; do
  HD="H_$(echo $H | sed 's/\./p/')"
  for S in 0 1 2; do for N in 2 4; do
    [ ! -f "results/phase2/runs/${RUN}_robust_${LBL}/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_adnn/summary.json" ] && { echo "${LBL} H=${H} s=${S} N=${N}"; ROBMISS=$((ROBMISS+1)); }
  done; done
done; done
echo "Robustness missing: ${ROBMISS}"

echo ""
echo "=== FACTORIAL EXPERIMENT ==="
# Discover factorial run IDs (timestamp-prefixed)
FACT_A_DIR=$(find results/phase2/runs -maxdepth 1 -name '*_factorial_A' -type d 2>/dev/null | head -1)
FACT_B_DIR=$(find results/phase2/runs -maxdepth 1 -name '*_factorial_B' -type d 2>/dev/null | head -1)

if [ -z "${FACT_A_DIR}" ] && [ -z "${FACT_B_DIR}" ]; then
  echo "No factorial directories found."
else
  # Grid: L1/L2 x H=0.125/0.25 x N=2 x alin/adnn x seeds 0-4 = 40 per config
  for CFG_LBL in A B; do
    if [ "$CFG_LBL" = "A" ]; then FDIR="$FACT_A_DIR"; else FDIR="$FACT_B_DIR"; fi
    if [ -z "$FDIR" ]; then echo "Factorial ${CFG_LBL}: directory not found"; continue; fi
    FRUN=$(basename "$FDIR")
    FCOUNT=$(find "$FDIR" -name summary.json 2>/dev/null | wc -l)
    echo "Factorial ${CFG_LBL} (${FRUN}): ${FCOUNT}/40"
    FMISS=0
    for LEVEL in L1 L2; do
      if [ "$LEVEL" = "L1" ]; then INT=exact; else INT=milstein; fi
      for H in 0.125 0.25; do
        HD="H_$(echo $H | sed 's/\./p/')"
        for S in 0 1 2 3 4; do for A in alin adnn; do
          [ ! -f "${FDIR}/level_${LEVEL}/${HD}/seed_${S}/integrator_${INT}/N_2/arch_${A}/summary.json" ] && { echo "  ${CFG_LBL} ${LEVEL} H=${H} s=${S} a=${A}"; FMISS=$((FMISS+1)); }
        done; done
      done
    done
    echo "Factorial ${CFG_LBL} missing: ${FMISS}"
  done
fi

echo ""
echo "=== STALE TAR FILES IN results/ ==="
ls -lh results/*.tar.gz 2>/dev/null || echo "  (none)"
