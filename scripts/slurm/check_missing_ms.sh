#!/bin/bash
# Run from thesis-empirical directory on HPC:
#   bash scripts/slurm/check_missing_ms.sh
RUN=20260224_123331

echo "=== COUNTS ==="
for L in L1 L2 L3; do
  echo "$L: $(find results/phase2/runs/${RUN}/level_${L} -name summary.json 2>/dev/null | wc -l)/200"
done
echo "Riccati: $(find results/phase2/runs/${RUN}_riccati_ms -name summary.json 2>/dev/null | wc -l)/40"
echo "Robust lk: $(find results/phase2/runs/${RUN}_robust_low_kappa -name summary.json 2>/dev/null | wc -l)/12"
echo "Robust hs: $(find results/phase2/runs/${RUN}_robust_high_sigma -name summary.json 2>/dev/null | wc -l)/12"

echo ""
echo "=== MISSING MAIN ==="
for LEVEL in L1 L2 L3; do
  if [ "$LEVEL" = "L1" ]; then INT=exact; else INT=milstein; fi
  for H in 0.125 0.25 0.375 0.5 0.75; do
    HD="H_$(echo $H | sed 's/\./p/')"
    for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
      [ ! -f "results/phase2/runs/${RUN}/level_${LEVEL}/${HD}/seed_${S}/integrator_${INT}/N_${N}/arch_${A}/summary.json" ] && echo "${LEVEL} H=${H} s=${S} N=${N} a=${A}"
    done; done; done
  done
done

echo ""
echo "=== MISSING RICCATI ==="
for S in 0 1 2 3 4; do for N in 1 2 3 4; do for A in alin adnn; do
  [ ! -f "results/phase2/runs/${RUN}_riccati_ms/level_L1/H_0p5/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json" ] && echo "s=${S} N=${N} a=${A}"
done; done; done

echo ""
echo "=== MISSING ROBUSTNESS ==="
for LBL in low_kappa high_sigma; do for H in 0.25 0.5; do
  HD="H_$(echo $H | sed 's/\./p/')"
  for S in 0 1 2; do for N in 2 4; do
    [ ! -f "results/phase2/runs/${RUN}_robust_${LBL}/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_adnn/summary.json" ] && echo "${LBL} H=${H} s=${S} N=${N}"
  done; done
done; done

echo ""
echo "=== JOB 3285637 (missed robust) ==="
tail -n 5 results/slurm/missed_robust_2402_3285637.out 2>/dev/null || echo "file not found"
