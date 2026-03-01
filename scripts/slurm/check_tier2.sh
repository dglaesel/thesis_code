#!/bin/bash
# Check Tier 2 + filtration experiment status and runtimes.
# Run from thesis-empirical directory on HPC:
#   bash scripts/slurm/check_tier2.sh [RUN_ID]
#
# If RUN_ID not provided, auto-detects from results/phase2/runs/

set -euo pipefail

# --- Detect or accept RUN_ID ---
if [ -n "${1:-}" ]; then
  RUN="$1"
else
  # Auto-detect: check runs first, then features (precompute creates features before training)
  RUN=$(find results/phase2/runs results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/[^/]*/||; s|/tier_T2||' \
    | sort -u -r | head -1)
  if [ -z "$RUN" ]; then
    echo "No Tier 2 results found. Pass RUN_ID as argument, e.g.:"
    echo "  bash scripts/slurm/check_tier2.sh 20260301_141024"
    exit 1
  fi
fi

echo "========================================================"
echo " Tier 2 Experiment Status — RUN: ${RUN}"
echo "========================================================"
echo ""

# --- Helper: extract runtime from SLURM log ---
# Looks for "elapsed=XXX.Xs" in the output logs, or falls back to SLURM accounting
slurm_runtime() {
  local pattern="$1"
  local logdir="results/slurm"
  # Find matching log files
  local logfiles
  logfiles=$(ls ${logdir}/${pattern}_*.out 2>/dev/null | sort -r)
  if [ -z "$logfiles" ]; then
    echo "no log"
    return
  fi
  for lf in $logfiles; do
    # Try to extract wall time from the last line with "completed" or elapsed
    local elapsed
    elapsed=$(grep -oP 'elapsed=\K[0-9.]+s' "$lf" 2>/dev/null | tail -1)
    if [ -n "$elapsed" ]; then
      echo "$elapsed ($(basename $lf))"
      return
    fi
    # Try SLURM-style "Job wall-clock time"
    elapsed=$(grep -oP 'Elapsed.*:\s*\K\S+' "$lf" 2>/dev/null | tail -1)
    if [ -n "$elapsed" ]; then
      echo "$elapsed ($(basename $lf))"
      return
    fi
  done
  # Fallback: show file timestamp delta
  local first_log
  first_log=$(echo "$logfiles" | head -1)
  local start_time end_time
  start_time=$(head -1 "$first_log" 2>/dev/null | grep -oP '\d{4}-\d{2}-\d{2}.\d{2}:\d{2}:\d{2}' | head -1)
  end_time=$(tail -5 "$first_log" 2>/dev/null | grep -oP '\d{4}-\d{2}-\d{2}.\d{2}:\d{2}:\d{2}' | tail -1)
  if [ -n "$start_time" ] && [ -n "$end_time" ]; then
    echo "${start_time} → ${end_time} ($(basename $first_log))"
  else
    echo "log exists ($(basename $first_log))"
  fi
}

# =====================================================================
# 1. QUICK SUMMARY COUNTS
# =====================================================================
echo "=== SUMMARY COUNTS ==="
T2_TOTAL=$(find "results/phase2/runs/${RUN}/tier_T2" -name summary.json 2>/dev/null | wc -l)
echo "Tier 2 main training: ${T2_TOTAL}/200"

for FK in 500 1000 2000; do
  FILT_COUNT=$(find "results/phase2/runs/${RUN}_filtK${FK}/tier_T2" -name summary.json 2>/dev/null | wc -l)
  echo "Filtration K=${FK}:     ${FILT_COUNT}/10"
done
echo ""

# =====================================================================
# 2. PRECOMPUTE FEATURES CHECK
# =====================================================================
echo "=== PRECOMPUTE FEATURES ==="
OK=0; MISS=0
for H in 0.125 0.25 0.375 0.5 0.75; do
  HD="H_$(echo $H | sed 's/\./p/')"
  for S in 0 1 2 3 4; do
    D="results/phase2/features/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact"
    if [ -f "${D}/windows_meta.json" ] && [ -f "${D}/pool_V_fp32.npy" ]; then
      OK=$((OK+1))
    else
      MISS=$((MISS+1))
      echo "  MISSING: H=${H} seed=${S}"
    fi
  done
done
echo "Precompute: ${OK}/25 ok, ${MISS} missing"
echo ""

# =====================================================================
# 3. MAIN TRAINING — by arch/N split
# =====================================================================
echo "=== MAIN TRAINING (200 = 5H × 4N × 2arch × 5seeds) ==="
TOTAL_MISS=0

for A in alin adnn; do
  for N in 1 2 3 4; do
    OK=0; LMISS=0
    for H in 0.125 0.25 0.375 0.5 0.75; do
      HD="H_$(echo $H | sed 's/\./p/')"
      for S in 0 1 2 3 4; do
        F="results/phase2/runs/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json"
        if [ -f "$F" ]; then
          OK=$((OK+1))
        else
          LMISS=$((LMISS+1))
          echo "  MISSING: ${A} N=${N} H=${H} seed=${S}"
        fi
      done
    done
    TOTAL_MISS=$((TOTAL_MISS+LMISS))
    STATUS="ok"
    [ $LMISS -gt 0 ] && STATUS="${LMISS} MISSING"
    printf "  %-8s N=%-2s: %2d/25 complete  [%s]\n" "$A" "$N" "$OK" "$STATUS"
  done
done
echo "---"
echo "Total main missing: ${TOTAL_MISS}/200"
echo ""

# =====================================================================
# 4. FILTRATION EQUALITY (K=500, 1000, 2000)
# =====================================================================
echo "=== FILTRATION EQUALITY (N=4, adnn, H=0.25) ==="
FILT_TOTAL_MISS=0

for FK in 500 1000 2000; do
  FRUN="${RUN}_filtK${FK}"
  echo "--- K=${FK} ---"

  # Precompute check (standard + oracle)
  POK=0; PMISS=0
  for S in 0 1 2 3 4; do
    for VARIANT in "" "_oracle"; do
      PD="results/phase2/features/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact${VARIANT}"
      if [ -f "${PD}/windows_meta.json" ]; then
        POK=$((POK+1))
      else
        PMISS=$((PMISS+1))
        echo "  MISSING precompute: K=${FK} seed=${S} ${VARIANT:-standard}"
      fi
    done
  done
  echo "  Precompute: ${POK}/10 ok, ${PMISS} missing"

  # Training check (standard + oracle)
  TOK=0; TMISS=0
  for S in 0 1 2 3 4; do
    for OSUFFIX in "" "_oracle"; do
      TF="results/phase2/runs/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact/N_4/arch_adnn${OSUFFIX}/summary.json"
      if [ -f "$TF" ]; then
        TOK=$((TOK+1))
      else
        TMISS=$((TMISS+1))
        echo "  MISSING train: K=${FK} seed=${S} ${OSUFFIX:-standard}"
      fi
    done
  done
  echo "  Training:   ${TOK}/10 ok, ${TMISS} missing"
  FILT_TOTAL_MISS=$((FILT_TOTAL_MISS+PMISS+TMISS))
done
echo "---"
echo "Filtration total missing: ${FILT_TOTAL_MISS}"
echo ""

# =====================================================================
# 5. SLURM JOB RUNTIMES
# =====================================================================
echo "=== SLURM JOB RUNTIMES ==="

# Try sacct first (most reliable)
if command -v sacct &>/dev/null; then
  echo "(from sacct — showing Tier 2 jobs)"
  sacct --format=JobID,JobName%20,State,Elapsed,MaxRSS,ExitCode \
    --name=p2-t2-pre,t2-alin,t2-dnn12,t2-dnn3,t2-dnn4,p2-filt \
    --starttime=$(date -d '-7 days' +%Y-%m-%d 2>/dev/null || date -v-7d +%Y-%m-%d 2>/dev/null || echo '2026-01-01') \
    2>/dev/null || echo "  sacct not available or no matching jobs"
  echo ""
fi

# Also check SLURM log files directly
echo "(from log files in results/slurm/)"
printf "  %-30s %s\n" "Job" "Runtime"
printf "  %-30s %s\n" "---" "-------"
printf "  %-30s %s\n" "Precompute"            "$(slurm_runtime tier2_precompute)"
printf "  %-30s %s\n" "Train alin"            "$(slurm_runtime tier2_train_alin)"
printf "  %-30s %s\n" "Train dnn N≤2"         "$(slurm_runtime tier2_train_dnn_n12)"
printf "  %-30s %s\n" "Train dnn N=3"         "$(slurm_runtime tier2_train_dnn_n3)"
printf "  %-30s %s\n" "Train dnn N=4"         "$(slurm_runtime tier2_train_dnn_n4)"
printf "  %-30s %s\n" "Filtration K=500"      "$(slurm_runtime filtration)"
printf "  %-30s %s\n" "Filtration K=1000"     "$(slurm_runtime filtration)"
printf "  %-30s %s\n" "Filtration K=2000"     "$(slurm_runtime filtration)"
echo ""

# =====================================================================
# 6. LONGEST INDIVIDUAL TASKS (top 5 by epoch time)
# =====================================================================
echo "=== SLOWEST TRAINING RUNS (by total_epochs wall time) ==="
# Parse summary.json for elapsed time
find "results/phase2/runs/${RUN}/tier_T2" -name summary.json 2>/dev/null \
  | while read -r f; do
    elapsed=$(python3 -c "import json; d=json.load(open('$f')); print(f\"{d.get('elapsed_seconds',0):.0f}s {d.get('arch','?')} N={d.get('N','?')} H={d.get('H','?')} seed={d.get('seed','?')} epochs={d.get('total_epochs','?')}\")" 2>/dev/null)
    [ -n "$elapsed" ] && echo "$elapsed"
  done \
  | sort -t's' -k1 -rn | head -5
echo ""

# =====================================================================
# 7. GRAND TOTAL
# =====================================================================
GRAND_MISS=$((TOTAL_MISS + FILT_TOTAL_MISS + MISS))
if [ $GRAND_MISS -eq 0 ]; then
  echo "========================================="
  echo " ALL COMPLETE — 0 missing"
  echo "========================================="
else
  echo "========================================="
  echo " ${GRAND_MISS} total missing"
  echo "========================================="
fi
