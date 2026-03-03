#!/bin/bash
# Comprehensive Tier 2 status check: main training, filtration, h-estimator, historical.
#
# Checks every expected output file across all submitted tier2 jobs.
# Produces a single summary with per-section counts and a final tally.
#
# Usage (from project root on HPC):
#   bash scripts/slurm/check_tier2_all.sh [RUN_ID]
#
# If RUN_ID is not given, auto-detects from results/phase2/features/.

set -uo pipefail

# ── Colours (only if stdout is a terminal) ──────────────────────────
if [ -t 1 ]; then
  GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[0;33m'; BOLD='\033[1m'; NC='\033[0m'
else
  GREEN=''; RED=''; YELLOW=''; BOLD=''; NC=''
fi

ok()   { printf "${GREEN}✓${NC}"; }
fail() { printf "${RED}✗${NC}"; }
warn() { printf "${YELLOW}?${NC}"; }

# ── Detect or accept RUN_ID ─────────────────────────────────────────
if [ -n "${1:-}" ]; then
  RUN="$1"
else
  RUN=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep -v '_filtK' \
    | sort -u -r | head -1)
  if [ -z "$RUN" ]; then
    echo "ERROR: No Tier 2 features found. Pass RUN_ID as argument."
    echo "  bash scripts/slurm/check_tier2_all.sh 20260301_141024"
    exit 1
  fi
  echo "[auto-detect] RUN_ID: ${RUN}"
fi

FEAT="results/phase2/features"
RUNS="results/phase2/runs"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
ARCH_LIST="alin adnn"
SEED_LIST="0 1 2 3 4"
K_LIST="500 1000 1500"
EXPECTED_EPOCHS_ALIN=1500          # alin: no warm restarts
EXPECTED_EPOCHS_ADNN=1560          # adnn: 1500 + (3-1)*30 audition epochs

# Counters
GRAND_OK=0
GRAND_MISS=0
GRAND_STALE=0

section_header() {
  echo ""
  echo -e "${BOLD}════════════════════════════════════════════════════════${NC}"
  echo -e "${BOLD} $1${NC}"
  echo -e "${BOLD}════════════════════════════════════════════════════════${NC}"
}

# ── Helper: H value to directory name (0.125 → H_0p125) ─────────────
h_dir() { echo "H_$(echo $1 | sed 's/\./p/')"; }

# ── Expected precompute files (Tier 2 with windows) ─────────────────
PRECOMPUTE_FILES=(
  "pool_Z_fp32.npy"
  "pool_V_fp32.npy"
  "train_idx.npy"
  "test_idx.npy"
  "pool_logsig_N4_fp32.npy"
  "norm_stats_prefix_N4.npz"
  "pool_logsig_N4_w5_fp32.npy"
  "pool_logsig_N4_w20_fp32.npy"
  "pool_logsig_N4_w50_fp32.npy"
  "norm_stats_w5_N4.npz"
  "norm_stats_w20_N4.npz"
  "norm_stats_w50_N4.npz"
  "windows_meta.json"
)

check_feature_dir() {
  local DIR="$1"
  if [ ! -d "${DIR}" ]; then
    echo "missing_dir"
    return
  fi
  for F in "${PRECOMPUTE_FILES[@]}"; do
    if [ ! -s "${DIR}/${F}" ]; then
      echo "missing:${F}"
      return
    fi
  done
  echo "ok"
}

# =====================================================================
#  1. TIER 2 PRECOMPUTE (25 = 5H × 5seeds)
# =====================================================================
section_header "1. Tier 2 Precompute (25 tasks)"

SEC_OK=0; SEC_MISS=0
MISS_LIST=()

for H in ${H_LIST}; do
  HD=$(h_dir $H)
  for S in ${SEED_LIST}; do
    D="${FEAT}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact"
    STATUS=$(check_feature_dir "${D}")
    if [ "${STATUS}" = "ok" ]; then
      SEC_OK=$((SEC_OK+1))
    else
      SEC_MISS=$((SEC_MISS+1))
      MISS_LIST+=("  H=${H} seed=${S}  (${STATUS})")
    fi
  done
done

GRAND_OK=$((GRAND_OK+SEC_OK)); GRAND_MISS=$((GRAND_MISS+SEC_MISS))
echo "  Result: ${SEC_OK}/25 complete"
for item in "${MISS_LIST[@]+"${MISS_LIST[@]}"}"; do [ -n "$item" ] && echo -e "  $(fail) ${item}"; done

# =====================================================================
#  2. TIER 2 MAIN TRAINING (200 = 5H × 4N × 2arch × 5seeds)
# =====================================================================
section_header "2. Tier 2 Main Training (200 tasks)"

SEC_OK=0; SEC_MISS=0; SEC_STALE=0
MISS_LIST=()
STALE_LIST=()

echo ""
printf "  %-8s  " ""
for N in ${N_LIST}; do printf "N=%-5s" "$N"; done
echo ""

for A in ${ARCH_LIST}; do
  printf "  %-8s  " "$A"
  for N in ${N_LIST}; do
    COUNT=0
    for H in ${H_LIST}; do
      HD=$(h_dir $H)
      for S in ${SEED_LIST}; do
        F="${RUNS}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json"
        if [ -f "$F" ]; then
          EPOCHS=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
          if [ "${A}" = "adnn" ]; then EXP_E=${EXPECTED_EPOCHS_ADNN}; else EXP_E=${EXPECTED_EPOCHS_ALIN}; fi
          if [ "${EPOCHS}" = "${EXP_E}" ]; then
            COUNT=$((COUNT+1))
            SEC_OK=$((SEC_OK+1))
          else
            SEC_STALE=$((SEC_STALE+1))
            STALE_LIST+=("  ${A} N=${N} H=${H} seed=${S}  (epochs=${EPOCHS}, expected=${EXP_E})")
          fi
        else
          SEC_MISS=$((SEC_MISS+1))
          MISS_LIST+=("  ${A} N=${N} H=${H} seed=${S}")
        fi
      done
    done
    if [ $COUNT -eq 25 ]; then
      printf "${GREEN}25/25${NC} "
    else
      printf "${RED}%2d/25${NC} " "$COUNT"
    fi
  done
  echo ""
done

GRAND_OK=$((GRAND_OK+SEC_OK)); GRAND_MISS=$((GRAND_MISS+SEC_MISS)); GRAND_STALE=$((GRAND_STALE+SEC_STALE))
echo ""
echo "  Result: ${SEC_OK}/200 complete (alin=${EXPECTED_EPOCHS_ALIN}, adnn=${EXPECTED_EPOCHS_ADNN} epochs)"
if [ ${SEC_STALE} -gt 0 ]; then
  echo -e "  ${YELLOW}Stale: ${SEC_STALE} results with wrong epoch count (prior round?)${NC}"
  for item in "${STALE_LIST[@]}"; do echo -e "  $(warn) ${item}"; done
fi
if [ ${#MISS_LIST[@]} -gt 0 ] && [ ${#MISS_LIST[@]} -le 20 ]; then
  for item in "${MISS_LIST[@]}"; do echo -e "  $(fail) ${item}"; done
elif [ ${#MISS_LIST[@]} -gt 20 ]; then
  echo "  (${#MISS_LIST[@]} missing — showing first 10)"
  for item in "${MISS_LIST[@]:0:10}"; do echo -e "  $(fail) ${item}"; done
fi

# =====================================================================
#  3. FILTRATION (3K × 5seeds × 2variants = 30 precompute + 30 train)
# =====================================================================
section_header "3. Filtration (K=500,1000,1500 — H=0.25, N=4, adnn)"

FILT_PRE_OK=0; FILT_PRE_MISS=0
FILT_TRN_OK=0; FILT_TRN_MISS=0; FILT_TRN_STALE=0
FILT_MISS_PRE=()
FILT_MISS_TRN=()
FILT_STALE_TRN=()

for K in ${K_LIST}; do
  FRUN="${RUN}_filtK${K}"
  echo ""
  echo "  --- K=${K} (${FRUN}) ---"

  STD_PRE=0; ORA_PRE=0; STD_TRN=0; ORA_TRN=0

  for S in ${SEED_LIST}; do
    # Standard precompute
    D="${FEAT}/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact"
    STATUS=$(check_feature_dir "${D}")
    if [ "${STATUS}" = "ok" ]; then
      STD_PRE=$((STD_PRE+1)); FILT_PRE_OK=$((FILT_PRE_OK+1))
    else
      FILT_PRE_MISS=$((FILT_PRE_MISS+1))
      FILT_MISS_PRE+=("  K=${K} seed=${S} standard  (${STATUS})")
    fi

    # Oracle precompute
    D="${FEAT}/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact_oracle"
    STATUS=$(check_feature_dir "${D}")
    if [ "${STATUS}" = "ok" ]; then
      ORA_PRE=$((ORA_PRE+1)); FILT_PRE_OK=$((FILT_PRE_OK+1))
    else
      FILT_PRE_MISS=$((FILT_PRE_MISS+1))
      FILT_MISS_PRE+=("  K=${K} seed=${S} oracle    (${STATUS})")
    fi

    # Standard training (adnn — expected 1560 with warm restarts)
    F="${RUNS}/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact/N_4/arch_adnn/summary.json"
    if [ -f "$F" ]; then
      EPOCHS=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      if [ "${EPOCHS}" = "${EXPECTED_EPOCHS_ADNN}" ]; then
        STD_TRN=$((STD_TRN+1)); FILT_TRN_OK=$((FILT_TRN_OK+1))
      else
        FILT_TRN_STALE=$((FILT_TRN_STALE+1))
        FILT_STALE_TRN+=("  K=${K} seed=${S} standard  (epochs=${EPOCHS}, expected=${EXPECTED_EPOCHS_ADNN})")
      fi
    else
      FILT_TRN_MISS=$((FILT_TRN_MISS+1))
      FILT_MISS_TRN+=("  K=${K} seed=${S} standard")
    fi

    # Oracle training (adnn — expected 1560 with warm restarts)
    F="${RUNS}/${FRUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact/N_4/arch_adnn_oracle/summary.json"
    if [ -f "$F" ]; then
      EPOCHS=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      if [ "${EPOCHS}" = "${EXPECTED_EPOCHS_ADNN}" ]; then
        ORA_TRN=$((ORA_TRN+1)); FILT_TRN_OK=$((FILT_TRN_OK+1))
      else
        FILT_TRN_STALE=$((FILT_TRN_STALE+1))
        FILT_STALE_TRN+=("  K=${K} seed=${S} oracle    (epochs=${EPOCHS}, expected=${EXPECTED_EPOCHS_ADNN})")
      fi
    else
      FILT_TRN_MISS=$((FILT_TRN_MISS+1))
      FILT_MISS_TRN+=("  K=${K} seed=${S} oracle")
    fi
  done

  printf "  Precompute: std %d/5, oracle %d/5" "$STD_PRE" "$ORA_PRE"
  [ $((STD_PRE + ORA_PRE)) -eq 10 ] && printf "  $(ok)" || printf "  $(fail)"
  echo ""
  printf "  Training:   std %d/5, oracle %d/5" "$STD_TRN" "$ORA_TRN"
  [ $((STD_TRN + ORA_TRN)) -eq 10 ] && printf "  $(ok)" || printf "  $(fail)"
  echo ""
done

GRAND_OK=$((GRAND_OK+FILT_PRE_OK+FILT_TRN_OK))
GRAND_MISS=$((GRAND_MISS+FILT_PRE_MISS+FILT_TRN_MISS))
GRAND_STALE=$((GRAND_STALE+FILT_TRN_STALE))

echo ""
echo "  Filtration totals: precompute ${FILT_PRE_OK}/30, training ${FILT_TRN_OK}/30"

if [ ${FILT_TRN_STALE} -gt 0 ]; then
  echo -e "  ${YELLOW}Stale: ${FILT_TRN_STALE} filtration results with wrong epoch count${NC}"
  for item in "${FILT_STALE_TRN[@]}"; do echo -e "  $(warn) ${item}"; done
fi
if [ ${#FILT_MISS_PRE[@]} -gt 0 ]; then
  echo ""
  echo "  Incomplete precompute:"
  for item in "${FILT_MISS_PRE[@]}"; do echo -e "  $(fail) ${item}"; done
fi
if [ ${#FILT_MISS_TRN[@]} -gt 0 ]; then
  echo ""
  echo "  Missing training:"
  for item in "${FILT_MISS_TRN[@]}"; do echo -e "  $(fail) ${item}"; done
fi

# =====================================================================
#  4. H-ESTIMATOR (97 npz: H=0.02..0.98 step 0.01 + aggregate)
# =====================================================================
section_header "4. H-Estimator (97 workers + aggregate)"

H_EST_DIR="results/h_estimator"
H_OK=0; H_MISS=0; H_MISS_LIST=()

# Check aggregate summary
if [ -f "${H_EST_DIR}/aggregate_summary.json" ]; then
  H_OK=$((H_OK+1))
  echo "  aggregate_summary.json  $(ok)"
else
  H_MISS=$((H_MISS+1))
  H_MISS_LIST+=("  aggregate_summary.json")
  echo -e "  aggregate_summary.json  $(fail)"
fi

# Count npz files (expected: 97, one per H in 0.02..0.98 step 0.01)
EXPECTED_NPZ=97
TOTAL_NPZ=$(ls ${H_EST_DIR}/h_0p*.npz 2>/dev/null | wc -l)

# Check each expected npz: h_0p02.npz .. h_0p98.npz
NPZ_OK=0; NPZ_MISS_LIST=()
for H_INT in $(seq 2 98); do
  HPT=$(printf "h_0p%02d.npz" "$H_INT")
  if [ -f "${H_EST_DIR}/${HPT}" ]; then
    NPZ_OK=$((NPZ_OK+1))
  else
    NPZ_MISS_LIST+=("  ${HPT}")
  fi
done

if [ $NPZ_OK -eq $EXPECTED_NPZ ]; then
  echo -e "  Worker npz files: ${NPZ_OK}/${EXPECTED_NPZ}  $(ok)"
else
  echo -e "  Worker npz files: ${NPZ_OK}/${EXPECTED_NPZ}  $(fail)"
  for item in "${NPZ_MISS_LIST[@]:0:10}"; do echo -e "  $(fail) ${item}"; done
  [ ${#NPZ_MISS_LIST[@]} -gt 10 ] && echo "  ... and $((${#NPZ_MISS_LIST[@]}-10)) more"
fi

H_OK=$((H_OK+NPZ_OK))
H_MISS=$((H_MISS+(EXPECTED_NPZ-NPZ_OK)))
H_TOTAL=$((1+EXPECTED_NPZ))
GRAND_OK=$((GRAND_OK+H_OK)); GRAND_MISS=$((GRAND_MISS+H_MISS))

if [ ${#H_MISS_LIST[@]} -gt 0 ]; then
  for item in "${H_MISS_LIST[@]}"; do echo -e "  $(fail) ${item}"; done
fi

# =====================================================================
#  5. HISTORICAL PIPELINE
# =====================================================================
section_header "5. Historical Pipeline"

HIST_DIR="results/historical"
HIST_OK=0; HIST_MISS=0; HIST_MISS_LIST=()

HIST_FILES=(
  "petroleum/cointegration.json"
  "petroleum/cointegration_yearly.csv"
  "petroleum/cointegration_monthly.csv"
  "petroleum/h_comparison.csv"
  "petroleum/calibrations.json"
  "petroleum/param_grid.json"
  "cointegration_summary.json"
  "h_comparison_summary.json"
)

for F in "${HIST_FILES[@]}"; do
  if [ -f "${HIST_DIR}/${F}" ]; then
    HIST_OK=$((HIST_OK+1))
  else
    HIST_MISS=$((HIST_MISS+1))
    HIST_MISS_LIST+=("  ${F}")
  fi
done

echo "  Output files: ${HIST_OK}/${#HIST_FILES[@]}"

# Check tar archive
TAR_COUNT=$(ls ${HIST_DIR}/historical_results_*.tar.gz 2>/dev/null | wc -l)
if [ "$TAR_COUNT" -gt 0 ]; then
  TAR_FILE=$(ls -t ${HIST_DIR}/historical_results_*.tar.gz 2>/dev/null | head -1)
  TAR_SIZE=$(du -h "$TAR_FILE" 2>/dev/null | cut -f1)
  echo "  Archive: $(basename ${TAR_FILE}) (${TAR_SIZE})  $(ok)"
  HIST_OK=$((HIST_OK+1))
else
  echo "  Archive: none found  $(fail)"
  HIST_MISS=$((HIST_MISS+1))
  HIST_MISS_LIST+=("  historical_results_*.tar.gz")
fi

GRAND_OK=$((GRAND_OK+HIST_OK)); GRAND_MISS=$((GRAND_MISS+HIST_MISS))

if [ ${#HIST_MISS_LIST[@]} -gt 0 ]; then
  for item in "${HIST_MISS_LIST[@]}"; do echo -e "  $(fail) ${item}"; done
fi

# =====================================================================
#  6. SLURM JOB STATUS (if sacct available)
# =====================================================================
section_header "6. SLURM Job Status"

if command -v sacct &>/dev/null; then
  echo "  (from sacct — tier2 + filtration + historical jobs)"
  echo ""
  printf "  %-12s %-20s %-18s %-14s %s\n" "JobID" "Name" "State" "Elapsed" "ExitCode"
  printf "  %-12s %-20s %-18s %-14s %s\n" "-----" "----" "-----" "-------" "--------"

  sacct --noheader --parsable2 \
    --format=JobID,JobName%20,State%18,Elapsed,ExitCode \
    --name=p2-t2-pre,t2-alin,t2-dnn12,t2-d3,t2-d4,filt-pre,filt-trn,filt-fix,hist-pipe,h-whittle \
    --starttime=$(date -d '-7 days' +%Y-%m-%d 2>/dev/null || date -v-7d +%Y-%m-%d 2>/dev/null || echo '2026-02-23') \
    2>/dev/null \
    | grep -v '\.batch' | grep -v '\.extern' \
    | while IFS='|' read -r JID JNAME JSTATE JELAPSED JEXIT; do
      printf "  %-12s %-20s %-18s %-14s %s\n" "$JID" "$JNAME" "$JSTATE" "$JELAPSED" "$JEXIT"
    done
  echo ""
else
  echo "  sacct not available (run this on HPC login node)"
fi

# Also check for currently queued/running jobs
if command -v squeue &>/dev/null; then
  RUNNING=$(squeue -u $USER --noheader 2>/dev/null | wc -l)
  if [ "$RUNNING" -gt 0 ]; then
    echo "  Currently queued/running: ${RUNNING} jobs"
    squeue -u $USER -o "  %12i %10P %12j %3t %12M %R" --noheader 2>/dev/null
  else
    echo "  No jobs currently queued or running."
  fi
fi

# =====================================================================
#  7. DISK USAGE
# =====================================================================
section_header "7. Disk Usage"

echo "  Tier 2 features:"
if [ -d "${FEAT}/${RUN}/tier_T2" ]; then
  SIZE=$(du -sh "${FEAT}/${RUN}/tier_T2" 2>/dev/null | cut -f1)
  echo "    Main (${RUN}): ${SIZE}"
fi

for K in ${K_LIST}; do
  FRUN="${RUN}_filtK${K}"
  if [ -d "${FEAT}/${FRUN}" ]; then
    SIZE=$(du -sh "${FEAT}/${FRUN}" 2>/dev/null | cut -f1)
    echo "    Filtration K=${K}: ${SIZE}"
  fi
done

echo ""
echo "  Training runs:"
if [ -d "${RUNS}/${RUN}/tier_T2" ]; then
  SIZE=$(du -sh "${RUNS}/${RUN}/tier_T2" 2>/dev/null | cut -f1)
  echo "    Main (${RUN}): ${SIZE}"
fi
for K in ${K_LIST}; do
  FRUN="${RUN}_filtK${K}"
  if [ -d "${RUNS}/${FRUN}" ]; then
    SIZE=$(du -sh "${RUNS}/${FRUN}" 2>/dev/null | cut -f1)
    echo "    Filtration K=${K}: ${SIZE}"
  fi
done

if [ -d "${H_EST_DIR}" ]; then
  SIZE=$(du -sh "${H_EST_DIR}" 2>/dev/null | cut -f1)
  echo "    H-estimator: ${SIZE}"
fi
if [ -d "${HIST_DIR}" ]; then
  SIZE=$(du -sh "${HIST_DIR}" 2>/dev/null | cut -f1)
  echo "    Historical: ${SIZE}"
fi

# =====================================================================
#  GRAND TOTAL
# =====================================================================
section_header "GRAND TOTAL"

GRAND_TOTAL=$((GRAND_OK + GRAND_MISS))
echo ""
printf "  Precompute (main):     %3d/25\n" "$(find "${FEAT}/${RUN}/tier_T2" -name windows_meta.json 2>/dev/null | wc -l)"
printf "  Training   (main):     %3d/200  (epoch-validated)\n" "${SEC_OK}"
printf "  Filtration precompute: %3d/30\n" "${FILT_PRE_OK}"
printf "  Filtration training:   %3d/30   (epoch-validated)\n" "${FILT_TRN_OK}"
printf "  H-estimator:           %3d/%d\n" "${H_OK}" "${H_TOTAL}"
printf "  Historical:            %3d/%d\n" "${HIST_OK}" "$((HIST_OK+HIST_MISS))"
echo "  ─────────────────────────────"
printf "  Total:                 %3d/%d\n" "${GRAND_OK}" "${GRAND_TOTAL}"
if [ ${GRAND_STALE} -gt 0 ]; then
  printf "  Stale:                 %3d      (wrong epoch count)\n" "${GRAND_STALE}"
fi
echo ""

if [ $GRAND_MISS -eq 0 ] && [ $GRAND_STALE -eq 0 ]; then
  echo -e "  ${GREEN}${BOLD}ALL COMPLETE${NC}"
elif [ $GRAND_MISS -eq 0 ] && [ $GRAND_STALE -gt 0 ]; then
  echo -e "  ${YELLOW}${BOLD}${GRAND_STALE} STALE (need re-run with --force)${NC}"
else
  echo -e "  ${RED}${BOLD}${GRAND_MISS} MISSING${NC}"
  [ $GRAND_STALE -gt 0 ] && echo -e "  ${YELLOW}${BOLD}${GRAND_STALE} STALE${NC}"
fi
echo ""
