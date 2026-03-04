#!/bin/bash
# Diagnose Tier 2 training health: Bus errors, partial completions, per-seed status.
#
# Cross-references:
#   1. SLURM job states (sacct)
#   2. .err files for Bus errors / crashes
#   3. .out files for "done" markers
#   4. summary.json epoch counts
#
# Produces per-(ARCH, N, H) breakdown showing each seed's status.
#
# Usage:
#   bash scripts/slurm/diagnose_training.sh [RUN_ID]

set -uo pipefail

# ── Colours ───────────────────────────────────────────────────────────
if [ -t 1 ]; then
  GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[0;33m'
  CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'
else
  GREEN=''; RED=''; YELLOW=''; CYAN=''; BOLD=''; NC=''
fi

# ── RUN_ID ────────────────────────────────────────────────────────────
if [ -n "${1:-}" ]; then
  RUN="$1"
else
  RUN=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep -v '_filtK' \
    | sort -u -r | head -1)
  if [ -z "$RUN" ]; then
    echo "ERROR: No Tier 2 features found. Pass RUN_ID as argument."
    exit 1
  fi
  echo "[auto-detect] RUN_ID: ${RUN}"
fi

RUNS="results/phase2/runs"
SLURM_DIR="results/slurm"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
ARCH_LIST="alin adnn"
SEED_LIST="0 1 2 3 4"
EXPECTED_EPOCHS_ALIN=1500
EXPECTED_EPOCHS_ADNN=1560

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " Training Diagnosis — RUN_ID: ${RUN}"
echo "════════════════════════════════════════════════════════════════"

# ══════════════════════════════════════════════════════════════════════
# PART 1: SLURM Job Health (Round 4 per-H jobs)
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 1. SLURM Job Health (per-H jobs: t2-a*, t2-d*)"
echo "────────────────────────────────────────────────────────────────"
echo ""

# Collect Round 4 jobs (job names match t2-[ad]N-* pattern)
COMPLETED=0; TIMEOUT_JOBS=0; FAILED_JOBS=0; RUNNING_JOBS=0; PENDING_JOBS=0
BUS_ERRORS=0; OOM_JOBS=0

printf "  %-12s %-10s %-8s %-10s %-6s %s\n" "JobID" "Name" "State" "Elapsed" "Mem%" "Issues"
printf "  %-12s %-10s %-8s %-10s %-6s %s\n" "-----" "----" "-----" "-------" "----" "------"

# Get all tier2 per-H jobs from sacct (Round 4 naming: t2-[ad]N-H)
while IFS='|' read -r JOBID NAME STATE ELAPSED EXIT MEM_USED MEM_REQ; do
  # Skip header or empty
  [ -z "$JOBID" ] && continue
  [[ "$JOBID" == *"."* ]] && continue  # skip substeps
  [[ "$NAME" =~ ^t2-[ad][0-9]-[0-9] ]] || continue  # only per-H jobs

  # Memory efficiency
  MEM_PCT="?"
  if [ -n "$MEM_USED" ] && [ -n "$MEM_REQ" ] && [ "$MEM_REQ" != "0" ]; then
    # Parse memory values (in KB from sacct)
    MU=$(echo "$MEM_USED" | sed 's/[KMG]$//')
    MR=$(echo "$MEM_REQ" | sed 's/[KMG]$//')
    MU_UNIT=$(echo "$MEM_USED" | grep -o '[KMG]$' || echo "K")
    MR_UNIT=$(echo "$MEM_REQ" | grep -o '[KMG]$' || echo "K")
    # Normalise to MB
    case "$MU_UNIT" in K) MU_MB=$((MU / 1024));; M) MU_MB=$MU;; G) MU_MB=$((MU * 1024));; *) MU_MB=0;; esac
    case "$MR_UNIT" in K) MR_MB=$((MR / 1024));; M) MR_MB=$MR;; G) MR_MB=$((MR * 1024));; *) MR_MB=0;; esac
    if [ "$MR_MB" -gt 0 ] 2>/dev/null; then
      MEM_PCT="$((MU_MB * 100 / MR_MB))%"
    fi
  fi

  # Check for Bus errors in .err file
  ISSUES=""
  ERR_FILE=$(ls ${SLURM_DIR}/tier2_train_${JOBID}.err 2>/dev/null | head -1)
  if [ -n "$ERR_FILE" ] && [ -f "$ERR_FILE" ]; then
    N_BUS=$(grep -c "Bus error" "$ERR_FILE" 2>/dev/null || echo 0)
    N_OOM=$(grep -c "Out of memory\|Cannot allocate\|oom-kill\|Killed" "$ERR_FILE" 2>/dev/null || echo 0)
    N_OTHER=$(grep -c "Error\|Traceback\|Exception" "$ERR_FILE" 2>/dev/null || echo 0)
    if [ "$N_BUS" -gt 0 ]; then
      ISSUES="${ISSUES}Bus×${N_BUS} "
      BUS_ERRORS=$((BUS_ERRORS + N_BUS))
    fi
    if [ "$N_OOM" -gt 0 ]; then
      ISSUES="${ISSUES}OOM×${N_OOM} "
      OOM_JOBS=$((OOM_JOBS + 1))
    fi
    if [ "$N_BUS" -eq 0 ] && [ "$N_OOM" -eq 0 ] && [ "$N_OTHER" -gt 0 ]; then
      ISSUES="${ISSUES}err×${N_OTHER} "
    fi
  fi

  case "$STATE" in
    COMPLETED)  COMPLETED=$((COMPLETED + 1));;
    TIMEOUT)    TIMEOUT_JOBS=$((TIMEOUT_JOBS + 1)); ISSUES="${ISSUES}TIMEOUT ";;
    FAILED)     FAILED_JOBS=$((FAILED_JOBS + 1)); ISSUES="${ISSUES}FAILED ";;
    RUNNING)    RUNNING_JOBS=$((RUNNING_JOBS + 1));;
    PENDING)    PENDING_JOBS=$((PENDING_JOBS + 1));;
  esac

  if [ -n "$ISSUES" ]; then
    printf "  %-12s %-10s %-8s %-10s %-6s ${RED}%s${NC}\n" "$JOBID" "$NAME" "$STATE" "$ELAPSED" "$MEM_PCT" "$ISSUES"
  else
    printf "  %-12s %-10s %-8s %-10s %-6s ${GREEN}ok${NC}\n" "$JOBID" "$NAME" "$STATE" "$ELAPSED" "$MEM_PCT"
  fi

done < <(sacct -u "$USER" --starttime=2026-03-01 -n --parsable2 \
  --format=JobID,JobName%20,State%20,Elapsed,ExitCode,MaxRSS,ReqMem 2>/dev/null)

echo ""
echo "  Summary: ${COMPLETED} completed, ${TIMEOUT_JOBS} timeout, ${FAILED_JOBS} failed, ${RUNNING_JOBS} running, ${PENDING_JOBS} pending"
echo "  Bus errors: ${BUS_ERRORS} total across all jobs"

# ══════════════════════════════════════════════════════════════════════
# PART 2: Per-Seed Training Results
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 2. Per-Seed Results (epoch-validated)"
echo "────────────────────────────────────────────────────────────────"
echo ""

TOTAL_OK=0; TOTAL_STALE=0; TOTAL_MISSING=0; TOTAL_PARTIAL=0

for A in $ARCH_LIST; do
  if [ "$A" = "adnn" ]; then EXP_E=$EXPECTED_EPOCHS_ADNN; else EXP_E=$EXPECTED_EPOCHS_ALIN; fi

  echo "  ${BOLD}── ${A} (expected ${EXP_E} epochs) ──${NC}"
  echo ""
  printf "  %-3s %-7s " "N" "H"
  for S in $SEED_LIST; do printf "%-8s " "seed=$S"; done
  printf "%-6s\n" "Total"
  printf "  %-3s %-7s " "---" "-----"
  for S in $SEED_LIST; do printf "%-8s " "------"; done
  printf "%-6s\n" "-----"

  for N in $N_LIST; do
    for H in $H_LIST; do
      HD="H_$(echo $H | sed 's/\./p/')"
      ROW_OK=0
      ROW_STATUS=""

      for S in $SEED_LIST; do
        F="${RUNS}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json"
        if [ -f "$F" ]; then
          EP=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
          if [ "${EP}" = "${EXP_E}" ]; then
            ROW_STATUS="${ROW_STATUS}$(printf "${GREEN}%-8s${NC}" "✓${EP}")"
            ROW_OK=$((ROW_OK + 1))
            TOTAL_OK=$((TOTAL_OK + 1))
          else
            ROW_STATUS="${ROW_STATUS}$(printf "${YELLOW}%-8s${NC}" "?${EP}")"
            TOTAL_STALE=$((TOTAL_STALE + 1))
          fi
        else
          # Check if there's a partial checkpoint (model exists but no summary)
          CKPT="${RUNS}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/checkpoint.pt"
          if [ -f "$CKPT" ]; then
            ROW_STATUS="${ROW_STATUS}$(printf "${CYAN}%-8s${NC}" "partial")"
            TOTAL_PARTIAL=$((TOTAL_PARTIAL + 1))
          else
            ROW_STATUS="${ROW_STATUS}$(printf "${RED}%-8s${NC}" "✗")"
            TOTAL_MISSING=$((TOTAL_MISSING + 1))
          fi
        fi
      done

      printf "  %-3s %-7s %b %-6s\n" "$N" "$H" "$ROW_STATUS" "${ROW_OK}/5"
    done
  done
  echo ""
done

echo "  ─────────────────────────────────"
echo "  Valid:    ${TOTAL_OK}/200"
echo "  Stale:   ${TOTAL_STALE} (wrong epoch count)"
echo "  Partial: ${TOTAL_PARTIAL} (checkpoint but no summary)"
echo "  Missing: ${TOTAL_MISSING} (no output at all)"

# ══════════════════════════════════════════════════════════════════════
# PART 3: Bus Error Analysis
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 3. Bus Error / Crash Details"
echo "────────────────────────────────────────────────────────────────"
echo ""

BUS_FOUND=0
for ERR_FILE in ${SLURM_DIR}/tier2_train_*.err; do
  [ -f "$ERR_FILE" ] || continue
  N_BUS=$(grep -c "Bus error" "$ERR_FILE" 2>/dev/null || echo 0)
  if [ "$N_BUS" -gt 0 ]; then
    JOBID=$(echo "$ERR_FILE" | grep -o '[0-9]\+' | tail -1)
    # Get job name and memory from sacct
    JOB_INFO=$(sacct -j "$JOBID" -n --parsable2 --format=JobName%20,State%20,MaxRSS,ReqMem 2>/dev/null | head -1)
    JOB_NAME=$(echo "$JOB_INFO" | cut -d'|' -f1)
    JOB_STATE=$(echo "$JOB_INFO" | cut -d'|' -f2)
    JOB_MEM=$(echo "$JOB_INFO" | cut -d'|' -f4)
    echo "  Job ${JOBID} (${JOB_NAME}, ${JOB_STATE}, req=${JOB_MEM}): ${N_BUS} Bus error(s)"
    # Show which seeds crashed
    grep "Bus error" "$ERR_FILE" | while read -r LINE; do
      echo "    ${LINE}"
    done
    BUS_FOUND=$((BUS_FOUND + 1))
  fi
done

if [ "$BUS_FOUND" -eq 0 ]; then
  echo "  No Bus errors found in SLURM .err files."
fi

# ══════════════════════════════════════════════════════════════════════
# PART 4: Per-Arch Timing Analysis
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 4. Per-Seed Training Time (from completed summary.json)"
echo "────────────────────────────────────────────────────────────────"
echo ""

printf "  %-6s %-3s %-7s %-8s %-10s %-10s %-10s\n" "Arch" "N" "H" "Seed" "Epochs" "Elapsed(s)" "Hours"
printf "  %-6s %-3s %-7s %-8s %-10s %-10s %-10s\n" "----" "---" "-----" "----" "------" "----------" "-----"

for A in $ARCH_LIST; do
  for N in $N_LIST; do
    for H in $H_LIST; do
      HD="H_$(echo $H | sed 's/\./p/')"
      for S in $SEED_LIST; do
        F="${RUNS}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json"
        if [ -f "$F" ]; then
          INFO=$(python3 -c "
import json
d = json.load(open('${F}'))
ep = d.get('total_epochs', '?')
el = d.get('elapsed_seconds', d.get('elapsed', '?'))
if isinstance(el, (int, float)):
    hrs = f'{el/3600:.1f}'
else:
    hrs = '?'
print(f'{ep}|{el}|{hrs}')
" 2>/dev/null || echo "?|?|?")
          EP=$(echo "$INFO" | cut -d'|' -f1)
          EL=$(echo "$INFO" | cut -d'|' -f2)
          HRS=$(echo "$INFO" | cut -d'|' -f3)
          printf "  %-6s %-3s %-7s %-8s %-10s %-10s %-10s\n" "$A" "$N" "$H" "$S" "$EP" "$EL" "${HRS}h"
        fi
      done
    done
  done
done

# ══════════════════════════════════════════════════════════════════════
# PART 5: Time-per-arch summary (average from completed)
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 5. Average Training Time per (Arch, N)"
echo "────────────────────────────────────────────────────────────────"
echo ""

printf "  %-6s %-3s %-8s %-12s %-12s %-12s\n" "Arch" "N" "Count" "Avg(h)" "Min(h)" "Max(h)"
printf "  %-6s %-3s %-8s %-12s %-12s %-12s\n" "----" "---" "-----" "------" "------" "------"

for A in $ARCH_LIST; do
  if [ "$A" = "adnn" ]; then EXP_E=$EXPECTED_EPOCHS_ADNN; else EXP_E=$EXPECTED_EPOCHS_ALIN; fi
  for N in $N_LIST; do
    python3 -c "
import json, os, sys
arch, n_val, runs, run_id, exp_ep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
times = []
for H in ['0.125','0.25','0.375','0.5','0.75']:
    HD = 'H_' + H.replace('.','p')
    for S in range(5):
        f = f'{runs}/{run_id}/tier_T2/level_L1/{HD}/seed_{S}/integrator_exact/N_{n_val}/arch_{arch}/summary.json'
        if os.path.isfile(f):
            d = json.load(open(f))
            el = d.get('elapsed_seconds', d.get('elapsed'))
            ep = d.get('total_epochs')
            if isinstance(el, (int,float)) and ep == exp_ep:
                times.append(el / 3600)
if times:
    print(f'  {arch:<6s} {n_val:<3s} {len(times):<8d} {sum(times)/len(times):<12.1f} {min(times):<12.1f} {max(times):<12.1f}')
else:
    print(f'  {arch:<6s} {n_val:<3s} {\"0\":<8s} {\"\u2014\":<12s} {\"\u2014\":<12s} {\"\u2014\":<12s}')
" "$A" "$N" "$RUNS" "$RUN" "$EXP_E" 2>/dev/null
  done
done

# ══════════════════════════════════════════════════════════════════════
# PART 6: Filtration Training Health
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 6. Filtration Training Health"
echo "────────────────────────────────────────────────────────────────"
echo ""

for K in 500 1000 1500; do
  FILT_RUN="${RUN}_filtK${K}"
  echo "  --- K=${K} (${FILT_RUN}) ---"
  for VARIANT in standard oracle; do
    V_TAG=$([ "$VARIANT" = "oracle" ] && echo "oracle" || echo "std")
    for S in 0 1 2 3 4; do
      F="${RUNS}/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact/N_4/arch_adnn/summary.json"
      [ "$VARIANT" = "oracle" ] && F="${RUNS}/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_${S}/integrator_exact/N_4/arch_adnn_oracle/summary.json"
      if [ -f "$F" ]; then
        EP=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        printf "    K=%s seed=%s %-8s epochs=%s\n" "$K" "$S" "$VARIANT" "$EP"
      fi
    done
  done
done

# Check filtration .err files for issues
echo ""
echo "  Filtration job errors:"
for ERR_FILE in ${SLURM_DIR}/*filt*.err; do
  [ -f "$ERR_FILE" ] || continue
  LINES=$(wc -l < "$ERR_FILE")
  if [ "$LINES" -gt 0 ]; then
    JOBID=$(echo "$ERR_FILE" | grep -o '[0-9]\+' | tail -1)
    JOB_STATE=$(sacct -j "$JOBID" -n --parsable2 --format=State%20 2>/dev/null | head -1)
    echo "    ${ERR_FILE##*/} (${JOB_STATE}): ${LINES} error lines"
    tail -3 "$ERR_FILE" 2>/dev/null | sed 's/^/      /'
  fi
done

# ══════════════════════════════════════════════════════════════════════
# PART 7: Recommendations
# ══════════════════════════════════════════════════════════════════════
echo ""
echo "────────────────────────────────────────────────────────────────"
echo " 7. Resubmission Recommendations"
echo "────────────────────────────────────────────────────────────────"
echo ""

# Count what needs resubmission per arch
for A in $ARCH_LIST; do
  if [ "$A" = "adnn" ]; then EXP_E=$EXPECTED_EPOCHS_ADNN; else EXP_E=$EXPECTED_EPOCHS_ALIN; fi
  NEED=0
  for N in $N_LIST; do
    for H in $H_LIST; do
      HD="H_$(echo $H | sed 's/\./p/')"
      for S in $SEED_LIST; do
        F="${RUNS}/${RUN}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${A}/summary.json"
        if [ -f "$F" ]; then
          EP=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
          [ "${EP}" != "${EXP_E}" ] && NEED=$((NEED + 1))
        else
          NEED=$((NEED + 1))
        fi
      done
    done
  done
  echo "  ${A}: ${NEED}/100 seeds need resubmission"
done

echo ""
echo "  Notes:"
if [ "$BUS_ERRORS" -gt 0 ]; then
  echo "  - ${BUS_ERRORS} Bus errors detected → likely OOM. Increase memory allocation."
fi
echo "  - Use 'bash scripts/slurm/resubmit_round4.sh ${RUN}' to resubmit missing seeds."
echo "  - resubmit_round4.sh auto-skips completed seeds (epoch-validated)."
echo ""
echo "════════════════════════════════════════════════════════════════"
