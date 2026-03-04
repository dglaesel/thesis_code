#!/bin/bash
# Resubmit all missing/stale alin training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_alin.sh RUN_ID
#
# - Scans all 100 alin combos (5H × 4N × 5seed)
# - Skips combos with summary.json showing 1500 epochs
# - Submits remaining as SLURM array: 1 seed per task, max 15 concurrent
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_alin.sh RUN_ID

set -euo pipefail

RUN_ID=${1:?Usage: resubmit_alin.sh RUN_ID}
DRY=${DRY:-0}

# Ensure we're in the project root
if [ ! -d "results/phase2" ]; then
  echo "ERROR: run this script from the project root (results/phase2 not found)"
  exit 1
fi

PROJECT_ROOT="$(pwd)"
BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"
TASKLIST="${PROJECT_ROOT}/results/slurm/alin_tasklist_${RUN_ID}.txt"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"
EXPECTED_EPOCHS=1500

h_dir() { echo "H_$(echo "$1" | sed 's/\./p/')"; }

mkdir -p results/slurm
> "$TASKLIST"

TOTAL=0; SKIP=0; STALE=0; EMPTY=0

echo "============================================"
echo " Alin resubmit scan — RUN_ID: ${RUN_ID}"
echo "============================================"
echo ""

# Also print timing of existing OK results so we know what to expect
echo "  Timing of completed alin results:"
TIMING_COUNT=0
TIMING_SUM=0

for H in ${H_LIST}; do
  HD=$(h_dir "$H")
  for N in ${N_LIST}; do
    for S in ${SEED_LIST}; do
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_alin"
      SUMMARY="${DIR}/summary.json"

      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
          # Print timing for this OK result
          SECS=$(python3 -c "import json; print(int(json.load(open('${SUMMARY}')).get('elapsed_seconds', 0)))" 2>/dev/null || echo "0")
          HRS=$(python3 -c "print(f'{${SECS}/3600:.1f}')" 2>/dev/null || echo "?")
          echo "    OK  H=${H} N=${N} seed=${S}  ${HRS}h (${SECS}s)"
          TIMING_COUNT=$((TIMING_COUNT+1))
          TIMING_SUM=$((TIMING_SUM+SECS))
          SKIP=$((SKIP+1))
          continue
        fi
        echo "  stale: H=${H} N=${N} seed=${S} (${EPOCHS} epochs)"
        STALE=$((STALE+1))
      else
        EMPTY=$((EMPTY+1))
      fi

      echo "${H} ${N} ${S}" >> "$TASKLIST"
      TOTAL=$((TOTAL+1))
    done
  done
done

echo ""
if [ "$TIMING_COUNT" -gt 0 ]; then
  AVG=$((TIMING_SUM / TIMING_COUNT))
  AVG_HRS=$(python3 -c "print(f'{${AVG}/3600:.1f}')" 2>/dev/null || echo "?")
  MAX_SAFE=$(python3 -c "print(f'{${AVG}*2.5/3600:.1f}')" 2>/dev/null || echo "?")
  echo "  Avg elapsed: ${AVG_HRS}h across ${TIMING_COUNT} completed seeds"
  echo "  Suggested walltime (2.5× avg): ${MAX_SAFE}h"
fi

echo ""
echo "  OK (skip):     ${SKIP}"
echo "  Stale:         ${STALE}"
echo "  Empty/missing: ${EMPTY}"
echo "  ─────────────────"
echo "  To submit:     ${TOTAL}"
echo "  Task list:     ${TASKLIST}"
echo ""

if [ "$TOTAL" -eq 0 ]; then
  echo "Nothing to submit — all alin complete."
  exit 0
fi

if [ "$DRY" = "1" ]; then
  echo "[dry-run] Would submit ${TOTAL} array tasks. Task list:"
  cat "$TASKLIST"
  exit 0
fi

LAST=$((TOTAL - 1))
JOB=$(sbatch --parsable \
  --array=0-${LAST}%15 \
  --export=ALL,RUN_ID="${RUN_ID}",TASKLIST="${TASKLIST}" \
  scripts/slurm/phase2_tier2_train_alin_array.sbatch)

echo "[submit] Array job: ${JOB}"
echo "         Tasks:     ${TOTAL} (indices 0..${LAST})"
echo "         Max concurrent: 15"
echo "         Walltime:  12:00:00 per task"
echo ""
echo "  Monitor:  squeue -u \$USER | grep ${JOB}"
echo "  Logs:     results/slurm/alin_${JOB}_*.out"
