#!/bin/bash
# Resubmit all missing adnn training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_adnn.sh RUN_ID
#
# - Scans all 100 adnn combos (5H × 4N × 5seed)
# - Skips combos with summary.json showing 1560 epochs
# - Splits into 4 array jobs by N, submitted SEQUENTIALLY:
#     N=1 starts immediately, N=2 starts after N=1 finishes, etc.
# - Max 10 concurrent tasks per array to avoid queue overload
#
# Profiled runtimes (--preload, 1500 epochs):
#   H=0.5:    N=1: 33min  N=2: 29min  N=3: 40min  N=4: 59min
#   H=0.125:  N=1: 64min  N=2: 58min  N=3: 67min  N=4: 77min
#   → worst case ~1h17. Using 16h walltime (generous margin).
#   Note: alin profiled at 13-20min but timed out at 8h for some N=3/4 combos.
#
# Profiled cgroup peaks:
#   N=1: 11.6 GB   N=2: 12.0 GB   N=3: 12.9 GB   N=4: 13.0 GB
#   → uniform 18G (1.4x margin on worst case).
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_adnn.sh RUN_ID

set -euo pipefail

RUN_ID=${1:?Usage: resubmit_adnn.sh RUN_ID}
DRY=${DRY:-0}

if [ ! -d "results/phase2" ]; then
  echo "ERROR: run this script from the project root"
  exit 1
fi

PROJECT_ROOT="$(pwd)"
BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"
EXPECTED_EPOCHS=1560

MEM="18G"
TIME="16:00:00"

h_dir() { echo "H_$(echo "$1" | sed 's/\./p/')"; }

mkdir -p results/slurm

echo "============================================"
echo " adnn resubmit scan — RUN_ID: ${RUN_ID}"
echo " mem=${MEM}  time=${TIME}  max 10 concurrent"
echo " sequential dependency: N=1 → N=2 → N=3 → N=4"
echo "============================================"
echo ""

GRAND_SKIP=0; GRAND_SUBMIT=0
PREV_JOB=""

for N in ${N_LIST}; do
  TASKLIST="${PROJECT_ROOT}/results/slurm/adnn_N${N}_tasklist.txt"
  > "$TASKLIST"

  SKIP=0; SUBMIT=0

  for H in ${H_LIST}; do
    HD=$(h_dir "$H")
    for S in ${SEED_LIST}; do
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_adnn"
      SUMMARY="${DIR}/summary.json"

      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
          SKIP=$((SKIP+1))
          continue
        fi
      fi

      echo "${H} ${S}" >> "$TASKLIST"
      SUBMIT=$((SUBMIT+1))
    done
  done

  GRAND_SKIP=$((GRAND_SKIP+SKIP))
  GRAND_SUBMIT=$((GRAND_SUBMIT+SUBMIT))

  echo "  N=${N}:  ${SKIP} OK,  ${SUBMIT} to submit"

  if [ "$SUBMIT" -eq 0 ]; then
    echo "         → nothing to submit"
    continue
  fi

  if [ "$DRY" = "1" ]; then
    continue
  fi

  LAST=$((SUBMIT - 1))

  # Build dependency flag
  DEP_FLAG=""
  if [ -n "$PREV_JOB" ]; then
    DEP_FLAG="--dependency=afterany:${PREV_JOB}"
  fi

  JOB=$(sbatch --parsable \
    --array=0-${LAST}%10 \
    --time="${TIME}" \
    --mem="${MEM}" \
    ${DEP_FLAG} \
    --export=ALL,RUN_ID="${RUN_ID}",N="${N}",TASKLIST="${TASKLIST}" \
    scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch)

  PREV_JOB="$JOB"

  if [ -n "$DEP_FLAG" ]; then
    echo "         → job ${JOB}  (${SUBMIT} tasks, depends on previous)"
  else
    echo "         → job ${JOB}  (${SUBMIT} tasks, starts immediately)"
  fi
done

echo ""
echo "  ─────────────────"
echo "  Total OK (skip):  ${GRAND_SKIP}"
echo "  Total to submit:  ${GRAND_SUBMIT}"
echo "  Resources:        ${MEM}, ${TIME} per task"
echo "  Throttle:         max 10 concurrent per N"
echo "  Chain:            N=1 → N=2 → N=3 → N=4"
if [ -n "$PREV_JOB" ]; then
  echo ""
  echo "  Last job ID: ${PREV_JOB}"
  echo "  Chain alin after adnn:"
  echo "    bash scripts/slurm/resubmit_alin.sh ${RUN_ID} ${PREV_JOB}"
fi

if [ "$DRY" = "1" ]; then
  echo ""
  echo "  [dry-run] No jobs submitted. Task lists written."
  for N in ${N_LIST}; do
    TL="${PROJECT_ROOT}/results/slurm/adnn_N${N}_tasklist.txt"
    CNT=$(wc -l < "$TL" 2>/dev/null || echo 0)
    if [ "$CNT" -gt 0 ]; then
      echo ""
      echo "  N=${N} tasks (${CNT}):"
      cat "$TL" | while read HH SS; do echo "    H=${HH} seed=${SS}"; done
    fi
  done
fi
