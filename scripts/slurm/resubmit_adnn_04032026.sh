#!/bin/bash
# Resubmit all missing adnn training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_adnn_04032026.sh RUN_ID
#
# - Scans all 100 adnn combos (5H × 4N × 5seed)
# - Skips combos with summary.json showing 1560 epochs
# - Splits into 4 array jobs by N (different walltime/memory per N)
# - 1 seed per task, max 10 concurrent per array
#
# Walltime based on actual observed runtimes (+ 50% margin):
#   N=1: max observed 14.1h → 22h
#   N=2: max observed 11.4h → 18h
#   N=3: max observed 23.8h → 36h
#   N=4: max observed 22.5h → 36h
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_adnn_04032026.sh RUN_ID

set -euo pipefail

RUN_ID=${1:?Usage: resubmit_adnn_04032026.sh RUN_ID}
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

h_dir() { echo "H_$(echo "$1" | sed 's/\./p/')"; }

mkdir -p results/slurm

echo "============================================"
echo " adnn resubmit scan — RUN_ID: ${RUN_ID}"
echo "============================================"
echo ""

GRAND_SKIP=0; GRAND_SUBMIT=0

for N in ${N_LIST}; do
  TASKLIST="${PROJECT_ROOT}/results/slurm/adnn_N${N}_tasklist_04032026.txt"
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

  echo "  N=${N}:  ${SKIP} OK,  ${SUBMIT} to submit  (${TASKLIST})"

  if [ "$SUBMIT" -eq 0 ]; then
    echo "         → nothing to submit"
    continue
  fi

  if [ "$DRY" = "1" ]; then
    continue
  fi

  LAST=$((SUBMIT - 1))

  # Per-N resource allocation
  case $N in
    1) TIME="22:00:00"; MEM="12G" ;;
    2) TIME="18:00:00"; MEM="16G" ;;
    3) TIME="36:00:00"; MEM="20G" ;;
    4) TIME="36:00:00"; MEM="24G" ;;
  esac

  JOB=$(sbatch --parsable \
    --array=0-${LAST}%10 \
    --time="${TIME}" \
    --mem="${MEM}" \
    --export=ALL,RUN_ID="${RUN_ID}",N="${N}",TASKLIST="${TASKLIST}" \
    scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch)

  echo "         → job ${JOB}  (${SUBMIT} tasks, ${TIME}, ${MEM}, max 10)"
done

echo ""
echo "  ─────────────────"
echo "  Total OK (skip):  ${GRAND_SKIP}"
echo "  Total to submit:  ${GRAND_SUBMIT}"

if [ "$DRY" = "1" ]; then
  echo ""
  echo "  [dry-run] No jobs submitted. Task lists written."
  for N in ${N_LIST}; do
    TL="${PROJECT_ROOT}/results/slurm/adnn_N${N}_tasklist_04032026.txt"
    CNT=$(wc -l < "$TL" 2>/dev/null || echo 0)
    if [ "$CNT" -gt 0 ]; then
      echo ""
      echo "  N=${N} tasks (${CNT}):"
      cat "$TL" | while read HH SS; do echo "    H=${HH} seed=${SS}"; done
    fi
  done
fi
