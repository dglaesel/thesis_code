#!/bin/bash
# Resubmit all missing/stale alin training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_alin.sh RUN_ID
#
# - Scans all 100 alin combos (5H × 4N × 5seed)
# - Skips combos with summary.json showing 1500 epochs
# - Splits into 4 array jobs by N (different memory per N)
# - 1 seed per task, max 15 concurrent per array
#
# Per-N memory: preloaded arrays (M=131072, K=500, d=2, 3 windows, fp32)
# + headroom for Python/torch overhead (~2 GB).
# posix_fadvise(DONTNEED) drops page cache after each file load.
#   N=1: ~2.2 GB → 6G      N=2: ~3.2 GB → 8G
#   N=3: ~5.1 GB → 10G     N=4: ~8.1 GB → 14G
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

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"
EXPECTED_EPOCHS=1500

h_dir() { echo "H_$(echo "$1" | sed 's/\./p/')"; }

mkdir -p results/slurm

echo "============================================"
echo " Alin resubmit scan — RUN_ID: ${RUN_ID}"
echo "============================================"
echo ""

GRAND_SKIP=0; GRAND_SUBMIT=0

for N in ${N_LIST}; do
  TASKLIST="${PROJECT_ROOT}/results/slurm/alin_N${N}_tasklist_${RUN_ID}.txt"
  > "$TASKLIST"

  SKIP=0; SUBMIT=0

  for H in ${H_LIST}; do
    HD=$(h_dir "$H")
    for S in ${SEED_LIST}; do
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_alin"
      SUMMARY="${DIR}/summary.json"

      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
          SKIP=$((SKIP+1))
          continue
        fi
      fi

      echo "${H} ${N} ${S}" >> "$TASKLIST"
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

  # Per-N resource allocation (preloaded arrays + overhead)
  case $N in
    1) MEM="6G" ;;
    2) MEM="8G" ;;
    3) MEM="10G" ;;
    4) MEM="14G" ;;
  esac

  JOB=$(sbatch --parsable \
    --array=0-${LAST}%15 \
    --mem="${MEM}" \
    --export=ALL,RUN_ID="${RUN_ID}",TASKLIST="${TASKLIST}" \
    scripts/slurm/phase2_tier2_train_alin_array.sbatch)

  echo "         → job ${JOB}  (${SUBMIT} tasks, ${MEM}, max 15)"
done

echo ""
echo "  ─────────────────"
echo "  Total OK (skip):  ${GRAND_SKIP}"
echo "  Total to submit:  ${GRAND_SUBMIT}"

if [ "$DRY" = "1" ]; then
  echo ""
  echo "  [dry-run] No jobs submitted. Task lists written."
  for N in ${N_LIST}; do
    TL="${PROJECT_ROOT}/results/slurm/alin_N${N}_tasklist_${RUN_ID}.txt"
    CNT=$(wc -l < "$TL" 2>/dev/null || echo 0)
    if [ "$CNT" -gt 0 ]; then
      echo ""
      echo "  N=${N} tasks (${CNT}):"
      cat "$TL" | while read HH NN SS; do echo "    H=${HH} N=${NN} seed=${SS}"; done
    fi
  done
fi
