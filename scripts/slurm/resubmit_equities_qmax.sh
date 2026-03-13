#!/bin/bash
# Resubmit incomplete equities (V_MA) Q-MAX training tasks.
# Usage: bash scripts/slurm/resubmit_equities_qmax.sh
#
# - Reads the original tasklist (150 tasks: 50 GP x 3 seeds)
# - Checks summary.json (N_4/arch_adnn) for each task
# - Resubmits only incomplete ones via equities_train_qmax.sbatch
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_equities_qmax.sh
# Exclude:  EXCLUDE=uc3n014 bash scripts/slurm/resubmit_equities_qmax.sh

set -euo pipefail

DRY=${DRY:-0}
EXCLUDE=${EXCLUDE:-""}

if [ ! -f "results/equities/V_MA/tasklist_qmax.txt" ]; then
  echo "ERROR: run this from project root (results/equities/V_MA/tasklist_qmax.txt not found)"
  exit 1
fi

ORIG_TASKLIST="results/equities/V_MA/tasklist_qmax.txt"
RUNS_ROOT="results/equities/V_MA/runs_qmax"
RESUBMIT_TASKLIST="results/slurm/eq_qm_resubmit_tasklist.txt"
EXPECTED_EPOCHS=2560  # adnn: 2500 + (3-1)*30 warm restarts

mkdir -p results/slurm

h_tag() {
  python3 -c "
s = f'{float(\"$1\"):.6f}'.rstrip('0').rstrip('.')
print(s.replace('-','m').replace('.','p'))
"
}

> "$RESUBMIT_TASKLIST"
TOTAL=0; SKIP=0; LINE_NUM=0

echo "============================================"
echo " Equities V_MA Q-MAX resubmit"
echo "============================================"
echo "  Original tasklist: ${ORIG_TASKLIST}"
echo "  Runs root:         ${RUNS_ROOT}"
echo ""

while read -r IDX H SEED; do
  H_TAG=$(h_tag "$H")
  RUN_DIR="${RUNS_ROOT}/eq_vma_qm_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_adnn"
  SUMMARY="${RUN_DIR}/summary.json"

  if [ -f "$SUMMARY" ]; then
    EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
    if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
      SKIP=$((SKIP+1))
      LINE_NUM=$((LINE_NUM+1))
      continue
    fi
    echo "  [incomplete] gp${IDX} seed=${SEED}: epochs=${EPOCHS}/${EXPECTED_EPOCHS}"
  else
    echo "  [missing]    gp${IDX} seed=${SEED}: no summary.json"
  fi

  echo "${IDX} ${H} ${SEED}" >> "$RESUBMIT_TASKLIST"
  TOTAL=$((TOTAL+1))
  LINE_NUM=$((LINE_NUM+1))
done < "$ORIG_TASKLIST"

echo ""
echo "  Already done:  ${SKIP}"
echo "  To submit:     ${TOTAL}"
echo "  Task list:     ${RESUBMIT_TASKLIST}"
echo ""

if [ "$TOTAL" -eq 0 ]; then
  echo "Nothing to submit -- all equities qmax training complete."
  exit 0
fi

if [ "$DRY" = "1" ]; then
  echo "[dry-run] Would submit ${TOTAL} array tasks. First 10:"
  head -10 "$RESUBMIT_TASKLIST"
  if [ "$TOTAL" -gt 10 ]; then
    echo "  ... (${TOTAL} total)"
  fi
  exit 0
fi

LAST=$((TOTAL - 1))
EXCLUDE_FLAG=""
if [ -n "$EXCLUDE" ]; then
  EXCLUDE_FLAG="--exclude=${EXCLUDE}"
  echo "  Excluding nodes: ${EXCLUDE}"
fi

JOB=$(sbatch --parsable \
  --array=0-${LAST}%20 \
  --export=ALL,TASKLIST="${RESUBMIT_TASKLIST}" \
  ${EXCLUDE_FLAG} \
  scripts/slurm/equities_train_qmax.sbatch)

echo "[submit] Array job: ${JOB}"
echo "         Tasks:     ${TOTAL} (indices 0..${LAST})"
echo "         Walltime:  60:00:00 per task"
echo ""
echo "  Monitor:  squeue -u \$USER | grep ${JOB}"
echo "  Logs:     results/slurm/eq_qm_${JOB}_*.out"
