#!/bin/bash
# Resubmit historical bank training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_historical_bank_04032026.sh
#
# - 50 grid points × 3 seeds = 150 tasks (adnn N=4)
# - Skips any that already have summary.json with 1560 epochs
# - Submits as SLURM array: 1 seed per task, max 10 concurrent
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_historical_bank_04032026.sh

set -euo pipefail

DRY=${DRY:-0}
EXCLUDE=${EXCLUDE:-""}

# Ensure we're in the project root
if [ ! -d "results/phase2" ]; then
  echo "ERROR: run this script from the project root (results/phase2 not found)"
  exit 1
fi

PROJECT_ROOT="$(pwd)"
RESULTS_DIR=${RESULTS_DIR:-results/historical}
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_configs}
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
TASKLIST="${PROJECT_ROOT}/results/slurm/hb_tasklist_04032026.txt"

SEED_LIST="0 1 2"
EXPECTED_EPOCHS=2560  # adnn: 2500 + (3-1)*30 warm restarts

mkdir -p results/slurm

# --- Verify prerequisites ---
if [ ! -f "${GRID_JSON}" ]; then
  echo "ERROR: ${GRID_JSON} not found. Run Phase 3 first."
  exit 1
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")

# Read H values and indices from grid
H_ARRAY=($(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
for gp in g['grid_points']:
    print(gp['H'])
"))

h_tag() {
  python3 -c "
s = f'{float(\"$1\"):.6f}'.rstrip('0').rstrip('.')
print(s.replace('-','m').replace('.','p'))
"
}

> "$TASKLIST"
TOTAL=0; SKIP=0; EMPTY=0; NODIR=0

echo "============================================"
echo " Historical bank resubmit — 04032026"
echo "============================================"
echo "  Grid:   ${N_GRID} points"
echo "  Seeds:  ${SEED_LIST}"
echo "  Config: ${CONFIG_DIR}"
echo ""

for (( i=0; i<N_GRID; i++ )); do
  IDX=$(printf "%03d" $i)
  H="${H_ARRAY[$i]}"
  H_TAG=$(h_tag "$H")

  for S in ${SEED_LIST}; do
    RUN_DIR="results/phase2/runs/hist_bank_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact/N_4/arch_adnn"
    SUMMARY="${RUN_DIR}/summary.json"

    if [ -f "$SUMMARY" ]; then
      EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
        SECS=$(python3 -c "import json; print(int(json.load(open('${SUMMARY}')).get('elapsed_seconds', 0)))" 2>/dev/null || echo "0")
        HRS=$(python3 -c "print(f'{${SECS}/3600:.1f}')" 2>/dev/null || echo "?")
        echo "  OK  gp_${IDX} H=${H} seed=${S}  ${HRS}h"
        SKIP=$((SKIP+1))
        continue
      fi
    fi

    if [ -d "$RUN_DIR" ]; then
      EMPTY=$((EMPTY+1))
    else
      NODIR=$((NODIR+1))
    fi

    # Task list: IDX H SEED
    echo "${IDX} ${H} ${S}" >> "$TASKLIST"
    TOTAL=$((TOTAL+1))
  done
done

echo ""
echo "  OK (skip):     ${SKIP}"
echo "  Empty:         ${EMPTY}"
echo "  No directory:  ${NODIR}"
echo "  ─────────────────"
echo "  To submit:     ${TOTAL}"
echo "  Task list:     ${TASKLIST}"
echo ""

if [ "$TOTAL" -eq 0 ]; then
  echo "Nothing to submit — all historical bank training complete."
  exit 0
fi

if [ "$DRY" = "1" ]; then
  echo "[dry-run] Would submit ${TOTAL} array tasks. First 10:"
  head -10 "$TASKLIST"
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
  --export=ALL,TASKLIST="${TASKLIST}" \
  ${EXCLUDE_FLAG} \
  scripts/slurm/historical_bank_train_array_04032026.sbatch)

echo "[submit] Array job: ${JOB}"
echo "         Tasks:     ${TOTAL} (indices 0..${LAST})"
echo "         Max concurrent: unlimited"
echo "         Walltime:  60:00:00 per task"
echo ""
echo "  Monitor:  squeue -u \$USER | grep ${JOB}"
echo "  Logs:     results/slurm/hb_${JOB}_*.out"
