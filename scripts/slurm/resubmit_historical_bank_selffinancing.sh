#!/bin/bash
# Resubmit historical bank SELF-FINANCING training as single-seed array tasks.
# Usage: bash scripts/slurm/resubmit_historical_bank_selffinancing.sh
#
# - 50 grid points x 3 seeds = 150 tasks (adnn N=4)
# - Skips any that already have summary.json with 2560 epochs
# - Submits as SLURM array: 1 seed per task, max 4 concurrent per node
#
# Dry-run:  DRY=1 bash scripts/slurm/resubmit_historical_bank_selffinancing.sh
# Exclude:  EXCLUDE=uc3n014 bash scripts/slurm/resubmit_historical_bank_selffinancing.sh

set -euo pipefail

DRY=${DRY:-0}
EXCLUDE=${EXCLUDE:-""}
# No array throttle needed — sbatch requests 24 CPUs + 96G per task,
# so SLURM naturally packs at most 4 tasks per node (96 cores, 384G).

if [ ! -d "results/phase2" ]; then
  echo "ERROR: run this script from the project root (results/phase2 not found)"
  exit 1
fi

PROJECT_ROOT="$(pwd)"
RESULTS_DIR=${RESULTS_DIR:-results/historical}
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_selffinancing_configs}
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
TASKLIST="${PROJECT_ROOT}/results/slurm/hb_sf_tasklist.txt"

SEED_LIST="0 1 2"
EXPECTED_EPOCHS=2560  # adnn: 2500 + (3-1)*30 warm restarts

mkdir -p results/slurm

if [ ! -f "${GRID_JSON}" ]; then
  echo "ERROR: ${GRID_JSON} not found."
  exit 1
fi

# Generate configs if needed
if [ ! -d "${CONFIG_DIR}" ] || [ -z "$(ls -A ${CONFIG_DIR} 2>/dev/null)" ]; then
    echo "[setup] Generating selffinancing configs..."
    python scripts/historical_bank_generate_configs.py \
        --grid "${GRID_JSON}" \
        --base-config config/historical_bank_selffinancing.yaml \
        --out-dir "${CONFIG_DIR}"
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")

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
TOTAL=0; SKIP=0

echo "============================================"
echo " Historical bank SELF-FINANCING resubmit"
echo " alpha=0.0, phi=0.005, v_bar=10.0, capital-constrained"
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
    RUN_DIR="results/phase2/runs_selffinancing/hist_bank_sf_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact/N_4/arch_adnn"
    SUMMARY="${RUN_DIR}/summary.json"

    if [ -f "$SUMMARY" ]; then
      EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
        SKIP=$((SKIP+1))
        continue
      fi
    fi

    echo "${IDX} ${H} ${S}" >> "$TASKLIST"
    TOTAL=$((TOTAL+1))
  done
done

echo "  Already done:  ${SKIP}"
echo "  To submit:     ${TOTAL}"
echo "  Task list:     ${TASKLIST}"
echo ""

if [ "$TOTAL" -eq 0 ]; then
  echo "Nothing to submit — all selffinancing training complete."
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
  scripts/slurm/historical_bank_train_selffinancing.sbatch)

echo "[submit] Array job: ${JOB}"
echo "         Tasks:     ${TOTAL} (indices 0..${LAST})"
echo "         Walltime:  60:00:00 per task"
echo ""
echo "  Monitor:  squeue -u \$USER | grep ${JOB}"
echo "  Logs:     results/slurm/hb_sf_${JOB}_*.out"
echo "  Check:    bash scripts/slurm/check_historical_bank_selffinancing.sh"
