#!/bin/bash
#SBATCH --job-name=hb-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/hist_bank_precompute_%j.out
#SBATCH --error=results/slurm/hist_bank_precompute_%j.err

# Historical policy bank — precompute features.
# 50 grid points × 3 seeds = 150 tasks, max 8 concurrent.
# Uses --tier T2 --level L1 --integrator exact, matching main tier2 experiment.
#
# Prerequisites:
#   - param_grid.json exists (from Phase 3)
#   - Per-grid-point YAML configs generated (historical_bank_generate_configs.py)
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   JOB_PRE=$(sbatch --parsable scripts/slurm/historical_bank_precompute.sbatch)
#   sbatch --dependency=afterok:${JOB_PRE} scripts/slurm/historical_bank_train.sbatch

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- Configuration ---
RESULTS_DIR=${RESULTS_DIR:-results/historical}
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_configs}
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
WINDOWS=${WINDOWS:-5,20,50}
MAX_PARALLEL=${MAX_PARALLEL:-8}
SEED_LIST=(0 1 2)
LEVEL=L1
INTEGRATOR=exact

echo "============================================"
echo " Historical Bank — Precompute"
echo "============================================"
echo "  Project dir:  ${PROJECT_DIR}"
echo "  Grid JSON:    ${GRID_JSON}"
echo "  Config dir:   ${CONFIG_DIR}"
echo "  Seeds:        ${SEED_LIST[*]}"
echo "  Level:        ${LEVEL}"
echo "  Integrator:   ${INTEGRATOR}"
echo "  Python:       $(python --version)"
echo "  Started:      $(date)"
echo ""

mkdir -p results/slurm

# --- Verify prerequisites ---
if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found. Run Phase 3 (historical_grid.py) first."
    exit 1
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo "[check] Grid has ${N_GRID} points"

H_ARRAY=($(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
for gp in g['grid_points']:
    print(gp['H'])
"))

MISSING_CONFIGS=0
for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    if [ ! -f "${CONFIG_DIR}/gp_${IDX}.yaml" ]; then
        echo "ERROR: Missing ${CONFIG_DIR}/gp_${IDX}.yaml"
        MISSING_CONFIGS=1
    fi
done
if [ "${MISSING_CONFIGS}" -eq 1 ]; then
    echo "ERROR: Missing config files. Run historical_bank_generate_configs.py first."
    exit 1
fi
echo "[check] All ${N_GRID} config files present"

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    print('ERROR: iisignature.logsigjoin not available (Python version issue)')
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

N_SEEDS=${#SEED_LIST[@]}
N_TOTAL=$(( N_GRID * N_SEEDS ))
echo "[check] ${N_TOTAL} tasks (${N_GRID} grid points × ${N_SEEDS} seeds)"
echo ""

T_START=$(date +%s)

RUNNING=0
FAIL=0

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"

    for SEED in "${SEED_LIST[@]}"; do
        (
            echo "[precompute] gp_${IDX} H=${H} seed=${SEED} start $(date +%H:%M:%S)"
            python scripts/phase2_precompute.py \
                --config "${CONFIG_DIR}/gp_${IDX}.yaml" \
                --tier T2 --level "${LEVEL}" \
                --integrator "${INTEGRATOR}" \
                --H "${H}" --seed "${SEED}" \
                --windows "${WINDOWS}" \
                --run-id "hist_bank_gp${IDX}" \
                --force
            echo "[precompute] gp_${IDX} seed=${SEED} done $(date +%H:%M:%S)"
        ) &

        RUNNING=$(( RUNNING + 1 ))
        if (( RUNNING >= MAX_PARALLEL )); then
            wait -n || FAIL=$(( FAIL + 1 ))
            RUNNING=$(( RUNNING - 1 ))
        fi
    done
done

while (( RUNNING > 0 )); do
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
done

T_END=$(date +%s)
echo ""
echo "============================================"
echo " Precompute Complete"
echo "============================================"
echo "  Tasks:    ${N_TOTAL}"
echo "  Failed:   ${FAIL}"
echo "  Time:     $(( T_END - T_START ))s"
echo "  Finished: $(date)"

if (( FAIL > 0 )); then
    echo "ERROR: ${FAIL} precompute task(s) failed."
    exit 1
fi
