#!/bin/bash
#SBATCH --job-name=hb-train
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=22
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/hist_bank_train_%j.out
#SBATCH --error=results/slurm/hist_bank_train_%j.err

# Historical policy bank — train + collect.
# 50 grid points × 3 seeds = 150 training tasks, max 20 concurrent.
# Uses --tier T2 --level L1 --integrator exact, matching main tier2 experiment.
# After training, collects policy.pt + summary.json into bank directory.
#
# Prerequisites:
#   - Precompute job completed (historical_bank_precompute.sbatch)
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
BANK_DIR="${RESULTS_DIR}/petroleum/bank"
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
MAX_PARALLEL=${MAX_PARALLEL:-20}
SEED_LIST=(0 1 2)
LEVEL=L1
INTEGRATOR=exact

echo "============================================"
echo " Historical Bank — Train + Collect"
echo "============================================"
echo "  Project dir:  ${PROJECT_DIR}"
echo "  Grid JSON:    ${GRID_JSON}"
echo "  Config dir:   ${CONFIG_DIR}"
echo "  Bank dir:     ${BANK_DIR}"
echo "  Seeds:        ${SEED_LIST[*]}"
echo "  Level:        ${LEVEL}"
echo "  Integrator:   ${INTEGRATOR}"
echo "  Python:       $(python --version)"
echo "  Started:      $(date)"
echo ""

mkdir -p results/slurm "${BANK_DIR}"

# --- Load grid metadata ---
if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found."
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

N_SEEDS=${#SEED_LIST[@]}
N_TOTAL=$(( N_GRID * N_SEEDS ))
echo "[check] ${N_TOTAL} tasks (${N_GRID} grid points × ${N_SEEDS} seeds)"
echo ""

# ============================================================
# Train (all grid points × seeds)
# ============================================================
echo "============================================"
echo " Training (${N_TOTAL} tasks, max ${MAX_PARALLEL} concurrent)"
echo "============================================"
TB_START=$(date +%s)

RUNNING=0
FAIL_B=0

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"

    for SEED in "${SEED_LIST[@]}"; do
        (
            echo "[train] gp_${IDX} H=${H} seed=${SEED} start $(date +%H:%M:%S)"
            python scripts/phase2_train.py \
                --config "${CONFIG_DIR}/gp_${IDX}.yaml" \
                --tier T2 --level "${LEVEL}" \
                --integrator "${INTEGRATOR}" \
                --H "${H}" --seed "${SEED}" --N 4 --arch adnn \
                --windows "${WINDOWS}" --hidden "${HIDDEN}" \
                --num-epochs 1500 \
                --run-id "hist_bank_gp${IDX}" \
                --device cpu --force
            echo "[train] gp_${IDX} seed=${SEED} done $(date +%H:%M:%S)"
        ) &

        RUNNING=$(( RUNNING + 1 ))
        if (( RUNNING >= MAX_PARALLEL )); then
            wait -n || FAIL_B=$(( FAIL_B + 1 ))
            RUNNING=$(( RUNNING - 1 ))
        fi
    done
done

while (( RUNNING > 0 )); do
    wait -n || FAIL_B=$(( FAIL_B + 1 ))
    RUNNING=$(( RUNNING - 1 ))
done

TB_END=$(date +%s)
echo ""
echo "[train] Done in $(( TB_END - TB_START ))s, ${FAIL_B} failed"

if (( FAIL_B > 0 )); then
    echo "WARNING: ${FAIL_B} training task(s) failed. Continuing with collection."
fi
echo ""

# ============================================================
# Collect results into bank directory
# ============================================================
echo "============================================"
echo " Collect results"
echo "============================================"
TC_START=$(date +%s)

COLLECTED=0
MISSING_RESULTS=0

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"

    H_TAG=$(python3 -c "
s = f'{float(\"${H}\"):.6f}'.rstrip('0').rstrip('.')
print(s.replace('-','m').replace('.','p'))
")

    for SEED in "${SEED_LIST[@]}"; do
        GP_BANK_DIR="${BANK_DIR}/grid_point_${IDX}/seed_${SEED}"
        mkdir -p "${GP_BANK_DIR}"

        RUN_DIR="results/phase2/runs/hist_bank_gp${IDX}/tier_T2/level_${LEVEL}/H_${H_TAG}/seed_${SEED}/integrator_${INTEGRATOR}/N_4/arch_adnn"

        if [ -f "${RUN_DIR}/policy.pt" ] && [ -f "${RUN_DIR}/summary.json" ]; then
            cp "${RUN_DIR}/policy.pt" "${GP_BANK_DIR}/"
            cp "${RUN_DIR}/summary.json" "${GP_BANK_DIR}/"
            COLLECTED=$(( COLLECTED + 1 ))
        else
            echo "[collect] WARNING: missing results for gp_${IDX} seed=${SEED} (${RUN_DIR})"
            MISSING_RESULTS=$(( MISSING_RESULTS + 1 ))
        fi
    done
done

python3 -c "
import json
with open('${GRID_JSON}') as f:
    grid = json.load(f)
grid['seeds'] = [${SEED_LIST[*]// /,}]
with open('${BANK_DIR}/grid_meta.json', 'w') as f:
    json.dump(grid, f, indent=2)
"

TC_END=$(date +%s)
echo "[collect] ${COLLECTED}/${N_TOTAL} policies, ${MISSING_RESULTS} missing"
echo ""

# ============================================================
# Summary
# ============================================================
T_TOTAL=$(( TC_END - TB_START ))
echo "============================================"
echo " Pipeline Complete"
echo "============================================"
echo "  Training:           $(( TB_END - TB_START ))s"
echo "  Collection:         $(( TC_END - TC_START ))s"
echo "  Total:              ${T_TOTAL}s"
echo "  Policies collected: ${COLLECTED}/${N_TOTAL}"
echo "  Bank dir:           ${BANK_DIR}"
echo "  Finished:           $(date)"
echo ""

if (( FAIL_B > 0 )); then
    echo "WARNING: ${FAIL_B} training failures. Check logs above."
    exit 1
fi

echo "To download bank:"
echo "  scp -r $(hostname):${PROJECT_DIR}/${BANK_DIR} ."
