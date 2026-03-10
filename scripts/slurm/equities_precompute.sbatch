#!/bin/bash
#SBATCH --job-name=eq-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/eq_pre_%j.out
#SBATCH --error=results/slurm/eq_pre_%j.err

# Equities — precompute log-signature features for selected pair.
#
# Usage:
#   sbatch --export=ALL,PAIR_NAME=XLE_VDE scripts/slurm/equities_precompute.sbatch

set -euo pipefail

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

PAIR_NAME=${PAIR_NAME:?ERROR: set PAIR_NAME}
RESULTS_DIR="results/equities/${PAIR_NAME}"
CONFIG_DIR="config/equities_${PAIR_NAME}_configs"
GRID_JSON="${RESULTS_DIR}/param_grid.json"
FEATURES_ROOT="results/equities/${PAIR_NAME}/features"
# TODO: set data-driven after granularity sweep (these are petroleum defaults)
# At 5-min bars (288/day): consider [12, 48, 144] = [1h, 4h, 12h]
WINDOWS="5,20,50"
MAX_PARALLEL=8
SEED_LIST=(0 1 2)

echo "============================================"
echo " Equities Precompute: ${PAIR_NAME}"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${FEATURES_ROOT}"

if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found. Run equities_pipeline first."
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

python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config "config/equities_${PAIR_NAME}.yaml" \
    --out-dir "${CONFIG_DIR}"

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

N_SEEDS=${#SEED_LIST[@]}
N_TOTAL=$(( N_GRID * N_SEEDS ))
echo "[check] ${N_TOTAL} tasks"

T_START=$(date +%s)
RUNNING=0
FAIL=0

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"
    for SEED in "${SEED_LIST[@]}"; do
        (
            python scripts/phase2_precompute.py \
                --config "${CONFIG_DIR}/gp_${IDX}.yaml" \
                --tier T2 --level L1 --integrator exact \
                --H "${H}" --seed "${SEED}" \
                --windows "${WINDOWS}" \
                --run-id "eq_${PAIR_NAME}_gp${IDX}" \
                --force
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
echo "  Tasks: ${N_TOTAL}, Failed: ${FAIL}, Time: $(( T_END - T_START ))s"
[ "${FAIL}" -gt 0 ] && exit 1 || true
