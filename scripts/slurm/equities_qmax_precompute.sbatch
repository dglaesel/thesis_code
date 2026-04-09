#!/bin/bash
#SBATCH --job-name=eqm-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/eqm_pre_%j.out
#SBATCH --error=results/slurm/eqm_pre_%j.err

# Equities (V/MA) Q-MAX — precompute log-signature features.
# K=260 (10 trading days 15-min), M=262144, 50 grid points x 3 seeds = 150 tasks.
#
# Chain with training:
#   JOB_PRE=$(sbatch --parsable scripts/slurm/equities_qmax_precompute.sbatch)
#   sbatch --dependency=afterok:${JOB_PRE} \
#          --export=ALL,TASKLIST=config/equities_qmax_tasklist.txt \
#          --array=0-149%20 scripts/slurm/equities_qmax_train.sbatch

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

CONFIG_DIR="config/equities_qmax_configs"
GRID_JSON="results/equities/V_MA/15min/param_grid.json"
WINDOWS="12,26,130"
MAX_PARALLEL=4
SEED_LIST=(0 1 2)
LEVEL=L1
INTEGRATOR=exact

echo "============================================"
echo " Equities V/MA Q-MAX — Precompute"
echo " K=260, M=262144, 50 grid x 3 seeds"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

mkdir -p results/slurm

if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found."
    exit 1
fi

# Generate per-grid-point configs from base template + grid
echo "[setup] Generating per-grid-point configs..."
mkdir -p "${CONFIG_DIR}"
python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config config/historical_bank_equities_qmax.yaml \
    --out-dir "${CONFIG_DIR}"

# Verify all configs were generated
N_CONFIGS=$(ls "${CONFIG_DIR}"/gp_*.yaml 2>/dev/null | wc -l)
echo "[check] Generated ${N_CONFIGS} config files in ${CONFIG_DIR}"
if [ "${N_CONFIGS}" -lt 50 ]; then
    echo "ERROR: Expected 50 configs but found ${N_CONFIGS}. Aborting."
    exit 1
fi

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    print('ERROR: iisignature.logsigjoin not available')
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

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
echo "[check] ${N_TOTAL} tasks (${N_GRID} grid x ${N_SEEDS} seeds)"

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
                --run-id "eq_vma_qm_gp${IDX}" \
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
echo " Equities Q-MAX Precompute Complete"
echo "  Tasks:  ${N_TOTAL}  Failed: ${FAIL}"
echo "  Time:   $(( T_END - T_START ))s"
echo "  $(date)"
echo "============================================"

if (( FAIL > 0 )); then
    echo "ERROR: ${FAIL} task(s) failed."
    exit 1
fi
