#!/bin/bash
#SBATCH --job-name=padj-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/padj_pre_%j.out
#SBATCH --error=results/slurm/padj_pre_%j.err

# Petroleum adjusted — precompute features on NEW grid.
# Same pattern as historical_bank_precompute.sbatch but uses adjusted grid.
#
# Prerequisites:
#   - Adjusted param_grid.json exists (from petroleum_adjusted_full_pipeline)
#   - Per-grid-point YAML configs generated
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/petroleum_adjusted_precompute.sbatch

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

RESULTS_DIR="results/historical_adjusted"
CONFIG_DIR="config/historical_bank_adjusted_configs"
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
FEATURES_ROOT="results/phase2/features_adjusted"
WINDOWS="5,20,50"
MAX_PARALLEL=8
SEED_LIST=(0 1 2)
LEVEL=L1
INTEGRATOR=exact

echo "============================================"
echo " Petroleum Adjusted — Precompute"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${FEATURES_ROOT}"

if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found. Run petroleum_adjusted_full_pipeline first."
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

# Generate per-grid-point configs
echo "[setup] Generating per-grid-point configs..."
python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config config/historical_bank_qmax.yaml \
    --out-dir "${CONFIG_DIR}"
echo "[check] All ${N_GRID} config files generated"

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    print('ERROR: iisignature.logsigjoin not available')
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

N_SEEDS=${#SEED_LIST[@]}
N_TOTAL=$(( N_GRID * N_SEEDS ))
echo "[check] ${N_TOTAL} tasks (${N_GRID} grid points x ${N_SEEDS} seeds)"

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
                --run-id "hist_adj_gp${IDX}" \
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
echo " Adjusted Precompute Complete"
echo "============================================"
echo "  Tasks:    ${N_TOTAL}"
echo "  Failed:   ${FAIL}"
echo "  Time:     $(( T_END - T_START ))s"
echo "  Finished: $(date)"

if (( FAIL > 0 )); then
    echo "ERROR: ${FAIL} precompute task(s) failed."
    exit 1
fi
