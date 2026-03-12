#!/bin/bash
#SBATCH --job-name=eq-prep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/eq_prep_%j.out
#SBATCH --error=results/slurm/eq_prep_%j.err

# Equities V_MA — full preparation pipeline (one sbatch = one command).
# Steps:
#   1. Generate per-grid configs (base + qmax) from param_grid.json
#   2. Precompute log-signature features (windows 12,26,130)
#   3. Generate tasklist for training array jobs
#
# Prerequisites on HPC:
#   - results/equities/V_MA/15min/param_grid.json (50 grid points)
#   - results/equities/V_MA/15min/calibrations.json
#   - data/equities/processed/V_MA/15min/aligned.csv
#
# Usage:
#   sbatch scripts/slurm/equities_v_ma_prepare.sbatch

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
export PYTHONUNBUFFERED=1

# --- Paths (all baked in) ---
PAIR="V_MA"
GRID_JSON="results/equities/${PAIR}/15min/param_grid.json"
QMAX_CONFIG="config/historical_bank_equities_qmax.yaml"
CONFIG_DIR="config/equities_${PAIR}_qmax_configs"
FEATURES_ROOT="results/equities/${PAIR}/features"
TASKLIST="results/equities/${PAIR}/tasklist_qmax.txt"
WINDOWS="12,26,130"
MAX_PARALLEL=8
SEED_LIST=(0 1 2)

echo "============================================"
echo " Equities V_MA — Prepare pipeline"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Preflight checks ---
for F in "${GRID_JSON}" "${QMAX_CONFIG}"; do
    if [ ! -f "${F}" ]; then
        echo "ERROR: ${F} not found."
        exit 1
    fi
done

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    print('ERROR: iisignature.logsigjoin not available')
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo "[check] Grid has ${N_GRID} points"

# --- Step 1: Generate per-grid configs ---
echo ""
echo "====== STEP 1: Generate per-grid configs ======"

python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config "${QMAX_CONFIG}" \
    --out-dir "${CONFIG_DIR}"

echo "  Per-grid configs: ${CONFIG_DIR}/ (${N_GRID} files)"

# --- Step 2: Extract H array from grid ---
H_ARRAY=($(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
for gp in g['grid_points']:
    print(gp['H'])
"))

# --- Step 3: Precompute features ---
echo ""
echo "====== STEP 2: Precompute features ======"
mkdir -p "${FEATURES_ROOT}" results/slurm

N_SEEDS=${#SEED_LIST[@]}
N_TOTAL=$(( N_GRID * N_SEEDS ))
echo "  ${N_TOTAL} tasks (${N_GRID} grid points x ${N_SEEDS} seeds)"

T_START=$(date +%s)
DONE=0
FAIL=0
RUNNING=0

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
                --run-id "eq_vma_gp${IDX}" \
                --force
        ) &
        RUNNING=$(( RUNNING + 1 ))
        if (( RUNNING >= MAX_PARALLEL )); then
            wait -n || FAIL=$(( FAIL + 1 ))
            RUNNING=$(( RUNNING - 1 ))
            DONE=$(( DONE + 1 ))
            echo "  [${DONE}/${N_TOTAL}] elapsed=$(( $(date +%s) - T_START ))s"
        fi
    done
done

while (( RUNNING > 0 )); do
    wait -n || FAIL=$(( FAIL + 1 ))
    RUNNING=$(( RUNNING - 1 ))
    DONE=$(( DONE + 1 ))
done

T_END=$(date +%s)
echo ""
echo "  Precompute done: ${N_TOTAL} tasks, ${FAIL} failed, $(( T_END - T_START ))s"
if [ "${FAIL}" -gt 0 ]; then
    echo "ERROR: ${FAIL} precompute tasks failed"
    exit 1
fi

# --- Step 3: Generate tasklist for training ---
echo ""
echo "====== STEP 3: Generate tasklist ======"

python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
with open('${TASKLIST}', 'w') as f:
    for gp in g['grid_points']:
        for seed in [0, 1, 2]:
            f.write(f'{gp[\"idx\"]:03d} {gp[\"H\"]} {seed}\n')
n = len(g['grid_points']) * 3
print(f'  Wrote {n} tasks to ${TASKLIST}')
"

echo ""
echo "============================================"
echo " Preparation complete. Next steps:"
echo ""
echo " # Submit Q-max training array:"
N_TASKS=$(wc -l < "${TASKLIST}")
echo " sbatch --export=ALL,TASKLIST=${TASKLIST} --array=0-$((N_TASKS - 1))%20 scripts/slurm/equities_train_qmax.sbatch"
echo ""
echo " # Or smoke test (1 grid point, 1 seed):"
echo " sbatch --export=ALL,TASKLIST=${TASKLIST} --array=0 scripts/slurm/equities_train_qmax.sbatch"
echo "============================================"
echo "[eq-prep] completed $(date)"
