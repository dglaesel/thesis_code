#!/bin/bash
#SBATCH --job-name=pt-lstm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --array=0-149%150
#SBATCH --output=results/slurm/pt_lstm_%A_%a.out
#SBATCH --error=results/slurm/pt_lstm_%A_%a.err

# Petroleum LSTM benchmark: one LSTM per grid point, matching the
# signature policy bank.  50 grid points × 3 seeds = 150 tasks.
#
# Training config matches historical_bank_qmax.yaml exactly:
#   K=70, alpha=0.05, phi=0.005, c=0.00015, v_bar=10, q_max=3.0
#   num_epochs=3000, batch_size=4096, random Q0, Q-max clamping
#
# Uses $TMPDIR staging to avoid Lustre mmap deadlocks.
# Idempotent: skips tasks with existing summary.json.
#
# Expected runtime: ~1-3h per task (K=70, BPTT through 70 steps).
# All 150 tasks submitted at once (%150), scheduler distributes across nodes.
#
# Usage:
#   sbatch scripts/slurm/petro_lstm_train.sbatch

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
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# Stagger startup: 2s per task to spread out python imports
sleep $((SLURM_ARRAY_TASK_ID * 2))

# --- Config ---
N_GRID=50
N_SEEDS=3
FEATURES_ROOT="results/phase2/features"
RUNS_ROOT="results/phase2/runs_qmax"
GRID_JSON="results/historical/petroleum/param_grid.json"
CONFIG_DIR="config/petroleum_qmax_configs"

# Training params (from historical_bank_qmax.yaml)
K=70
T=1.0
ALPHA=0.05
PHI=0.005
ETA=0.0
C=0.00015
V_BAR=10.0
Q_MAX=3.0
NUM_EPOCHS=3000
BATCH_SIZE=4096
HIDDEN=64

# --- Parse task: grid_idx and seed from array index ---
GRID_IDX=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
SEED=$((SLURM_ARRAY_TASK_ID % N_SEEDS))

if [ "${GRID_IDX}" -ge "${N_GRID}" ]; then
    echo "ERROR: GRID_IDX=${GRID_IDX} >= N_GRID=${N_GRID}"
    exit 1
fi

# --- Get H from the grid point config ---
GP_CONFIG="${CONFIG_DIR}/gp_$(printf '%03d' ${GRID_IDX}).yaml"
if [ ! -f "${GP_CONFIG}" ]; then
    echo "ERROR: ${GP_CONFIG} not found"
    exit 1
fi

H=$(grep "H_grid_point" "${GP_CONFIG}" | awk '{print $2}')
H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")

RUN_ID_PREFIX="petro_qm_gp"
FEAT_DIR="${FEATURES_ROOT}/${RUN_ID_PREFIX}$(printf '%03d' ${GRID_IDX})/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact"
RUN_DIR="${RUNS_ROOT}/${RUN_ID_PREFIX}$(printf '%03d' ${GRID_IDX})/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"

echo "============================================"
echo " pt-lstm  gp=${GRID_IDX}  H=${H}  seed=${SEED}"
echo " feat_dir=${FEAT_DIR}"
echo " run_dir=${RUN_DIR}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# --- Verify features exist ---
if [ ! -f "${FEAT_DIR}/pool_Z_fp32.npy" ]; then
    echo "ERROR: ${FEAT_DIR}/pool_Z_fp32.npy not found"
    exit 1
fi

# --- Idempotent: skip if already complete ---
if [ -f "${RUN_DIR}/summary.json" ]; then
    echo "[pt-lstm] gp=${GRID_IDX} seed=${SEED} already complete, skipping"
    exit 0
fi

# --- Stage features to local NVMe ($TMPDIR) ---
STAGED_FEAT="${TMPDIR}/feat"
mkdir -p "${STAGED_FEAT}"

echo ""
echo "[staging] Copying features to local SSD..."
echo "[staging] started $(date)"
for F in pool_Z_fp32.npy train_idx.npy test_idx.npy; do
    SRC="${FEAT_DIR}/${F}"
    if [ -f "${SRC}" ]; then
        cp "${SRC}" "${STAGED_FEAT}/"
        echo "  ${F}: $(stat -c '%s' "${SRC}") bytes"
    fi
done
echo "[staging] done $(date)"
echo ""

# --- Train ---
python -u scripts/lstm_train.py \
    --feature-dir "${STAGED_FEAT}" \
    --run-dir "${RUN_DIR}" \
    --H "${H}" \
    --seed "${SEED}" \
    --K ${K} \
    --T ${T} \
    --alpha ${ALPHA} \
    --phi ${PHI} \
    --eta ${ETA} \
    --c ${C} \
    --v-bar ${V_BAR} \
    --q-max ${Q_MAX} \
    --random-q0 \
    --num-epochs ${NUM_EPOCHS} \
    --batch-size ${BATCH_SIZE} \
    --hidden ${HIDDEN} \
    --force

echo "[pt-lstm] gp=${GRID_IDX} H=${H} seed=${SEED} completed $(date)"
