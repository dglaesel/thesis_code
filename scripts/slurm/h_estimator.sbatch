#!/bin/bash
#SBATCH --job-name=fbm_hest
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=384G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/h_estimator_%j.out
#SBATCH --error=results/slurm/h_estimator_%j.err

# ==========================================================================
# fBM H-Estimator HPC Experiment
#
# Single-command replication + extension of the local fBM_test study.
#   - H grid: 0.02, 0.03, ..., 0.98 (97 values)
#   - M = 50,000 paths per H (vs 3,000 in local study)
#   - All 25 scalar features + multi-scale logsig + classical estimators
#   - Open-ended calibration exploration
#   - Ridge Models A-H comparison
#   - Ratio estimator + C_H verification
#   - Classical vs signature comparison
#
# Submit:
#   cd <workspace>/thesis-empirical && sbatch scripts/slurm/h_estimator.sbatch
#
# Estimated: ~3h workers + ~10min aggregate = ~3.5h total
# Output: results/h_estimator/*.npz, *.png, aggregate_summary.json
# ==========================================================================

set -euo pipefail

# --- HPC environment (same pattern as phase2 scripts) ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

# Disable thread oversubscription (one thread per Python process)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- Configuration (override via environment) ---
M=${M:-50000}
MAX_PARALLEL=${MAX_PARALLEL:-90}
SEED_FBM=${SEED_FBM:-200}
SEED_CIR=${SEED_CIR:-300}
H_START=${H_START:-0.02}
H_END=${H_END:-0.98}
H_STEP=${H_STEP:-0.01}

# --- Paths ---
RESULTS_DIR="${PROJECT_DIR}/results/h_estimator"
mkdir -p "${RESULTS_DIR}" results/slurm

# --- Preflight checks ---
echo "============================================================"
echo "  fBM H-Estimator HPC Experiment"
echo "  Python: $(python --version 2>&1)"
echo "  Start:  $(date)"
echo "============================================================"

python -c "
import sys
try:
    import iisignature
    print(f'  iisignature {iisignature.version()} OK')
except ImportError:
    print('ERROR: iisignature not installed')
    sys.exit(1)
try:
    import scipy
    print(f'  scipy {scipy.__version__} OK')
except ImportError:
    print('ERROR: scipy not installed')
    sys.exit(1)
try:
    import matplotlib
    print(f'  matplotlib {matplotlib.__version__} OK')
except ImportError:
    print('ERROR: matplotlib not installed')
    sys.exit(1)
" || exit 1

# --- Generate H grid ---
H_VALUES=()
h_val=$H_START
while (( $(echo "$h_val <= $H_END + 0.0001" | bc -l) )); do
    H_VALUES+=("$(printf '%.2f' $h_val)")
    h_val=$(echo "$h_val + $H_STEP" | bc -l)
done
N_H=${#H_VALUES[@]}

echo ""
echo "  H grid:  ${N_H} values (${H_VALUES[0]} to ${H_VALUES[-1]})"
echo "  M:       ${M} paths per H"
echo "  Parallel: ${MAX_PARALLEL} workers"
echo "  Output:  ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# --- Phase 1: Run workers in parallel ---
echo "[Phase 1] Running ${N_H} workers..."
t_start=$(date +%s)

RUNNING=0
COMPLETED=0
FAILED=0
PIDS=()

for H in "${H_VALUES[@]}"; do
    # Wait if at capacity
    while (( RUNNING >= MAX_PARALLEL )); do
        wait -n 2>/dev/null || true
        NEW_PIDS=()
        for pid in "${PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid")
            else
                wait "$pid" 2>/dev/null \
                    && COMPLETED=$((COMPLETED+1)) \
                    || FAILED=$((FAILED+1))
            fi
        done
        PIDS=("${NEW_PIDS[@]}")
        RUNNING=${#PIDS[@]}
    done

    # Launch worker
    python scripts/h_estimator_worker.py \
        --H "$H" --M "$M" --outdir "${RESULTS_DIR}" \
        --seed-fbm "$SEED_FBM" --seed-cir "$SEED_CIR" \
        > "${RESULTS_DIR}/worker_H${H}.log" 2>&1 &

    PIDS+=($!)
    RUNNING=$((RUNNING+1))
done

# Wait for stragglers
for pid in "${PIDS[@]}"; do
    wait "$pid" 2>/dev/null \
        && COMPLETED=$((COMPLETED+1)) \
        || FAILED=$((FAILED+1))
done

t_workers=$(date +%s)
elapsed=$((t_workers - t_start))
echo ""
echo "[Phase 1] Done: ${COMPLETED} OK, ${FAILED} failed"
echo "          Elapsed: $(( elapsed / 60 ))m $(( elapsed % 60 ))s"

if (( FAILED > 0 )); then
    echo "WARNING: ${FAILED} workers failed. Check ${RESULTS_DIR}/worker_*.log"
fi

# Verify output count
N_DONE=$(ls "${RESULTS_DIR}"/h_*.npz 2>/dev/null | wc -l)
echo "          NPZ files: ${N_DONE} / ${N_H}"

if (( N_DONE == 0 )); then
    echo "ERROR: No output files produced. Aborting."
    exit 1
fi

# --- Phase 2: Aggregate ---
echo ""
echo "[Phase 2] Running aggregation..."
python scripts/h_estimator_aggregate.py \
    --indir "${RESULTS_DIR}" --outdir "${RESULTS_DIR}" \
    2>&1 | tee "${RESULTS_DIR}/aggregate.log"

t_end=$(date +%s)
total=$((t_end - t_start))

echo ""
echo "============================================================"
echo "  All done: $(date)"
echo "  Total wall-clock: $(( total / 60 ))m $(( total % 60 ))s"
echo "  Results: ${RESULTS_DIR}/"
echo "============================================================"
