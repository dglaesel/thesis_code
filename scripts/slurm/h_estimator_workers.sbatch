#!/bin/bash
#SBATCH --job-name=hest-wrk
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=22
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/h_estimator_workers_%j.out
#SBATCH --error=results/slurm/h_estimator_workers_%j.err

# Phase 1: Run H-estimator workers for all H values.
# Each worker simulates M paths for one H, computes all features.
# Single-threaded workers (~1.5 GB each); 20 concurrent → ~30 GB peak.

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

# --- Configuration (override via environment) ---
M=${M:-50000}
MAX_PARALLEL=${MAX_PARALLEL:-20}
SEED_FBM=${SEED_FBM:-200}
SEED_CIR=${SEED_CIR:-300}
H_START=${H_START:-0.02}
H_END=${H_END:-0.98}
H_STEP=${H_STEP:-0.01}

RESULTS_DIR="${PROJECT_DIR}/results/h_estimator"
mkdir -p "${RESULTS_DIR}" results/slurm

# --- Preflight ---
echo "============================================================"
echo "  fBM H-Estimator — Workers"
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
echo "  H grid:   ${N_H} values (${H_VALUES[0]} to ${H_VALUES[-1]})"
echo "  M:        ${M} paths per H"
echo "  Parallel: ${MAX_PARALLEL} workers"
echo "  Output:   ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# --- Run workers ---
RUNNING=0
FAIL=0
TOTAL=0

for H in "${H_VALUES[@]}"; do
    (
        echo "[worker] H=${H} M=${M}"
        python scripts/h_estimator_worker.py \
            --H "$H" --M "$M" --outdir "${RESULTS_DIR}" \
            --seed-fbm "$SEED_FBM" --seed-cir "$SEED_CIR"
    ) > "${RESULTS_DIR}/worker_H${H}.log" 2>&1 &

    RUNNING=$(( RUNNING + 1 ))
    TOTAL=$(( TOTAL + 1 ))
    if (( RUNNING >= MAX_PARALLEL )); then
        wait -n || FAIL=$(( FAIL + 1 ))
        RUNNING=$(( RUNNING - 1 ))
    fi
done

wait || FAIL=$(( FAIL + 1 ))

# --- Summary ---
N_DONE=$(ls "${RESULTS_DIR}"/h_*.npz 2>/dev/null | wc -l)

echo ""
echo "[workers] completed ${TOTAL} jobs, ${FAIL} failed"
echo "[workers] NPZ files: ${N_DONE} / ${N_H}"
echo "[workers] Finished: $(date)"

if (( N_DONE == 0 )); then
    echo "ERROR: No output files produced."
    exit 1
fi
if (( FAIL > 0 )); then
    echo "WARNING: ${FAIL} workers failed. Check ${RESULTS_DIR}/worker_*.log"
fi
