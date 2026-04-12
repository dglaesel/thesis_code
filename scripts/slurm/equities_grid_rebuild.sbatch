#!/bin/bash
#SBATCH --job-name=eq-grid
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/eq_grid_%j.out
#SBATCH --error=results/slurm/eq_grid_%j.err

# Equities V/MA grid rebuild with safety checks.
# Uses the corrected calibrations.json (rv_spread_5d, alpha_cir median ~39).
#
# Usage:
#   sbatch scripts/slurm/equities_grid_rebuild.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

PAIR="V_MA"
FREQ="15min"
IS_CUTOFF="2021-01-01"
RESULTS_DIR="results/equities"
DATA_DIR="data/equities/processed"
CAL_PATH="${RESULTS_DIR}/${PAIR}/${FREQ}/calibrations.json"
GRID_JSON="${RESULTS_DIR}/${PAIR}/${FREQ}/param_grid.json"
BASE_CONFIG="config/historical_bank_equities_qmax.yaml"
CONFIG_DIR="config/equities_qmax_configs"
TASKLIST="config/equities_qmax_precompute_tasklist.txt"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

banner "EQUITIES V/MA GRID REBUILD"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " IS cutoff = ${IS_CUTOFF}"

# ===========================================================================
# PRE-FLIGHT: Verify calibrations.json
# ===========================================================================
banner "PRE-FLIGHT: Calibrations safety check"

if [ ! -f "${CAL_PATH}" ]; then
    echo "  FATAL: ${CAL_PATH} not found"
    exit 10
fi

CAL_MD5=$(md5sum "${CAL_PATH}" | awk '{print $1}')
echo "  file:  ${CAL_PATH}"
echo "  md5:   ${CAL_MD5}"

CAL_CHECK_PATH="${CAL_PATH}" IS_CUTOFF_CHECK="${IS_CUTOFF}" python - <<'PYEOF'
import json, os, sys, numpy as np

path = os.environ["CAL_CHECK_PATH"]
is_cutoff = os.environ["IS_CUTOFF_CHECK"]
with open(path) as f:
    d = json.load(f)
cs = d.get("calibrations", [])
md = d.get("calibration_metadata", {})

print(f"  n_calibrations: {len(cs)}")
method = md.get("alpha_cir_method", "???")
print(f"  alpha_cir_method: {method}")
if method != "cir_mle_exact":
    print(f"  FATAL: expected cir_mle_exact"); sys.exit(12)

alphas = np.array([c["alpha_cir"] for c in cs if c.get("alpha_cir") is not None], dtype=float)
alphas = alphas[np.isfinite(alphas)]
print(f"  alpha_cir median: {np.median(alphas):.2f}")
n_high = int((alphas > 80).sum())
print(f"  pathological (>80): {n_high}/{len(alphas)} ({100*n_high/len(alphas):.1f}%)")
if n_high > 0.1 * len(alphas):
    print(f"  FATAL: still >10% pathological"); sys.exit(13)

is_cals = [c for c in cs if c["date"] < is_cutoff]
print(f"  IS calibrations (< {is_cutoff}): {len(is_cals)}")
if len(is_cals) < 100:
    print(f"  FATAL: too few IS calibrations"); sys.exit(14)

print("  ALL CHECKS PASSED")
PYEOF

# ===========================================================================
# STEP 1: Grid construction
# ===========================================================================
banner "STEP 1 / 4: Grid Construction"

python scripts/equities_grid.py \
    --pair "${PAIR}" \
    --freq "${FREQ}" \
    --results-dir "${RESULTS_DIR}" \
    --out-dir "${RESULTS_DIR}" \
    --is-cutoff "${IS_CUTOFF}" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42

if [ ! -f "${GRID_JSON}" ]; then
    echo "  FATAL: ${GRID_JSON} not generated"; exit 20
fi
N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo "  Grid: ${N_GRID} points"

# ===========================================================================
# STEP 2: Q-MAX derivation
# ===========================================================================
banner "STEP 2 / 4: Q-MAX Derivation"

python scripts/run_derive_qmax.py \
    --bar-file "${DATA_DIR}/${PAIR}/${FREQ}/aligned.csv" \
    --cal-path "${CAL_PATH}" \
    --close-a close_a --close-b close_b --time-col timestamp \
    --tz "America/New_York" \
    --is-cutoff "${IS_CUTOFF}" \
    --output-dir "${RESULTS_DIR}/${PAIR}/${FREQ}"

# ===========================================================================
# STEP 3: Config generation
# ===========================================================================
banner "STEP 3 / 4: Config Generation"

mkdir -p "${CONFIG_DIR}"

python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config "${BASE_CONFIG}" \
    --out-dir "${CONFIG_DIR}"

# Tasklist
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

# ===========================================================================
# STEP 4: Summary
# ===========================================================================
banner "SUMMARY"
N_TASKS=$(wc -l < "${TASKLIST}")
echo "  Grid: ${N_GRID} points"
echo "  Tasks: ${N_TASKS}"
echo "  Tasklist: ${TASKLIST}"
echo "  Config dir: ${CONFIG_DIR}"
echo ""
echo "  Next: sbatch scripts/slurm/equities_qmax_train.sbatch"

echo "[eq-grid] completed $(date)"
