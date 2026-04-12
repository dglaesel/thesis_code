#!/bin/bash
#SBATCH --job-name=pet-grid
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/pet_grid_%j.out
#SBATCH --error=results/slurm/pet_grid_%j.err

###############################################################################
# Petroleum grid rebuild with SAFETY CHECKS.
#
# Uses the corrected calibrations.json (rv_spread_5d, alpha_cir median ~25)
# and the extended IS cutoff (2021-01-01, includes COVID).
#
# Pre-flight check ABORTS if:
#   - calibrations.json is missing
#   - alpha_cir_method is not cir_mle_exact
#   - alpha_cir median > 50 (still pathological)
#   - fewer than 3000 calibrations (truncated file)
#
# Steps:
#   1. Pre-flight: verify calibrations.json is the corrected version
#   2. Grid construction (PCA + LHS, IS < 2021-01-01)
#   3. Q-MAX derivation (99% VaR on IS spread)
#   4. Per-grid-point config generation + tasklist
#   5. Print the training submit command
#
# Usage:
#   sbatch scripts/slurm/petroleum_grid_rebuild.sbatch
###############################################################################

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

DATA_DIR="data/historical"
RESULTS_DIR="results/historical"
CAL_PATH="${RESULTS_DIR}/petroleum/calibrations.json"
IS_CUTOFF="2021-01-01"
QMAX_CONFIG="config/historical_bank_qmax.yaml"
CONFIG_DIR="config/petroleum_qmax_configs"
TASKLIST="${RESULTS_DIR}/petroleum/tasklist_qmax.txt"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

banner "PETROLEUM GRID REBUILD (with safety checks)"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo " IS cutoff = ${IS_CUTOFF}"

# ===========================================================================
# PRE-FLIGHT: Verify calibrations.json is the corrected version
# ===========================================================================
banner "PRE-FLIGHT: Calibrations safety check"

if [ ! -f "${CAL_PATH}" ]; then
    echo "  FATAL: ${CAL_PATH} not found"
    echo "  Run the calibration pipeline first."
    exit 10
fi

# Compute checksum for traceability
CAL_MD5=$(md5sum "${CAL_PATH}" | awk '{print $1}')
CAL_SIZE=$(stat -c '%s' "${CAL_PATH}")
CAL_MTIME=$(stat -c '%y' "${CAL_PATH}")
echo "  file:     ${CAL_PATH}"
echo "  size:     ${CAL_SIZE} bytes"
echo "  mtime:    ${CAL_MTIME}"
echo "  md5:      ${CAL_MD5}"
echo ""

# Run the actual checks in Python — exit non-zero if any fail
CAL_CHECK_PATH="${CAL_PATH}" IS_CUTOFF_CHECK="${IS_CUTOFF}" python - <<'PYEOF'
import json, os, sys, numpy as np

path = os.environ["CAL_CHECK_PATH"]
is_cutoff = os.environ["IS_CUTOFF_CHECK"]

with open(path) as f:
    d = json.load(f)

cs = d.get("calibrations", [])
md = d.get("calibration_metadata", {})

# Check 1: enough calibrations
n = len(cs)
print(f"  n_calibrations: {n}")
if n < 3000:
    print(f"  FATAL: expected >= 3000 calibrations, got {n} (truncated file?)")
    sys.exit(11)

# Check 2: method is cir_mle_exact
method = md.get("alpha_cir_method", "???")
print(f"  alpha_cir_method: {method}")
if method != "cir_mle_exact":
    print(f"  FATAL: expected cir_mle_exact, got {method} (old calibration?)")
    sys.exit(12)

# Check 3: alpha_cir median in reasonable range
alphas = np.array([c["alpha_cir"] for c in cs if c.get("alpha_cir") is not None], dtype=float)
alphas = alphas[np.isfinite(alphas)]
median_alpha = float(np.median(alphas))
n_lit = int(((alphas >= 3) & (alphas <= 30)).sum())
n_high = int((alphas > 80).sum())
print(f"  alpha_cir median: {median_alpha:.2f}")
print(f"  in [3,30]: {n_lit}/{len(alphas)} ({100*n_lit/len(alphas):.1f}%)")
print(f"  pathological (>80): {n_high}/{len(alphas)} ({100*n_high/len(alphas):.1f}%)")
if median_alpha > 50:
    print(f"  FATAL: alpha_cir median {median_alpha:.2f} > 50 — still pathological")
    print(f"         Re-run the calibration with rv_spread_5d before rebuilding the grid.")
    sys.exit(13)

# Check 4: date range covers IS period
dates = [c["date"] for c in cs]
print(f"  date range: {dates[0]} -> {dates[-1]}")
is_cals = [c for c in cs if c["date"] < is_cutoff]
oos_cals = [c for c in cs if c["date"] >= is_cutoff]
print(f"  IS calibrations (< {is_cutoff}): {len(is_cals)}")
print(f"  OOS calibrations (>= {is_cutoff}): {len(oos_cals)}")
if len(is_cals) < 500:
    print(f"  FATAL: only {len(is_cals)} IS calibrations — not enough for grid construction")
    sys.exit(14)

# Check 5: IS alpha_cir distribution
is_alphas = np.array([c["alpha_cir"] for c in is_cals if c.get("alpha_cir") is not None], dtype=float)
is_alphas = is_alphas[np.isfinite(is_alphas)]
print(f"  IS alpha_cir: median={np.median(is_alphas):.2f}, "
      f"range [{is_alphas.min():.2f}, {is_alphas.max():.2f}]")

print()
print("  ALL CHECKS PASSED — safe to rebuild grid")
PYEOF

echo ""
echo "  Pre-flight PASSED at $(date)"

# ===========================================================================
# STEP 1: Grid construction
# ===========================================================================
banner "STEP 1 / 4: Grid Construction (IS < ${IS_CUTOFF})"

python scripts/historical_grid.py \
    --results-dir "${RESULTS_DIR}" \
    --out-dir "${RESULTS_DIR}" \
    --is-cutoff "${IS_CUTOFF}" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42

GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
if [ ! -f "${GRID_JSON}" ]; then
    echo "  FATAL: ${GRID_JSON} not generated"
    exit 20
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo ""
echo "  Grid: ${N_GRID} points"

# ===========================================================================
# STEP 2: Q-MAX derivation
# ===========================================================================
banner "STEP 2 / 4: Q-MAX Derivation (IS < ${IS_CUTOFF})"

python scripts/run_derive_qmax.py \
    --bar-file "${DATA_DIR}/petroleum/hourly.csv" \
    --cal-path "${CAL_PATH}" \
    --close-a close_HO --close-b close_RB --time-col hour_bin \
    --tz "America/Chicago" \
    --is-cutoff "${IS_CUTOFF}" \
    --output-dir "${RESULTS_DIR}/petroleum"

# ===========================================================================
# STEP 3: Per-grid-point config generation
# ===========================================================================
banner "STEP 3 / 4: Config Generation"

mkdir -p "${CONFIG_DIR}"

python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config "${QMAX_CONFIG}" \
    --out-dir "${CONFIG_DIR}"

# Generate tasklist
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
# STEP 4: Summary + next command
# ===========================================================================
banner "SUMMARY"

echo "  calibrations.json md5: ${CAL_MD5}"
echo "  IS cutoff:             ${IS_CUTOFF}"
echo "  Grid points:           ${N_GRID}"
echo "  Tasklist:              ${TASKLIST}"
N_TASKS=$(wc -l < "${TASKLIST}")
echo "  Training tasks:        ${N_TASKS} (${N_GRID} grid points x 3 seeds)"

cat <<EOF

==============================================================================
 NEXT: Submit training array
==============================================================================

  sbatch scripts/slurm/historical_bank_precompute.sbatch
  # then after precompute finishes:
  sbatch scripts/slurm/petroleum_qmax_train.sbatch

  Or if you have a combined pipeline sbatch, use that.

==============================================================================

 DOWNLOAD grid + configs:
==============================================================================

  scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${GRID_JSON} .
  scp -r ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${CONFIG_DIR}/ .

==============================================================================

EOF

echo "[pet-grid] completed $(date)"
