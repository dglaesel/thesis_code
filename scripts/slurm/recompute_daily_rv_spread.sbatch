#!/bin/bash
#SBATCH --job-name=spread-rv
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm/spread_rv_%j.out
#SBATCH --error=results/slurm/spread_rv_%j.err

# Recompute daily realized variance OF THE SPREAD (dZ^2 per day) for both
# petroleum (HO/RB) and equities (V/MA), and ADD an `rv_spread` column to
# the existing daily_rv.csv files.
#
# This is the REAL fix for the alpha_cir = 200 issue diagnosed in
# notes/tsrv_failure_analysis.md Section 2:
#
#   - Old behaviour: historical_calibrate.py and equities_calibrate.py both
#     fed leg-A single-leg RV (rv_HO / rv_a) into the exact CIR MLE. This
#     is a model mismatch — the CIR drives the variance of the SPREAD
#     Z = log(P_a) - alpha - beta*log(P_b), not the variance of the
#     individual legs. Single-leg RV contains the common petroleum factor
#     (or common payments-network factor for V/MA), which cancels in the
#     spread but inflates single-leg variance and produces alpha estimates
#     that bear no relation to spread mean reversion.
#
#   - New behaviour: dZ_bar = dlog(P_a) - beta_day * dlog(P_b) computed per
#     5-min bar (using the same per-day Kalman beta from calibrations.json
#     that the calibration loop uses), then summed over each day. This is
#     the FUNDAMENTAL object the CIR model is supposed to track.
#
# What this job does:
#   1. Reads existing 5-min returns (petroleum) and raw 1-min Databento
#      data (equities), reads beta_day from calibrations.json.
#   2. Calls compute_daily_spread_rv from scripts/historical_data.py.
#   3. Backs up existing daily_rv.csv to .bak_<timestamp>.
#   4. ADDS an `rv_spread` column to daily_rv.csv (legacy single-leg
#      columns rv_HO / rv_RB / rv_a / rv_b are LEFT IN PLACE for
#      diagnostics).
#   5. Prints lag-1 autocorrelation of rv_spread vs the legacy single-leg
#      RV (the smoking gun for whether spread RV is properly persistent —
#      target rho_1 > 0.85 for spread RV).
#
# All other prepared-data outputs (hourly bars, aligned files, daily.csv)
# are LEFT UNTOUCHED — only daily_rv.csv changes.
#
# After this job finishes, re-run the calibrations:
#   sbatch scripts/slurm/historical_calibrate.sbatch
#   sbatch scripts/slurm/equities_calibrate.sbatch
#
# Or chain everything end-to-end via the master pipeline:
#   sbatch scripts/slurm/full_recalibrate_pipeline.sbatch
#
# Configurable via env vars:
#   ASSET          — petroleum, equities, or both (default both)
#   EQUITIES_PAIR  — pair name (default V_MA)
#
# Usage:
#   sbatch scripts/slurm/recompute_daily_rv_spread.sbatch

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

ASSET=${ASSET:-both}
EQUITIES_PAIR=${EQUITIES_PAIR:-V_MA}

echo "=============================================================================="
echo " Spread RV recompute (dZ^2 per day; the real fix for alpha_cir = 200)"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo " asset    = ${ASSET}"
echo " pair     = ${EQUITIES_PAIR}"
echo "=============================================================================="
echo ""

python scripts/recompute_daily_rv_spread.py \
    --asset "${ASSET}" \
    --pair "${EQUITIES_PAIR}"

echo ""
echo "[spread-rv] python step finished at $(date)"

# ---------------------------------------------------------------------------
# Verify both daily_rv.csv files now have an rv_spread column and that
# rho_1(rv_spread) is materially higher than rho_1(rv_HO) / rho_1(rv_a).
# ---------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo " VERIFICATION: lag-1 autocorrelation comparison"
echo "=============================================================================="

verify_one () {
    local label="$1"
    local path="$2"
    if [ -f "${path}" ]; then
        sz=$(stat -c '%s' "${path}")
        mt=$(stat -c '%y' "${path}")
        echo "  ${label}: ${sz} bytes, mtime ${mt}"
        VERIFY_PATH_FOR_CHECK="${path}" python - <<'PYEOF'
import os, numpy as np, pandas as pd
path = os.environ["VERIFY_PATH_FOR_CHECK"]
df = pd.read_csv(path)
def rho1(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 50:
        return float("nan")
    a, b = x[:-1], x[1:]
    a = a - a.mean(); b = b - b.mean()
    d = float(np.sqrt((a*a).sum() * (b*b).sum()))
    return float((a*b).sum() / d) if d > 0 else float("nan")
for col in df.columns:
    if col.startswith("rv_"):
        x = df[col].dropna().values
        if len(x) > 50:
            print(f"    {col}: n={len(x)}  mean={x.mean():.6f}  std={x.std():.6f}  rho_1={rho1(x):.4f}")
if "rv_spread" not in df.columns:
    print("    ** WARNING: rv_spread column MISSING — recompute did not run **")
PYEOF
    else
        echo "  ${label}: NOT FOUND at ${path}"
    fi
}

verify_one "petroleum daily_rv.csv" "data/historical/petroleum/daily_rv.csv"
echo ""
verify_one "equities ${EQUITIES_PAIR} daily_rv.csv" \
    "data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv"

echo ""
echo "=============================================================================="
echo " NEXT STEPS"
echo "=============================================================================="
cat <<EOF

  The new rv_spread column is in place. Re-run BOTH calibrations:

    sbatch scripts/slurm/historical_calibrate.sbatch
    sbatch scripts/slurm/equities_calibrate.sbatch

  Or, in one shot (restore + spread RV + both calibrations):

    sbatch scripts/slurm/full_recalibrate_pipeline.sbatch

  After they complete, the inline sanity check in each calibration .out
  file will print the new alpha_cir distribution. If alpha is now in the
  10-30 range (vs the previous ~200), the spread RV fix worked.

==============================================================================
EOF

echo "[spread-rv] completed $(date)"
