#!/bin/bash
#SBATCH --job-name=tsrv-recompute
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm/tsrv_recompute_%j.out
#SBATCH --error=results/slurm/tsrv_recompute_%j.err

# Recompute daily realized variance for petroleum + equities V_MA using
# Two-Scale Realized Variance (Zhang-Mykland-Aït-Sahalia 2005).
#
# This is the FIX for the alpha_cir = 200 issue diagnosed in
# notes/alpha_cir_200_recommendations.md. The legacy daily_rv.csv files
# (built by the prepare scripts as plain sum-of-squared 5-min returns)
# contain microstructure noise that the exact CIR MLE absorbs as fast
# mean-reversion (alpha ~ 200, half-life < 1 trading day). Replacing
# the per-day RV with the noise-corrected TSRV estimator should bring
# alpha down to the literature range (~10-15, half-life ~1-2 weeks).
#
# What this job does:
#   1. Backs up existing data/historical/petroleum/daily_rv.csv
#   2. Backs up existing data/equities/processed/V_MA/daily_rv.csv
#   3. Reads existing 5-min returns (petroleum) and raw 1-min data
#      (equities) and computes TSRV per trading day.
#   4. Overwrites the daily_rv.csv files in place.
#   5. Prints before/after RV stats and the lag-1 autocorrelation of
#      the new TSRV series, which is the smoking gun for whether the
#      alpha=200 issue is fixed (target rho_1 > 0.85).
#
# All other prepared-data outputs (hourly bars, aligned files, daily.csv)
# are LEFT UNTOUCHED — only daily_rv.csv changes.
#
# After this job finishes, re-run the calibration sbatches:
#   sbatch scripts/slurm/historical_calibrate.sbatch
#   sbatch scripts/slurm/equities_calibrate.sbatch
#
# These will produce new calibrations.json files where alpha_cir should
# now be in the literature range. Inspect them via the diagnostic script
# or just look at the inline sanity check in the calibration sbatch's
# .out file.
#
# Configurable via env vars (or just edit the K below):
#   K              — TSRV subsample count (default 5)
#   ASSET          — petroleum, equities, or both (default both)
#   EQUITIES_PAIR  — pair name (default V_MA)
#
# Usage:
#   sbatch scripts/slurm/recompute_daily_rv_tsrv.sbatch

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

K=${K:-5}
ASSET=${ASSET:-both}
EQUITIES_PAIR=${EQUITIES_PAIR:-V_MA}

echo "=============================================================================="
echo " TSRV recompute"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo " K        = ${K}"
echo " asset    = ${ASSET}"
echo " pair     = ${EQUITIES_PAIR}"
echo "=============================================================================="
echo ""

python scripts/recompute_daily_rv_tsrv.py \
    --asset "${ASSET}" \
    --pair "${EQUITIES_PAIR}" \
    --K "${K}"

echo ""
echo "[tsrv-recompute] python step finished at $(date)"

# ---------------------------------------------------------------------------
# Print the diff between old and new daily_rv.csv files for both assets
# (mostly cosmetic — the python script already prints stats).
# ---------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo " VERIFICATION: file timestamps"
echo "=============================================================================="

if [ -f data/historical/petroleum/daily_rv.csv ]; then
    sz=$(stat -c '%s' data/historical/petroleum/daily_rv.csv)
    mt=$(stat -c '%y' data/historical/petroleum/daily_rv.csv)
    echo "  petroleum daily_rv.csv: ${sz} bytes, mtime ${mt}"
fi

if [ -f data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv ]; then
    sz=$(stat -c '%s' "data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv")
    mt=$(stat -c '%y' "data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv")
    echo "  equities daily_rv.csv: ${sz} bytes, mtime ${mt}"
fi

echo ""
echo "=============================================================================="
echo " NEXT STEPS"
echo "=============================================================================="
cat <<EOF

  The new daily_rv.csv files are in place. Re-run BOTH calibrations:

    sbatch scripts/slurm/historical_calibrate.sbatch
    sbatch scripts/slurm/equities_calibrate.sbatch

  After they complete, the inline sanity check in each calibration .out
  file will print the new alpha_cir distribution and the 2020 + 2022
  trajectory. If alpha is now in the 10-30 range (vs the previous
  ~200), the TSRV fix worked. If alpha is still > 80, K may be too
  small for this data — try setting K=8 or K=10 in the next iteration.

==============================================================================
EOF

echo "[tsrv-recompute] completed $(date)"
