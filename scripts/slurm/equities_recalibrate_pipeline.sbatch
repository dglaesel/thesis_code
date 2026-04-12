#!/bin/bash
#SBATCH --job-name=eq-recal
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --exclude=uc3n001
#SBATCH --output=results/slurm/eq_recal_%j.out
#SBATCH --error=results/slurm/eq_recal_%j.err

# Equities-only recalibration pipeline.
#
# Petroleum calibration is DONE (job 3912229, alpha_cir median 24.87).
# This script only processes equities V/MA:
#
#   1. Recompute equities spread RV (15-min bars, matching calibration
#      frequency) → adds rv_spread + rv_spread_5d to daily_rv.csv
#   2. Run equities calibration (picks up rv_spread_5d automatically)
#   3. Sanity-check the new calibrations.json
#   4. Tar + print scp command
#
# Usage:
#   sbatch scripts/slurm/equities_recalibrate_pipeline.sbatch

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

EQUITIES_PAIR=${EQUITIES_PAIR:-V_MA}
EQUITIES_FREQ=${EQUITIES_FREQ:-15min}

EQ_RV_PATH="data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv"
EQ_CAL_PATH="results/equities/${EQUITIES_PAIR}/${EQUITIES_FREQ}/calibrations.json"

TS=$(date +%Y%m%d_%H%M%S)
EQ_CAL_BAK="${EQ_CAL_PATH}.bak_${TS}"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

banner "EQUITIES-ONLY RECALIBRATION PIPELINE"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo " pair     = ${EQUITIES_PAIR}  (freq ${EQUITIES_FREQ})"

# ===========================================================================
# PRE-CHECK: Verify petroleum calibration is intact (from job 3912229)
# ===========================================================================
banner "PRE-CHECK: Petroleum calibration status"

PETRO_CAL="results/historical/petroleum/calibrations.json"
if [ ! -f "${PETRO_CAL}" ]; then
    echo "  ** WARNING: ${PETRO_CAL} NOT FOUND **"
    echo "  Petroleum calibration may need to be re-run."
else
    PETRO_CHECK_PATH="${PETRO_CAL}" python - <<'PYEOF'
import json, os, numpy as np
path = os.environ["PETRO_CHECK_PATH"]
d = json.load(open(path))
cs = d["calibrations"]
md = d.get("calibration_metadata", {})
alphas = np.array([c["alpha_cir"] for c in cs if c.get("alpha_cir") is not None], dtype=float)
alphas = alphas[np.isfinite(alphas)]
n_lit = int(((alphas >= 3) & (alphas <= 30)).sum())
n_high = int((alphas > 80).sum())
print(f"  petroleum calibrations.json:")
print(f"    n_calibrations: {len(cs)}")
print(f"    date range:     {cs[0]['date']} -> {cs[-1]['date']}")
print(f"    alpha_cir_method: {md.get('alpha_cir_method', '???')}")
print(f"    alpha_cir median: {np.median(alphas):.2f}")
print(f"    in [3,30]: {n_lit}/{len(alphas)} ({100*n_lit/len(alphas):.1f}%)")
print(f"    pathological (>80): {n_high}/{len(alphas)} ({100*n_high/len(alphas):.1f}%)")
if n_high < 0.05 * len(alphas):
    print(f"    OK — petroleum calibration intact")
else:
    print(f"    ** WARNING: petroleum may need re-calibration **")
PYEOF
fi
echo ""

# ===========================================================================
# STEP 1: Recompute equities spread RV only
# ===========================================================================
banner "STEP 1 / 4: Recompute equities spread RV (15-min bars)"

python scripts/recompute_daily_rv_spread.py \
    --asset equities \
    --pair "${EQUITIES_PAIR}"

echo ""
echo "[step1] equities spread RV recompute finished at $(date)"

# Verify rv_spread_5d was created
echo ""
echo "[step1] rho_1 cross-check:"
VERIFY_PATH_FOR_CHECK="${EQ_RV_PATH}" python - <<'PYEOF'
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
        if len(x) > 30:
            print(f"  {col}: n={len(x)}  mean={x.mean():.6f}  rho_1={rho1(x):.4f}")
if "rv_spread_5d" not in df.columns:
    print("  ** ERROR: rv_spread_5d column MISSING **")
PYEOF

# ===========================================================================
# STEP 2: Backup + run equities calibration
# ===========================================================================
banner "STEP 2 / 4: Equities ${EQUITIES_PAIR} (${EQUITIES_FREQ}) calibration"

if [ -f "${EQ_CAL_PATH}" ]; then
    cp -p "${EQ_CAL_PATH}" "${EQ_CAL_BAK}"
    sz=$(stat -c '%s' "${EQ_CAL_BAK}")
    echo "[step2] backup previous calibrations.json -> ${EQ_CAL_BAK} (${sz} bytes)"
fi

python scripts/equities_calibrate.py \
    --pair "${EQUITIES_PAIR}" \
    --freq "${EQUITIES_FREQ}" \
    --data-dir "data/equities/processed" \
    --out-dir "results/equities"

echo ""
echo "[step2] equities calibration finished at $(date)"

# ===========================================================================
# STEP 3: Sanity-check
# ===========================================================================
banner "STEP 3 / 4: Sanity-check equities calibrations.json"

EQ_CAL_FOR_CHECK="${EQ_CAL_PATH}" python - <<'PYEOF'
import json, os, numpy as np

path = os.environ["EQ_CAL_FOR_CHECK"]
if not os.path.exists(path):
    print("  ** MISSING **")
    raise SystemExit(1)
with open(path) as f:
    d = json.load(f)
cs = d.get("calibrations", [])
md = d.get("calibration_metadata", {})
print(f"  n_calibrations:    {len(cs)}")
print(f"  date range:        {cs[0]['date']} -> {cs[-1]['date']}")
print(f"  kappa0_method:     {md.get('kappa0_method', '???')}")
print(f"  alpha_cir_method:  {md.get('alpha_cir_method', '???')}")

print()
for k in ("kappa0", "alpha_cir", "theta_cir", "xi_cir"):
    vals = np.array([c.get(k) for c in cs if c.get(k) is not None], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) > 0:
        print(f"  {k}: n={len(vals)}  range [{vals.min():.4f}, {vals.max():.4f}]"
              f"  median {np.median(vals):.4f}")

alphas = np.array([c.get("alpha_cir") for c in cs if c.get("alpha_cir") is not None],
                  dtype=float)
alphas = alphas[np.isfinite(alphas)]
if len(alphas) > 0:
    n_high = int((alphas > 80).sum())
    n_lit = int(((alphas >= 3) & (alphas <= 30)).sum())
    print()
    print(f"  alpha_cir health:")
    print(f"    in literature range [3, 30]:  {n_lit}/{len(alphas)} "
          f"({100*n_lit/len(alphas):.1f}%)")
    print(f"    pathological (> 80):           {n_high}/{len(alphas)} "
          f"({100*n_high/len(alphas):.1f}%)")
    if n_high > 0.1 * len(alphas):
        print(f"    ** WARNING: still {100*n_high/len(alphas):.1f}% pathological **")
    else:
        print(f"    ** OK: alpha_cir issue appears RESOLVED **")
PYEOF

# ===========================================================================
# STEP 4: Tar for download
# ===========================================================================
banner "STEP 4 / 4: Tar outputs for download"

TAR_NAME="equities_recalibration_${TS}.tar.gz"
mkdir -p results/historical_v2
TAR_PATH="results/historical_v2/${TAR_NAME}"

TAR_INPUTS=( "${EQ_CAL_PATH}" "${EQ_RV_PATH}" )
[ -f "${EQ_CAL_BAK}" ] && TAR_INPUTS+=( "${EQ_CAL_BAK}" )

tar czf "${TAR_PATH}" "${TAR_INPUTS[@]}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball: ${TAR_PATH} (${TAR_SIZE} bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND (copy-paste on your local machine)
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

==============================================================================

EOF

echo "[eq-recal] completed $(date)"
