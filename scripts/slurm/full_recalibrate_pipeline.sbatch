#!/bin/bash
#SBATCH --job-name=full-recal
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --output=results/slurm/full_recal_%j.out
#SBATCH --error=results/slurm/full_recal_%j.err

# Master one-liner to repair the alpha_cir = 200 issue end-to-end.
#
# This single sbatch chains every step in the recovery sequence so the
# user only has to type:
#
#     sbatch scripts/slurm/full_recalibrate_pipeline.sbatch
#
# What it does, in order:
#
#   1. RESTORE petroleum data/historical/petroleum/daily_rv.csv from the
#      most recent .bak_<timestamp> snapshot. Required because the failed
#      TSRV recompute job (3912066) overwrote the file with numerically
#      worse content. The current (broken) file is itself snapshotted to
#      .pre_restore_<ts> first, so this step is reversible.
#
#   2. RECOMPUTE spread realized variance for both petroleum and equities,
#      adding an `rv_spread` column to each daily_rv.csv. This is the real
#      fix for the alpha_cir = 200 issue (single-leg RV vs spread RV
#      mismatch — see notes/tsrv_failure_analysis.md Section 2). Existing
#      legacy single-leg columns are kept for diagnostics.
#
#   3. RUN historical_calibrate.py (petroleum) — picks up rv_spread
#      automatically thanks to the rv_col rewire. Backs up the previous
#      petroleum calibrations.json before overwriting.
#
#   4. RUN equities_calibrate.py (V_MA) — same rewire on the equities
#      side. Backs up the previous equities calibrations.json before
#      overwriting.
#
#   5. SANITY-CHECK both new calibrations.json files inline:
#       - n_calibrations
#       - alpha_cir distribution (should be in [3, 30] now, NOT ~200)
#       - 2020 and 2022 quarterly trajectories
#       - confirms metadata.alpha_cir_method = "cir_mle_exact"
#
#   6. TAR everything (both calibrations + the .bak files) into one
#      tarball at results/historical_v2/full_recalibration_<ts>.tar.gz and
#      print the scp download command.
#
# Failure semantics:
#
#   - The script uses `set -euo pipefail`, so any individual step failing
#     aborts the whole pipeline (no half-baked state).
#   - The exception is step 1: if there is no .bak_* file (i.e. nothing
#     to restore), the script proceeds anyway. This makes the pipeline
#     idempotent — running it a second time on a clean tree will not
#     blow up.
#   - Steps 3 and 4 each back up their own previous calibrations.json
#     before overwriting, so even partial failure leaves the previous
#     state recoverable.
#
# Total wall time budget: 3h 30min (restore ~1min, spread RV ~5min,
# petroleum calibrate ~60min, equities calibrate ~60min, sanity + tar
# ~5min, plus headroom).
#
# Usage:
#   sbatch scripts/slurm/full_recalibrate_pipeline.sbatch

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

PETRO_RV_DIR="data/historical/petroleum"
PETRO_RV_PATH="${PETRO_RV_DIR}/daily_rv.csv"
PETRO_CAL_PATH="results/historical/petroleum/calibrations.json"
EQ_RV_PATH="data/equities/processed/${EQUITIES_PAIR}/daily_rv.csv"
EQ_CAL_PATH="results/equities/${EQUITIES_PAIR}/${EQUITIES_FREQ}/calibrations.json"

TS=$(date +%Y%m%d_%H%M%S)
PETRO_CAL_BAK="${PETRO_CAL_PATH}.bak_${TS}"
EQ_CAL_BAK="${EQ_CAL_PATH}.bak_${TS}"

banner () {
    local msg="$1"
    echo ""
    echo "=============================================================================="
    echo " ${msg}"
    echo "=============================================================================="
}

banner "FULL RECALIBRATION PIPELINE"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo " pair     = ${EQUITIES_PAIR}  (freq ${EQUITIES_FREQ})"
echo " stamp    = ${TS}"

# ===========================================================================
# STEP 1: Restore petroleum daily_rv.csv from latest .bak_*
# ===========================================================================
banner "STEP 1 / 6: Restore petroleum daily_rv.csv from latest backup"

LATEST_BAK=$(ls -1t "${PETRO_RV_DIR}"/daily_rv.csv.bak_* 2>/dev/null | head -n 1 || true)

if [ -z "${LATEST_BAK}" ]; then
    echo "[step1] no daily_rv.csv.bak_* found in ${PETRO_RV_DIR}"
    echo "        proceeding anyway (assume daily_rv.csv is already correct)"
else
    echo "[step1] latest backup: ${LATEST_BAK}"
    LATEST_SIZE=$(stat -c '%s' "${LATEST_BAK}")
    LATEST_MT=$(stat -c '%y' "${LATEST_BAK}")
    echo "        size: ${LATEST_SIZE} bytes  mtime: ${LATEST_MT}"

    if [ -f "${PETRO_RV_PATH}" ]; then
        PRE_RESTORE="${PETRO_RV_PATH}.pre_restore_${TS}"
        cp -p "${PETRO_RV_PATH}" "${PRE_RESTORE}"
        PRE_SZ=$(stat -c '%s' "${PRE_RESTORE}")
        echo "[step1] snapshot current daily_rv.csv -> ${PRE_RESTORE} (${PRE_SZ} bytes)"
    fi

    cp -p "${LATEST_BAK}" "${PETRO_RV_PATH}"
    NEW_SZ=$(stat -c '%s' "${PETRO_RV_PATH}")
    echo "[step1] restored ${LATEST_BAK} -> ${PETRO_RV_PATH} (${NEW_SZ} bytes)"
fi

# ===========================================================================
# STEP 2: Recompute spread RV (both assets)
# ===========================================================================
banner "STEP 2 / 6: Recompute spread RV (rv_spread = sum of dZ^2 per day)"

python scripts/recompute_daily_rv_spread.py \
    --asset both \
    --pair "${EQUITIES_PAIR}"

echo ""
echo "[step2] spread RV recompute finished at $(date)"

# Print rho_1 verification for both files
echo ""
echo "[step2] rho_1 cross-check (target rho_1(rv_spread) > 0.65, ideally > 0.85):"
for path in "${PETRO_RV_PATH}" "${EQ_RV_PATH}"; do
    if [ -f "${path}" ]; then
        echo "  ${path}:"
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
            print(f"    {col}: n={len(x)}  mean={x.mean():.6f}  rho_1={rho1(x):.4f}")
if "rv_spread" not in df.columns:
    print("    ** ERROR: rv_spread column MISSING — step2 failed **")
PYEOF
    fi
done

# ===========================================================================
# STEP 3: Backup + run petroleum calibration
# ===========================================================================
banner "STEP 3 / 6: Petroleum rolling-window calibration"

if [ -f "${PETRO_CAL_PATH}" ]; then
    cp -p "${PETRO_CAL_PATH}" "${PETRO_CAL_BAK}"
    sz=$(stat -c '%s' "${PETRO_CAL_BAK}")
    echo "[step3] backup previous calibrations.json -> ${PETRO_CAL_BAK} (${sz} bytes)"
fi

python scripts/historical_calibrate.py \
    --data-dir data/historical \
    --out-dir results/historical

echo ""
echo "[step3] petroleum calibration finished at $(date)"

# ===========================================================================
# STEP 4: Backup + run equities calibration
# ===========================================================================
banner "STEP 4 / 6: Equities ${EQUITIES_PAIR} (${EQUITIES_FREQ}) calibration"

if [ -f "${EQ_CAL_PATH}" ]; then
    cp -p "${EQ_CAL_PATH}" "${EQ_CAL_BAK}"
    sz=$(stat -c '%s' "${EQ_CAL_BAK}")
    echo "[step4] backup previous calibrations.json -> ${EQ_CAL_BAK} (${sz} bytes)"
fi

python scripts/equities_calibrate.py \
    --pair "${EQUITIES_PAIR}" \
    --freq "${EQUITIES_FREQ}" \
    --data-dir "data/equities/processed" \
    --out-dir "results/equities"

echo ""
echo "[step4] equities calibration finished at $(date)"

# ===========================================================================
# STEP 5: Inline sanity check on both new calibrations.json files
# ===========================================================================
banner "STEP 5 / 6: Sanity-check both calibrations.json files"

PETRO_CAL_FOR_CHECK="${PETRO_CAL_PATH}" \
EQ_CAL_FOR_CHECK="${EQ_CAL_PATH}" \
python - <<'PYEOF'
import json, os, numpy as np

def inspect(label, path):
    print(f"\n--- {label}: {path} ---")
    if not os.path.exists(path):
        print("  ** MISSING **")
        return
    with open(path) as f:
        d = json.load(f)
    cs = d.get("calibrations", [])
    if not cs:
        print("  ** EMPTY calibrations list **")
        return
    md = d.get("calibration_metadata", {})
    print(f"  n_calibrations:    {len(cs)}")
    print(f"  date range:        {cs[0]['date']} -> {cs[-1]['date']}")
    print(f"  kappa0_method:     {md.get('kappa0_method', '???')}")
    print(f"  alpha_cir_method:  {md.get('alpha_cir_method', '???')}")
    print(f"  h_estimators:      {md.get('h_estimators', '???')}")

    # Distribution of structural CIR params
    print()
    for k in ("kappa0", "alpha_cir", "theta_cir", "xi_cir"):
        vals = np.array([c.get(k) for c in cs if c.get(k) is not None], dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            print(f"  {k}: n={len(vals)}  range [{vals.min():.4f}, {vals.max():.4f}]"
                  f"  median {np.median(vals):.4f}")

    # alpha_cir health: should be in literature range, NOT ~200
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
            print(f"    ** WARNING: still {100*n_high/len(alphas):.1f}% pathological — "
                  f"spread RV fix did NOT resolve alpha_cir issue **")
        else:
            print(f"    ** OK: alpha_cir issue appears RESOLVED **")

    # 2020 + 2022 trajectory
    print()
    print(f"  Structural updates by year (unique values, 2020 + 2022 only):")
    prev = None
    for c in cs:
        cur = (c.get("kappa0_structural"), c.get("alpha_cir_structural"),
               c.get("theta_cir"), c.get("xi_cir"))
        if cur != prev and cur[1] is not None:
            if "2020-01-01" <= c["date"] < "2021-01-01" or \
               "2022-01-01" <= c["date"] < "2023-01-01":
                print(f"    {c['date']}: kappa0={cur[0]} alpha={cur[1]} "
                      f"theta={cur[2]} xi={cur[3]}")
            prev = cur

inspect("petroleum",  os.environ["PETRO_CAL_FOR_CHECK"])
inspect("equities",   os.environ["EQ_CAL_FOR_CHECK"])
PYEOF

# ===========================================================================
# STEP 6: Tar everything for download
# ===========================================================================
banner "STEP 6 / 6: Tar outputs for download"

TAR_NAME="full_recalibration_${TS}.tar.gz"
mkdir -p results/historical_v2
TAR_PATH="results/historical_v2/${TAR_NAME}"

echo "[step6] writing ${TAR_PATH}"
TAR_INPUTS=( "${PETRO_CAL_PATH}" "${EQ_CAL_PATH}" )
[ -f "${PETRO_CAL_BAK}" ] && TAR_INPUTS+=( "${PETRO_CAL_BAK}" )
[ -f "${EQ_CAL_BAK}" ]    && TAR_INPUTS+=( "${EQ_CAL_BAK}" )
# Include the new daily_rv.csv files (with rv_spread) so the local tree
# can mirror them if you want to inspect rv_spread locally too.
[ -f "${PETRO_RV_PATH}" ] && TAR_INPUTS+=( "${PETRO_RV_PATH}" )
[ -f "${EQ_RV_PATH}" ]    && TAR_INPUTS+=( "${EQ_RV_PATH}" )

tar czf "${TAR_PATH}" "${TAR_INPUTS[@]}"
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "        tarball size: ${TAR_SIZE} bytes"
echo "        contents:"
tar tzf "${TAR_PATH}" | sed 's/^/          /'

cat <<EOF

==============================================================================
 DOWNLOAD COMMAND (copy-paste on your local machine)
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

After download:
  tar xzf ${TAR_NAME}
  ls results/historical/petroleum/
  ls results/equities/${EQUITIES_PAIR}/${EQUITIES_FREQ}/
==============================================================================

EOF

echo "[full-recal] completed $(date)"
