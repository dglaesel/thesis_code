#!/bin/bash
#SBATCH --job-name=eq-cal
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=results/slurm/eq_cal_%j.out
#SBATCH --error=results/slurm/eq_cal_%j.err

# Equities (V/MA) rolling-window calibration re-run.
#
# Re-runs scripts/equities_calibrate.py from scratch on the V_MA pair at
# 15-minute frequency. The output is written to
# results/equities/V_MA/15min/calibrations.json (overwriting). The previous
# file is BACKED UP first to calibrations.json.bak_<timestamp>.
#
# Changes baked into this run (vs the previous calibrations.json on disk):
#   1. Hurst (4 classical estimators only). H_whittle, H_log_qv,
#      H_seg_sig were all dropped from equities_calibrate.py on
#      2026-04-12. The 4 fields populated are H_dfa, H_rs, H_variogram,
#      H_gph.
#   2. Spread mean-reversion (kappa0): exact OU MLE via the Gaussian
#      transition density (with Andrews median-unbiased correction
#      applied internally to the persistence coefficient). Replaces the
#      previous AR(1)-OLS-plus-Andrews chain.
#   3. CIR variance process (alpha_cir, theta_cir, xi_cir): exact MLE
#      via the noncentral chi-squared transition density. Replaces the
#      previous calibrate_cir_log_ou (multi-horizon AR on log-RV).
#
# Both new MLE functions are in scripts/historical_bias_corrections.py
# (calibrate_ou_mle_exact, calibrate_cir_mle_exact). Same code path as
# the petroleum calibration re-run executed in 3911890.
#
# Tarred output: results/historical_v2/equities_V_MA_calibrations_<ts>.tar.gz
# scp instructions printed at the end.
#
# Usage:
#   sbatch scripts/slurm/equities_calibrate.sbatch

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

PAIR="V_MA"
FREQ="15min"
DATA_DIR="data/equities/processed"
OUT_DIR="results/equities"
CAL_PATH="${OUT_DIR}/${PAIR}/${FREQ}/calibrations.json"
BACKUP_PATH="${OUT_DIR}/${PAIR}/${FREQ}/calibrations.json.bak_$(date +%Y%m%d_%H%M%S)"

echo "=============================================================================="
echo " Equities ${PAIR} (${FREQ}) calibration re-run"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo "=============================================================================="

# ---------------------------------------------------------------------------
# 1. Backup the existing calibrations.json (if any)
# ---------------------------------------------------------------------------
if [ -f "${CAL_PATH}" ]; then
    cp -p "${CAL_PATH}" "${BACKUP_PATH}"
    sz=$(stat -c '%s' "${BACKUP_PATH}")
    echo "[backup] previous calibrations.json -> ${BACKUP_PATH} (${sz} bytes)"
else
    echo "[backup] no previous calibrations.json to back up"
fi
echo ""

# ---------------------------------------------------------------------------
# 2. Run the calibration script
# ---------------------------------------------------------------------------
echo "[run] python scripts/equities_calibrate.py --pair ${PAIR} --freq ${FREQ} \\"
echo "        --data-dir ${DATA_DIR} --out-dir ${OUT_DIR}"
python scripts/equities_calibrate.py \
    --pair "${PAIR}" \
    --freq "${FREQ}" \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}"

echo ""
echo "[run] calibration script finished at $(date)"

# ---------------------------------------------------------------------------
# 3. Sanity-check the new calibrations.json
# ---------------------------------------------------------------------------
echo ""
echo "[check] sanity-checking ${CAL_PATH}"
CAL_PATH_FOR_CHECK="${CAL_PATH}" python - <<'PYEOF'
import json, os, numpy as np
path = os.environ["CAL_PATH_FOR_CHECK"]
with open(path) as f:
    d = json.load(f)
cs = d["calibrations"]
print(f"  n_calibrations:    {len(cs)}")
print(f"  date range:        {cs[0]['date']} -> {cs[-1]['date']}")
print(f"  metadata.kappa0_method: {d['calibration_metadata']['kappa0_method']}")
print(f"  metadata.alpha_cir_method: {d['calibration_metadata']['alpha_cir_method']}")
print(f"  metadata.h_estimators: {d['calibration_metadata'].get('h_estimators', '???')}")

# 4 classical H estimators populated?
print()
H_fields = ["H_dfa", "H_rs", "H_variogram", "H_gph"]
for k in H_fields:
    n_present = sum(1 for c in cs if c.get(k) is not None and np.isfinite(c.get(k, float("nan"))))
    if n_present > 0:
        vals = np.array([c[k] for c in cs if c.get(k) is not None and np.isfinite(c.get(k, float("nan")))])
        print(f"  {k}: {n_present}/{len(cs)} populated  range [{vals.min():.3f}, {vals.max():.3f}]  median {np.median(vals):.3f}")
    else:
        print(f"  {k}: 0/{len(cs)} populated  ** WARNING **")

# Legacy H fields gone?
for k in ("H_whittle", "H_log_qv", "H_seg_sig"):
    n_present = sum(1 for c in cs if k in c)
    if n_present > 0:
        print(f"  {k}: STILL PRESENT in {n_present}/{len(cs)} records  ** WARNING (should be gone) **")
    else:
        print(f"  {k}: gone (good)")

# Structural CIR distribution
print()
for k in ("kappa0", "alpha_cir", "theta_cir", "xi_cir"):
    vals = [c.get(k) for c in cs if c.get(k) is not None]
    if vals:
        vals = np.array(vals)
        print(f"  {k}: n={len(vals)}  range [{vals.min():.4f}, {vals.max():.4f}]  median {np.median(vals):.4f}")

# 2020 + 2022 quarterly trajectory — to compare to the previous
# fully-broken 7.76x xi_cir swings
print()
print("  Structural updates by year (unique values only):")
prev = None
for c in cs:
    cur = (c.get("kappa0_structural"), c.get("alpha_cir_structural"),
           c.get("theta_cir"), c.get("xi_cir"))
    if cur != prev and cur[1] is not None:
        if "2020-01-01" <= c["date"] < "2021-01-01" or "2022-01-01" <= c["date"] < "2023-01-01":
            print(f"    {c['date']}: kappa0={cur[0]} alpha={cur[1]} theta={cur[2]} xi={cur[3]}")
        prev = cur
PYEOF

# ---------------------------------------------------------------------------
# 4. Tar the new calibration + the backup for download
# ---------------------------------------------------------------------------
TAR_NAME="equities_${PAIR}_calibrations_$(date +%Y%m%d_%H%M%S).tar.gz"
mkdir -p results/historical_v2
TAR_PATH="results/historical_v2/${TAR_NAME}"
echo ""
echo "[tar] writing ${TAR_PATH}"
tar czf "${TAR_PATH}" \
    "${CAL_PATH}" \
    $( [ -f "${BACKUP_PATH}" ] && echo "${BACKUP_PATH}" )
TAR_SIZE=$(stat -c '%s' "${TAR_PATH}")
echo "  tarball size: ${TAR_SIZE} bytes"

# ---------------------------------------------------------------------------
# 5. scp instructions
# ---------------------------------------------------------------------------
cat <<EOF

==============================================================================
 DOWNLOAD COMMAND (copy-paste on your local machine)
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} .

After download:
  tar xzf ${TAR_NAME}
  ls ${OUT_DIR}/${PAIR}/${FREQ}/
==============================================================================

EOF

echo "[eq-cal] completed $(date)"
