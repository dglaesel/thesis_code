#!/bin/bash
#SBATCH --job-name=hist-cal
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=results/slurm/hist_cal_%j.out
#SBATCH --error=results/slurm/hist_cal_%j.err

# Petroleum rolling-window calibration (April 2026 reset).
#
# Re-runs scripts/historical_calibrate.py from scratch. The output is
# written to results/historical/petroleum/calibrations.json (overwriting
# the existing file). The previous calibrations.json is BACKED UP first
# to calibrations.json.bak inside this script — restore from there if
# anything goes wrong.
#
# Changes baked into this run (vs the previous calibrations.json on disk):
#   1. Hurst (4 classical estimators only). Whittle, log_qv, seg_sig
#      were all dropped from historical_calibrate.py on 2026-04-12.
#      The 4 fields populated are H_dfa, H_rs, H_variogram, H_gph.
#   2. Spread mean-reversion (kappa0): exact OU MLE via the Gaussian
#      transition density. Replaces the previous AR(1)-OLS-plus-Andrews
#      median-unbiased chain.
#   3. CIR variance process (alpha_cir, theta_cir, xi_cir): exact MLE
#      via the noncentral chi-squared transition density. Replaces the
#      previous calibrate_cir_log_ou (multi-horizon AR on log-RV).
#
# Both new MLE functions are in scripts/historical_bias_corrections.py
# (calibrate_ou_mle_exact, calibrate_cir_mle_exact).
#
# Tarred output: results/historical_v2/petroleum_calibrations_<ts>.tar.gz
# scp instructions printed at the end.
#
# Usage:
#   sbatch scripts/slurm/historical_calibrate.sbatch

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

CAL_PATH="results/historical/petroleum/calibrations.json"
BACKUP_PATH="results/historical/petroleum/calibrations.json.bak_$(date +%Y%m%d_%H%M%S)"

echo "=============================================================================="
echo " Petroleum rolling-window calibration re-run"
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
echo "[run] python scripts/historical_calibrate.py --data-dir data/historical --out-dir results/historical"
python scripts/historical_calibrate.py \
    --data-dir data/historical \
    --out-dir results/historical

echo ""
echo "[run] calibration script finished at $(date)"

# ---------------------------------------------------------------------------
# 3. Sanity-check the new calibrations.json
# ---------------------------------------------------------------------------
echo ""
echo "[check] sanity-checking ${CAL_PATH}"
python - <<'PYEOF'
import json, sys, numpy as np
path = "results/historical/petroleum/calibrations.json"
with open(path) as f:
    d = json.load(f)
cs = d["calibrations"]
print(f"  n_calibrations:    {len(cs)}")
print(f"  date range:        {cs[0]['date']} -> {cs[-1]['date']}")
print(f"  metadata.kappa0_method: {d['calibration_metadata']['kappa0_method']}")
print(f"  metadata.alpha_cir_method: {d['calibration_metadata']['alpha_cir_method']}")
print(f"  metadata.h_estimators: {d['calibration_metadata'].get('h_estimators', '???')}")

# Check that the 4 classical H estimators are populated
print()
H_fields = ["H_dfa", "H_rs", "H_variogram", "H_gph"]
for k in H_fields:
    n_present = sum(1 for c in cs if c.get(k) is not None and np.isfinite(c.get(k, float("nan"))))
    if n_present > 0:
        vals = np.array([c[k] for c in cs if c.get(k) is not None and np.isfinite(c.get(k, float("nan")))])
        print(f"  {k}: {n_present}/{len(cs)} populated  range [{vals.min():.3f}, {vals.max():.3f}]  median {np.median(vals):.3f}")
    else:
        print(f"  {k}: 0/{len(cs)} populated  ** WARNING **")

# Check that legacy H fields are GONE
for k in ("H_whittle", "H_log_qv", "H_seg_sig"):
    n_present = sum(1 for c in cs if k in c)
    if n_present > 0:
        print(f"  {k}: STILL PRESENT in {n_present}/{len(cs)} records  ** WARNING (should be gone) **")
    else:
        print(f"  {k}: gone (good)")

# Check structural CIR (the parameters that were unstable in 2022)
print()
for k in ("kappa0", "alpha_cir", "theta_cir", "xi_cir"):
    vals = [c.get(k) for c in cs if c.get(k) is not None]
    vals = np.array(vals)
    print(f"  {k}: n={len(vals)}  range [{vals.min():.4f}, {vals.max():.4f}]  median {np.median(vals):.4f}")

# Compare 2022 quarterly trajectory (the swings we're trying to fix)
print()
print("  2022 structural updates (to inspect MoM-vs-MLE swings):")
prev = None
for c in cs:
    if c["date"] >= "2022-01-01" and c["date"] < "2023-01-01":
        cur = (c.get("kappa0_structural"), c.get("alpha_cir_structural"),
               c.get("theta_cir"), c.get("xi_cir"))
        if cur != prev:
            print(f"    {c['date']}: kappa0={cur[0]} alpha={cur[1]} theta={cur[2]} xi={cur[3]}")
            prev = cur
PYEOF

# ---------------------------------------------------------------------------
# 4. Tar the new calibration + the backup for download
# ---------------------------------------------------------------------------
TAR_NAME="petroleum_calibrations_$(date +%Y%m%d_%H%M%S).tar.gz"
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
  ls results/historical/petroleum/
==============================================================================

EOF

echo "[hist-cal] completed $(date)"
