#!/bin/bash
#SBATCH --job-name=restore-rv
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=results/slurm/restore_rv_%j.out
#SBATCH --error=results/slurm/restore_rv_%j.err

# Restore petroleum data/historical/petroleum/daily_rv.csv from the most
# recent .bak_<timestamp> snapshot.
#
# Why: the failed TSRV recompute job (3912066) overwrote daily_rv.csv with
# numerically worse content (rho_1 dropped from 0.45 to 0.27). The original
# file was backed up to daily_rv.csv.bak_<ts> by recompute_daily_rv_tsrv.py
# before overwrite. This script picks the LATEST such backup and copies it
# back over daily_rv.csv. Idempotent: running twice does nothing harmful.
#
# Equities daily_rv.csv was NOT touched by the failed job (it crashed on
# the ts_et bug before writing), so this script only handles petroleum.
#
# Usage:
#   sbatch scripts/slurm/restore_petro_daily_rv.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

RV_DIR="data/historical/petroleum"
RV_PATH="${RV_DIR}/daily_rv.csv"

echo "=============================================================================="
echo " Restore petroleum daily_rv.csv from latest backup"
echo " node     = $(hostname)"
echo " started  = $(date)"
echo " project  = ${PROJECT_DIR}"
echo "=============================================================================="

if [ ! -d "${RV_DIR}" ]; then
    echo "[error] directory ${RV_DIR} does not exist"
    exit 2
fi

# ---------------------------------------------------------------------------
# Find the most recent .bak_* (sorted by mtime, newest first)
# ---------------------------------------------------------------------------
LATEST_BAK=$(ls -1t "${RV_DIR}"/daily_rv.csv.bak_* 2>/dev/null | head -n 1 || true)

if [ -z "${LATEST_BAK}" ]; then
    echo "[error] no daily_rv.csv.bak_* found in ${RV_DIR}"
    echo ""
    echo "  Available files:"
    ls -la "${RV_DIR}/" | grep -E "(daily_rv|\.bak)" || echo "    (none)"
    exit 3
fi

echo "[scan] available backups (newest first):"
ls -lt "${RV_DIR}"/daily_rv.csv.bak_* 2>/dev/null | head -n 10 | awk '{print "    " $0}'
echo ""
echo "[pick] latest backup: ${LATEST_BAK}"

BAK_SIZE=$(stat -c '%s' "${LATEST_BAK}")
BAK_MTIME=$(stat -c '%y' "${LATEST_BAK}")
echo "       size:  ${BAK_SIZE} bytes"
echo "       mtime: ${BAK_MTIME}"

# ---------------------------------------------------------------------------
# Save the (broken) current file as .pre_restore_<ts> before overwriting,
# so this restore is itself reversible.
# ---------------------------------------------------------------------------
if [ -f "${RV_PATH}" ]; then
    PRE_RESTORE="${RV_PATH}.pre_restore_$(date +%Y%m%d_%H%M%S)"
    cp -p "${RV_PATH}" "${PRE_RESTORE}"
    PRE_SIZE=$(stat -c '%s' "${PRE_RESTORE}")
    echo ""
    echo "[snapshot] current daily_rv.csv -> ${PRE_RESTORE} (${PRE_SIZE} bytes)"
fi

# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------
cp -p "${LATEST_BAK}" "${RV_PATH}"
NEW_SIZE=$(stat -c '%s' "${RV_PATH}")
echo ""
echo "[restore] ${LATEST_BAK} -> ${RV_PATH} (${NEW_SIZE} bytes)"

# ---------------------------------------------------------------------------
# Verify columns + lag-1 autocorrelation of the restored file
# ---------------------------------------------------------------------------
echo ""
echo "[verify] inspecting restored daily_rv.csv"
RV_PATH_FOR_CHECK="${RV_PATH}" python - <<'PYEOF'
import os, numpy as np, pandas as pd
path = os.environ["RV_PATH_FOR_CHECK"]
df = pd.read_csv(path)
print(f"  rows:    {len(df)}")
print(f"  columns: {list(df.columns)}")
for col in df.columns:
    if col.startswith("rv_"):
        x = df[col].dropna().values
        if len(x) > 50:
            mean = float(np.mean(x))
            std = float(np.std(x))
            x0, x1 = x[:-1], x[1:]
            x0c = x0 - x0.mean(); x1c = x1 - x1.mean()
            denom = float(np.sqrt((x0c**2).sum() * (x1c**2).sum()))
            rho1 = float((x0c * x1c).sum() / denom) if denom > 0 else float("nan")
            print(f"    {col}: n={len(x)}  mean={mean:.6f}  std={std:.6f}  rho_1={rho1:.4f}")
PYEOF

echo ""
echo "[restore-rv] completed $(date)"
