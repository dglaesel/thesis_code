#!/bin/bash
# Verify tier2 adnn results are complete, tar them, print scp command.
# Run interactively on HPC:
#   bash scripts/slurm/tar_tier2_adnn.sh
set -euo pipefail

RUN=20260301_141024
BASE="results/phase2/runs/${RUN}/tier_T2/level_L1"
DEST="results"
TAR_NAME="tier2_adnn_${RUN}.tar.gz"

H_LIST="0p125 0p25 0p375 0p5 0p75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"
EXPECTED=100

echo "=== Tier 2 Adnn Verification ==="
echo "RUN_ID: ${RUN}"
echo "BASE:   ${BASE}"
echo ""

COUNT=0
MISSING=""
for H in $H_LIST; do
  for N in $N_LIST; do
    for S in $SEED_LIST; do
      SFILE="${BASE}/H_${H}/seed_${S}/integrator_exact/N_${N}/arch_adnn/summary.json"
      if [ -f "$SFILE" ]; then
        COUNT=$((COUNT + 1))
      else
        MISSING="${MISSING}  ${SFILE}\n"
      fi
    done
  done
done

echo "  adnn summary.json: ${COUNT}/${EXPECTED}"

if [ -n "$MISSING" ]; then
  echo ""
  echo "--- Missing ---"
  echo -e "$MISSING"
fi

if [ "$COUNT" -ne "$EXPECTED" ]; then
  echo ""
  echo "ERROR: Expected ${EXPECTED}, found ${COUNT}. Aborting tar."
  exit 1
fi

# --- Tar (exclude pathwise + alin) ---
echo ""
echo "=== Creating tar archive ==="
tar czf "${DEST}/${TAR_NAME}" \
    --exclude='pathwise' \
    --exclude='arch_alin' \
    -C "results/phase2/runs/${RUN}" tier_T2

SIZE=$(du -h "${DEST}/${TAR_NAME}" | cut -f1)
NSUMMARY=$(tar tzf "${DEST}/${TAR_NAME}" | grep -c summary.json || true)
echo "  ${DEST}/${TAR_NAME}  (${SIZE}, ${NSUMMARY} summary.json)"

# --- Also collect CSV (updates the combined CSV) ---
echo ""
echo "=== Collecting summary CSV ==="
bash scripts/slurm/collect_tier2_results.sh "${RUN}" 2>&1 || true

# --- Print scp command ---
echo ""
echo "=== SCP commands (run on LOCAL machine) ==="
echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical/${DEST}/${TAR_NAME} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\06032026\\"
echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical/results/tier2_results_summary_${RUN}.csv C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\06032026\\"
