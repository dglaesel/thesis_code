#!/bin/bash
#SBATCH --job-name=petcollect
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm/petcollect_%j.out
#SBATCH --error=results/slurm/petcollect_%j.err

# Bundle every canonical Chapter-9 petroleum artefact into a single tarball
# for local download.
#
# Submit:  sbatch scripts/slurm/collect_petro_canonical.sbatch
# After:   the .out file prints the exact scp command to run locally.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

mkdir -p results/slurm
TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${PROJECT_DIR}/results/historical/petroleum_canonical_${TS}"
TAR_PATH="${PROJECT_DIR}/petro_canonical_${TS}.tar.gz"

mkdir -p "${OUT_DIR}/logs"

echo "================================================================"
echo " PETROLEUM CANONICAL ARTEFACT COLLECTION"
echo " host=$(hostname)  date=$(date)"
echo " staging dir = ${OUT_DIR}"
echo " tarball     = ${TAR_PATH}"
echo "================================================================"

# ----------------------------------------------------------------------
# 1. Inputs the chapter cites (calibrations / grid / qmax / cointegration)
# ----------------------------------------------------------------------
echo
echo "== 1. Canonical inputs =="
for f in \
    results/historical/petroleum/calibrations.json \
    results/historical/petroleum/param_grid.json \
    results/historical/petroleum/qmax_result.json \
    results/historical/petroleum/cointegration.json \
    results/historical/petroleum/cointegration_yearly.csv \
    results/historical/petroleum/cointegration_monthly.csv \
    results/historical/petroleum/tasklist_qmax.txt
do
    if [ -f "$f" ]; then
        cp -v "$f" "${OUT_DIR}/"
    else
        echo "  MISSING: $f"
    fi
done

# ----------------------------------------------------------------------
# 2. Raw + adjusted hourly bars (the HO/RB data feeding the chapter)
# ----------------------------------------------------------------------
echo
echo "== 2. Hourly bars =="
mkdir -p "${OUT_DIR}/data"
for f in \
    data/historical/petroleum/hourly.csv \
    data/historical_adjusted/petroleum/hourly.csv
do
    if [ -f "$f" ]; then
        # Preserve unadjusted vs adjusted distinction in filename
        if echo "$f" | grep -q historical_adjusted; then
            cp -v "$f" "${OUT_DIR}/data/hourly_adjusted.csv"
        else
            cp -v "$f" "${OUT_DIR}/data/hourly_unadjusted.csv"
        fi
    else
        echo "  MISSING: $f"
    fi
done

# ----------------------------------------------------------------------
# 3. Provenance logs: grid-rebuild + audit + (optionally) eval logs
# ----------------------------------------------------------------------
echo
echo "== 3. Provenance logs =="
# Grid rebuild logs (any job that printed PETROLEUM GRID REBUILD)
for f in $(grep -lE 'PETROLEUM GRID REBUILD' results/slurm/*.out 2>/dev/null | head -10); do
    cp -v "$f" "${OUT_DIR}/logs/"
done
# Calibration audit logs
for f in $(ls results/slurm/petcal_audit_*.out 2>/dev/null | head -10); do
    cp -v "$f" "${OUT_DIR}/logs/"
done
# Recalibration pipeline logs (the FULL RECALIBRATION pipeline that produced
# the canonical calibrations.json)
for f in $(grep -lE 'FULL RECALIBRATION PIPELINE' results/slurm/*.out 2>/dev/null | head -5); do
    cp -v "$f" "${OUT_DIR}/logs/"
done

# ----------------------------------------------------------------------
# 4. md5 manifest for sanity checking after download
# ----------------------------------------------------------------------
echo
echo "== 4. md5 manifest =="
(cd "${OUT_DIR}" && find . -type f | sort | xargs md5sum) > "${OUT_DIR}/MD5SUMS"
echo "Wrote ${OUT_DIR}/MD5SUMS"

# ----------------------------------------------------------------------
# 5. Tar it up
# ----------------------------------------------------------------------
echo
echo "== 5. Tarball =="
tar -C "${PROJECT_DIR}/results/historical" -czf "${TAR_PATH}" "petroleum_canonical_${TS}"
ls -lh "${TAR_PATH}"
md5sum "${TAR_PATH}"

# Cleanup the staging dir (everything is in the tarball already)
rm -rf "${OUT_DIR}"

# ----------------------------------------------------------------------
# 6. Print the scp command to run locally
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo " READY TO DOWNLOAD"
echo "================================================================"
echo
echo "Run LOCALLY from thesis_claude/."
echo
echo "----------------------------------------------------------------"
echo " PowerShell (Windows default):"
echo "----------------------------------------------------------------"
cat <<EOF
scp ma_dglaesel@uc3.scc.kit.edu:${TAR_PATH} thesis_results\\petro_canonical_${TS}.tar.gz
New-Item -ItemType Directory -Force thesis_results\\15_petroleum_inputs | Out-Null
tar -xzf thesis_results\\petro_canonical_${TS}.tar.gz -C thesis_results\\15_petroleum_inputs --strip-components=1
Remove-Item thesis_results\\petro_canonical_${TS}.tar.gz
cd thesis_results\\15_petroleum_inputs
md5sum -c MD5SUMS
EOF
echo
echo "----------------------------------------------------------------"
echo " Git Bash (alternative — uses && short-circuit):"
echo "----------------------------------------------------------------"
cat <<EOF
scp ma_dglaesel@uc3.scc.kit.edu:${TAR_PATH} thesis_results/petro_canonical_${TS}.tar.gz \\
  && mkdir -p thesis_results/15_petroleum_inputs \\
  && tar -xzf thesis_results/petro_canonical_${TS}.tar.gz \\
       -C thesis_results/15_petroleum_inputs --strip-components=1 \\
  && rm thesis_results/petro_canonical_${TS}.tar.gz \\
  && cd thesis_results/15_petroleum_inputs \\
  && md5sum -c MD5SUMS
EOF
echo
echo "Expected md5 of canonical calibrations.json: 875933a48c36592c21bd3ef7292be6b5"
echo "Expected md5 of canonical param_grid.json:   27f853a933f30d1d6df5dc6ff1d6cee5"
echo
echo "================================================================"
