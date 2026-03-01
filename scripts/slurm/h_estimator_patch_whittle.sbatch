#!/bin/bash
#SBATCH --job-name=h-whittle
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/h_estimator_whittle_%j.out
#SBATCH --error=results/slurm/h_estimator_whittle_%j.err

# Patch existing h_estimator npz files with Whittle estimates,
# then re-run the aggregate analysis.
# ~25s per H value × 97 = ~40 min, plus ~1 min aggregate.

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

mkdir -p results/slurm

DATADIR=${DATADIR:-results/h_estimator}

echo "[whittle-patch] Patching npz files in ${DATADIR}"
python scripts/h_estimator_patch_whittle.py --datadir "${DATADIR}"

echo "[whittle-patch] Re-running aggregate analysis"
python scripts/h_estimator_aggregate.py --datadir "${DATADIR}" --outdir "${DATADIR}"

echo "[whittle-patch] Done"
