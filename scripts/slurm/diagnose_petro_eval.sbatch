#!/bin/bash
#SBATCH --job-name=diag-pt-eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm/diag_petro_eval_%j.out
#SBATCH --error=results/slurm/diag_petro_eval_%j.err

# Diagnostic wrapper for scripts/diagnose_petro_eval.py.
#
# Runs the 6-section deep dive into the SignaturePolicyStrategy=0 bug
# observed in job 3906934 (April petro eval). All output goes into the
# .out file — no other side effects, no file writes outside results/slurm.
#
# Read-only. Does NOT touch any policy, feature, or eval JSON file.
#
# Usage:
#   sbatch scripts/slurm/diagnose_petro_eval.sbatch
#
# After completion:
#   less results/slurm/diag_petro_eval_<jobid>.out
#   # or copy the whole file to your local box for sharing:
#   scp ma_dglaesel@uc3.scc.kit.edu:<project_dir>/results/slurm/diag_petro_eval_<jobid>.out .

set -uo pipefail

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

echo "=============================================================================="
echo " DIAGNOSE PETRO EVAL  (signature policy returns all zeros)"
echo " node    = $(hostname)"
echo " started = $(date)"
echo " project = ${PROJECT_DIR}"
echo "=============================================================================="
echo ""

python scripts/diagnose_petro_eval.py

RC=$?
echo ""
echo "=============================================================================="
echo " diagnose_petro_eval.py exit code: ${RC}"
echo " finished = $(date)"
echo "=============================================================================="
exit ${RC}
