#!/bin/bash
#SBATCH --job-name=eqm-rerun
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/eqm_pre_rerun_%j.out
#SBATCH --error=results/slurm/eqm_pre_rerun_%j.err

# Walltime history: was 1h, bumped to 4h on 2026-04-11 after observing
# that Lustre stalls on python startup can take 1-3 hours before the
# process unblocks (LSTM tasks 10/16/17 finished in 4h/2h24/2h15 with
# only 1h15 of actual CPU time each — the rest was blocked I/O).
# A successful unstuck task finishes in ~18 min, so 4h gives ~3.5 h of
# stall headroom which covers every observed stall so far.

# Same-node startup race history (2026-04-10 to 2026-04-11):
# Multiple python processes starting simultaneously on the same node hang
# during numpy/iisignature import (race on /pfs/work9 .pyc cache writes
# and/or first-import C-extension setup). Observed 4+ times across 3
# different nodes (uc3n002, uc3n005, uc3n059). Signature: bash banner
# present, NO python output, file not growing, CPU=0 for hours.
#
# Defense applied here = OPTION A + OPTION C combined:
#   A) PYTHONDONTWRITEBYTECODE=1 (set below) disables .pyc writes to the
#      shared filesystem, eliminating the most likely race source.
#   B) The auto_repair_equities_precompute.sh orchestrator submits each
#      one-shot rerun with --begin=now+45*N so SLURM cannot start two
#      reruns at the same instant. The temporal stagger gives the first
#      task time to clear its python startup before the next one begins.
# Combined cost: ~2 lines, no extra CPU. If A+C ever fails, fall back to
# #SBATCH --exclusive (whole node per job).

# Equities Q-MAX precompute - one-shot rerun for a SINGLE (gp_idx, seed) task.
#
# Reads IDX, H, SEED from environment variables passed via --export=ALL,...
# This is intentionally NOT an array job: rerun_equities_qmax_missing.sh
# submits one of these per missing task so each task gets its OWN SLURM
# allocation (and therefore almost certainly its own node), so the rerun
# tasks (a) run in parallel and (b) cannot share a same-node startup window.
#
# Differences from equities_qmax_precompute.sbatch:
#   - No --array; one task per job submission.
#   - Walltime 4h (vs 2h). Successful unstuck tasks finish in ~18 min,
#     so 4h gives ~3.5h of stall headroom for the Lustre slowdown that
#     blocks python startup intermittently (see header comment above).
#   - Output names use eqm_pre_rerun_%j.* so they don't collide with the
#     original eqm_pre_* logs in results/slurm/.
#   - Reads IDX/H/SEED from env vars instead of a tasklist line.
#
# DO NOT submit this directly. Use rerun_equities_qmax_missing.sh, which:
#   1. detects which (gp, seed) tuples are missing from the feature dir,
#   2. submits one of these per missing task with --export=ALL,IDX=...,H=...,SEED=...,
#   3. chains the training job via --dependency=afterok:JOB1:JOB2:...
#
# Manual one-off invocation (debugging only):
#   sbatch --export=ALL,IDX=000,H=0.482863,SEED=0 \
#          scripts/slurm/equities_qmax_precompute_rerun.sbatch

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
# Disable .pyc writes — eliminates the __pycache__ write race on Lustre
# that causes simultaneous python startups to deadlock on /pfs/work9.
# Combined with the orchestrator's --begin temporal stagger, this is the
# A+C defense against the same-node startup race (see header comment).
export PYTHONDONTWRITEBYTECODE=1

# Validate required env vars
if [ -z "${IDX:-}" ] || [ -z "${H:-}" ] || [ -z "${SEED:-}" ]; then
    echo "ERROR: this sbatch requires IDX, H, SEED via --export."
    echo "  Example: sbatch --export=ALL,IDX=000,H=0.482863,SEED=0 \\"
    echo "                  scripts/slurm/equities_qmax_precompute_rerun.sbatch"
    exit 1
fi

CONFIG_DIR="config/equities_qmax_configs"
CONFIG="${CONFIG_DIR}/gp_${IDX}.yaml"
WINDOWS="12,26,130"
LEVEL=L1
INTEGRATOR=exact

if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: ${CONFIG} not found. Run equities_qmax_setup.sbatch first."
    exit 1
fi

echo "============================================"
echo " eqm-pre RERUN (single)  gp_${IDX}  H=${H}  seed=${SEED}"
echo " job_id=${SLURM_JOB_ID}"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

python scripts/phase2_precompute.py \
    --config "${CONFIG}" \
    --tier T2 --level "${LEVEL}" \
    --integrator "${INTEGRATOR}" \
    --H "${H}" --seed "${SEED}" \
    --windows "${WINDOWS}" \
    --run-id "eq_vma_qm_gp${IDX}" \
    --force

echo "[eqm-pre rerun] gp_${IDX} seed=${SEED} completed $(date)"
