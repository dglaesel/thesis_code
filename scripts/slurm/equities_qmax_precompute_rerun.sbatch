#!/bin/bash
#SBATCH --job-name=eqm-rerun
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=uc3n002
#SBATCH --output=results/slurm/eqm_pre_rerun_%j.out
#SBATCH --error=results/slurm/eqm_pre_rerun_%j.err

# NOTE on --exclude=uc3n002:
# The original 3904830 array job had 3 simultaneous gp_000 tasks land on
# uc3n002 and hang at startup with CPU=0 for 2 hours, ultimately leaving the
# feature directory with mixed-mtime files from two different runs. When the
# auto-repair orchestrator submitted 3 fresh reruns (3906553/4/5) as separate
# sbatch jobs to get them onto different nodes, SLURM bin-packed all three
# back onto uc3n002 anyway because it had the most free slots. Excluding the
# suspect node forces SLURM to pick a different allocation. If uc3n002 turns
# out to be fine, the cost is one less node available — minimal impact.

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
#   - Walltime 1h (vs 2h). Successful tasks finish in ~18 min, this gives
#     ~3x headroom and surfaces a hang in 1h instead of 2h.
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
