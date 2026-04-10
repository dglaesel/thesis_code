#!/bin/bash
# Detect missing equities Q-MAX precompute tasks and resubmit ONLY those, then
# chain the training job behind ALL of the rerun jobs.
#
# Strategy: each missing (gp_idx, seed) task is submitted as a SEPARATE one-shot
# sbatch job. This is intentional:
#   - Each job is its own SLURM allocation, so the scheduler will (almost
#     certainly) place each one on a different node. The original 3904830
#     failure was 3 simultaneous tasks landing on uc3n002 with CPU=0 for 2h.
#     Separate allocations eliminate same-node startup contention by design.
#   - The N rerun jobs run in parallel, so total wall is ~18 min instead of
#     N * 18 min (which is what an --array=...%1 serial rerun would give).
#   - The training is chained with --dependency=afterok:JOB1:JOB2:...:JOBN, so
#     it starts only after every rerun job has finished successfully (same
#     guarantee as the original launcher's --dependency=afterok against the
#     array job).
#
# Detection: scan results/equities/V_MA/features/ for completed (gp_idx, seed)
# tuples (presence of pool_Z_fp32.npy under any H_* subdir). Anything in the
# original tasklist that has no corresponding feature file is missing.
#
# Usage:
#   bash scripts/slurm/rerun_equities_qmax_missing.sh
#
# Run this AFTER the main precompute (3904830) has finished and you've seen
# that some tasks failed. The launcher prints the missing-task list before
# submitting so you can verify it matches what check_jobs_detail.sh reported.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEATURE_ROOT="results/equities/V_MA/features"
TASKLIST_FULL="config/equities_qmax_precompute_tasklist.txt"

if [ ! -f "${TASKLIST_FULL}" ]; then
    echo "ERROR: ${TASKLIST_FULL} not found."
    echo "Run scripts/slurm/equities_qmax_setup.sbatch first to generate"
    echo "the original tasklist and per-grid-point configs."
    exit 1
fi

if [ ! -d "${FEATURE_ROOT}" ]; then
    echo "ERROR: feature directory ${FEATURE_ROOT} not found."
    exit 1
fi

echo "============================================"
echo " Equities Q-MAX rerun launcher  $(date)"
echo "============================================"
echo ""
echo "Scanning ${FEATURE_ROOT} for completed (gp_idx, seed) tasks..."

# Build the list of missing (idx, h, seed) tuples by walking the original
# tasklist and checking the filesystem.
MISSING=()
N_TOTAL=0
while IFS= read -r line; do
    [ -z "$line" ] && continue
    idx=$(echo "$line" | awk '{print $1}')
    h=$(echo "$line" | awk '{print $2}')
    seed=$(echo "$line" | awk '{print $3}')
    N_TOTAL=$(( N_TOTAL + 1 ))

    # A successful task writes pool_Z_fp32.npy under
    # ${FEATURE_ROOT}/eq_vma_qm_gp${idx}/tier_T2/level_L1/H_*/seed_${seed}/integrator_exact/
    # We glob across H_* because the H tag in the path encodes the float, but
    # the (idx, seed) pair is what uniquely identifies the task.
    if ls "${FEATURE_ROOT}/eq_vma_qm_gp${idx}/tier_T2/level_L1/H_"*"/seed_${seed}/integrator_exact/pool_Z_fp32.npy" >/dev/null 2>&1; then
        continue
    fi
    MISSING+=("${idx} ${h} ${seed}")
done < "${TASKLIST_FULL}"

N_MISSING=${#MISSING[@]}
echo ""
echo "Total tasks in original tasklist: ${N_TOTAL}"
echo "Already completed:                $(( N_TOTAL - N_MISSING ))"
echo "Missing (need rerun):             ${N_MISSING}"
echo ""

if [ "${N_MISSING}" -eq 0 ]; then
    echo "All precompute tasks already on disk."
    echo "Submitting training job directly (no precompute dependency needed)..."
    echo ""
    JOB_TRAIN=$(sbatch --parsable scripts/slurm/equities_qmax_train.sbatch)
    echo "Training submitted: ${JOB_TRAIN}"
    echo ""
    echo "Reminder: the dead 3904831 (DependencyNeverSatisfied from the previous"
    echo "chain) is harmless but you can scancel it to keep the queue clean:"
    echo "  scancel 3904831"
    echo ""
    echo "Monitor: squeue -u \$USER"
    exit 0
fi

echo "Missing tasks:"
for row in "${MISSING[@]}"; do
    echo "  ${row}"
done
echo ""

# Submit one one-shot sbatch per missing task. Each is a separate SLURM
# allocation, so the scheduler will place each on its own node. Distinct
# --job-name values make squeue output readable (eqr-gp000-s0, eqr-gp000-s1, ...).
JOB_IDS=()
echo "Submitting ${N_MISSING} parallel rerun jobs..."
for row in "${MISSING[@]}"; do
    idx=$(echo "$row" | awk '{print $1}')
    h=$(echo "$row" | awk '{print $2}')
    seed=$(echo "$row" | awk '{print $3}')
    job_id=$(sbatch --parsable \
        --job-name="eqr-gp${idx}-s${seed}" \
        --export=ALL,IDX="${idx}",H="${h}",SEED="${seed}" \
        scripts/slurm/equities_qmax_precompute_rerun.sbatch)
    JOB_IDS+=("${job_id}")
    echo "  gp_${idx} seed=${seed}  ->  job ${job_id}"
done

# Build the colon-separated dependency list for the training job.
DEP_LIST=$(IFS=:; echo "${JOB_IDS[*]}")
echo ""
echo "Training will depend on: afterok:${DEP_LIST}"

JOB_TRAIN=$(sbatch --parsable \
    --dependency=afterok:${DEP_LIST} \
    scripts/slurm/equities_qmax_train.sbatch)
echo "Training submitted:      ${JOB_TRAIN}"
echo "  (starts after all ${N_MISSING} rerun jobs complete successfully)"
echo ""
echo "Reminder: the dead 3904831 (DependencyNeverSatisfied from the previous"
echo "chain) is harmless but you can scancel it to keep the queue clean:"
echo "  scancel 3904831"
echo ""
echo "Estimated wall for the rerun precompute (parallel): ~18-25 min"
echo "Monitor: squeue -u \$USER"
