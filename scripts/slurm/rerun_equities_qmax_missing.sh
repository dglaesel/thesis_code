#!/bin/bash
# Detect missing equities Q-MAX precompute tasks by inspecting SLURM job states
# from a previous precompute submission, then resubmit ONLY the failed tasks
# as separate parallel one-shot jobs and chain the training behind them.
#
# Why SLURM state instead of a filesystem scan:
#   The feature directory results/equities/V_MA/features/ may contain STALE
#   pool_Z_fp32.npy files from earlier failed attempts (e.g. 3889858, 3898591).
#   A filesystem-only scan incorrectly reports those tasks as "done" because
#   the file exists, even though the latest run actually timed out for them.
#   SLURM job state is the source of truth: if a task in the latest run has
#   State != COMPLETED, it didn't finish, regardless of what's on disk.
#
# Why one job per task instead of an array:
#   Each missing task is submitted as its OWN sbatch (not an array element).
#   This makes SLURM allocate each one independently, so they almost always
#   land on DIFFERENT nodes. The original 3904830 failure was 3 tasks landing
#   on uc3n002 simultaneously and all hanging at startup with CPU=0 for 2h.
#   Separate allocations eliminate that pattern by design, AND let the rerun
#   tasks run in parallel (~18 min total instead of N x 18 min serial).
#
# Usage:
#   bash scripts/slurm/rerun_equities_qmax_missing.sh           # auto-detect latest job
#   bash scripts/slurm/rerun_equities_qmax_missing.sh 3904830   # explicit JOBID
#
# Run this AFTER the main precompute (e.g. 3904830) has finished and you've
# seen that some tasks failed. The launcher prints the missing-task list
# BEFORE submitting anything so you can verify it matches what
# check_jobs_detail.sh reported. No sbatch calls happen until after that
# print, so Ctrl-C is safe up to that point.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TASKLIST_FULL="config/equities_qmax_precompute_tasklist.txt"

if [ ! -f "${TASKLIST_FULL}" ]; then
    echo "ERROR: ${TASKLIST_FULL} not found."
    echo "Run scripts/slurm/equities_qmax_setup.sbatch first."
    exit 1
fi

# Determine which precompute job to scan. If no arg given, auto-detect the
# highest-numbered eqm_pre_*.out (excluding our own _rerun_ outputs).
JOBID="${1:-}"
if [ -z "$JOBID" ]; then
    JOBID=$(ls results/slurm/eqm_pre_*.out 2>/dev/null \
        | grep -v rerun \
        | sed 's|.*eqm_pre_||' \
        | awk -F_ '{print $1}' \
        | sort -un \
        | tail -1)
    if [ -z "$JOBID" ]; then
        echo "ERROR: no eqm_pre_*.out files found in results/slurm/"
        echo "Provide a JOBID explicitly:"
        echo "  bash scripts/slurm/rerun_equities_qmax_missing.sh <JOBID>"
        exit 1
    fi
    echo "Auto-detected latest equities precompute job: ${JOBID}"
fi

echo "============================================"
echo " Equities Q-MAX rerun launcher  $(date)"
echo " Source job: ${JOBID}"
echo "============================================"
echo ""

# Sanity: verify there are .out files for this job
N_OUT=$(ls results/slurm/eqm_pre_${JOBID}_*.out 2>/dev/null | wc -l)
if [ "$N_OUT" -eq 0 ]; then
    echo "ERROR: no results/slurm/eqm_pre_${JOBID}_*.out files found."
    exit 1
fi
echo "Found ${N_OUT} .out files from job ${JOBID}"
echo ""

# Walk the .out files and collect any task that didn't reach State: COMPLETED.
# Use a "|"-delimited entry per missing task: "<tasklist_line>|<array_tid>|<state>"
# so we keep the array task ID and state for the verification print without
# losing the (idx, h, seed) values from the tasklist row.
MISSING=()
N_COMPLETED=0
for f in results/slurm/eqm_pre_${JOBID}_*.out; do
    [ -f "$f" ] || continue
    state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
    if [ "$state" = "COMPLETED" ]; then
        N_COMPLETED=$(( N_COMPLETED + 1 ))
        continue
    fi
    # Non-COMPLETED state (FAILED, TIMEOUT, OUT_OF_MEMORY, or empty/unknown)
    tid=$(basename "$f" .out | sed "s/eqm_pre_${JOBID}_//")
    line=$(sed -n "$((tid + 1))p" "${TASKLIST_FULL}")
    if [ -z "$line" ]; then
        echo "WARNING: array task ${tid} has no corresponding tasklist row, skipping"
        continue
    fi
    MISSING+=("${line}|${tid}|${state:-UNKNOWN}")
done

N_MISSING=${#MISSING[@]}
echo "Tasks COMPLETED: ${N_COMPLETED}"
echo "Tasks to rerun:  ${N_MISSING}"
echo ""

if [ "${N_MISSING}" -eq 0 ]; then
    echo "All tasks in job ${JOBID} completed successfully."
    echo "Submitting training job directly (no precompute dependency needed)..."
    echo ""
    JOB_TRAIN=$(sbatch --parsable scripts/slurm/equities_qmax_train.sbatch)
    echo "Training submitted: ${JOB_TRAIN}"
    echo ""
    echo "Reminder: scancel any leftover DependencyNeverSatisfied jobs:"
    echo "  squeue -u \$USER  # to identify them"
    echo "Monitor: squeue -u \$USER"
    exit 0
fi

echo "Missing tasks (from job ${JOBID}):"
printf "  %-10s  %-10s  %-6s  %-15s  %s\n" "array_task" "idx" "seed" "state" "H"
for entry in "${MISSING[@]}"; do
    line=$(echo "$entry" | awk -F'|' '{print $1}')
    tid=$(echo "$entry" | awk -F'|' '{print $2}')
    state=$(echo "$entry" | awk -F'|' '{print $3}')
    idx=$(echo "$line" | awk '{print $1}')
    h=$(echo "$line" | awk '{print $2}')
    seed=$(echo "$line" | awk '{print $3}')
    printf "  %-10s  gp_%-7s  %-6s  %-15s  %s\n" "$tid" "$idx" "$seed" "$state" "$h"
done
echo ""

# Submit one one-shot sbatch per missing task. Each is a separate SLURM
# allocation, so the scheduler will place each on its own node. Distinct
# --job-name values make squeue output readable (eqr-gp000-s0, eqr-gp000-s1, ...).
JOB_IDS=()
echo "Submitting ${N_MISSING} parallel rerun jobs..."
for entry in "${MISSING[@]}"; do
    line=$(echo "$entry" | awk -F'|' '{print $1}')
    idx=$(echo "$line" | awk '{print $1}')
    h=$(echo "$line" | awk '{print $2}')
    seed=$(echo "$line" | awk '{print $3}')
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
