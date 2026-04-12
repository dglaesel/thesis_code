#!/bin/bash
# Comprehensive health check for all recent jobs.
# Run on LOGIN NODE.
#
# Usage: bash scripts/slurm/check_all_jobs.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

check_job () {
    local label="$1"
    local jobid="$2"

    echo ""
    echo "--- ${label} (job ${jobid}) ---"

    # Get per-task states
    local sacct_out
    sacct_out=$(sacct -j "${jobid}" --format=JobID,State,Elapsed,MaxRSS,ExitCode -n 2>/dev/null || true)

    if [ -z "$sacct_out" ]; then
        echo "  (no sacct data — job may not have started yet)"
        return
    fi

    # Count states (array subtasks only — contain _)
    local completed failed oom timeout cancelled running other
    completed=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "COMPLETED" || true)
    failed=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "FAILED" || true)
    oom=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "OUT_OF_MEMORY" || true)
    timeout=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "TIMEOUT" || true)
    cancelled=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "CANCELLED" || true)
    running=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep -c "RUNNING" || true)

    local total=$((completed + failed + oom + timeout + cancelled + running))
    echo "  COMPLETED: ${completed}  FAILED: ${failed}  OOM: ${oom}  TIMEOUT: ${timeout}  CANCELLED: ${cancelled}  RUNNING: ${running}  (total=${total})"

    if [ "$oom" -gt 0 ]; then
        echo "  ** OOM TASKS:"
        echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep "OUT_OF_MEMORY" | head -5 | sed 's/^/    /'
    fi

    if [ "$failed" -gt 0 ]; then
        echo "  ** FAILED TASKS:"
        echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep "FAILED" | head -5 | sed 's/^/    /'
    fi

    if [ "$timeout" -gt 0 ]; then
        echo "  ** TIMEOUT TASKS:"
        echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep "TIMEOUT" | head -5 | sed 's/^/    /'
    fi

    # Wall time stats for completed tasks
    if [ "$completed" -gt 0 ]; then
        echo "  Wall times (COMPLETED):"
        local fastest slowest
        fastest=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep "COMPLETED" | awk '{print $3}' | sort | head -1)
        slowest=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " | grep "COMPLETED" | awk '{print $3}' | sort | tail -1)
        echo "    fastest: ${fastest}   slowest: ${slowest}"
    fi

    # Memory stats for completed tasks
    if [ "$completed" -gt 0 ]; then
        echo "  MaxRSS (COMPLETED, from batch steps):"
        echo "$sacct_out" | grep -E "^${jobid}_[0-9]+\.b" | grep "COMPLETED" | awk '{print $4}' | sort -h | tail -3 | sed 's/^/    top3: /'
    fi
}

banner "JOB HEALTH CHECK — $(date)"

echo ""
echo "Current queue:"
squeue -u "$USER" --format="%.10i %.9P %.12j %.2t %.10M %.6D %R" 2>/dev/null | head -20

# Petroleum training
banner "PETROLEUM TRAINING"
check_job "pt-qm (petro qmax train)" "3914742"

# Equities training
banner "EQUITIES TRAINING"
check_job "eq-qm (equities qmax train)" "3917138"

# T2 sig alin
banner "T2 SIG ALIN"
check_job "t2-alin" "3916771"

# T2 sig adnn N=1
banner "T2 SIG ADNN N=1"
check_job "t2-adnn N=1" "3916772"

# T2 sig adnn N=2
banner "T2 SIG ADNN N=2"
check_job "t2-adnn N=2" "3916773"

# T2 sig adnn N=3
banner "T2 SIG ADNN N=3"
check_job "t2-adnn N=3" "3916774"

# T2 sig adnn N=4
banner "T2 SIG ADNN N=4"
check_job "t2-adnn N=4" "3916775"

# LSTM T1
banner "LSTM T1"
check_job "t1-lstm" "3916776"

# LSTM T2
banner "LSTM T2"
check_job "t2-lstm" "3916777"

banner "SUMMARY"
echo ""
echo "  If OOM > 0: increase --mem in the sbatch and resubmit failed tasks"
echo "  If TIMEOUT > 0: increase --time in the sbatch and resubmit"
echo "  If FAILED > 0: check .err logs for the first failed task"
echo ""
echo "[check-all] completed $(date)"
