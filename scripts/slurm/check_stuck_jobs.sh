#!/bin/bash
# Check if long-running jobs are making progress or stuck.
# Looks at .out file modification times and last training epoch printed.
# Usage: bash scripts/slurm/check_stuck_jobs.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " STUCK JOB ANALYSIS — $(date)"
echo "============================================================"

check_progress () {
    local label="$1" pattern="$2"
    echo ""
    echo "--- ${label} ---"
    for f in $(ls -t ${pattern} 2>/dev/null | head -10); do
        local task=$(echo "$f" | grep -oP '_\K[0-9]+(?=\.out)')
        local mtime=$(stat -c '%Y' "$f" 2>/dev/null)
        local now=$(date +%s)
        local age_s=$((now - mtime))
        local age_m=$((age_s / 60))

        # Get last epoch line
        local last_epoch=$(grep -oP 'epoch=\K[0-9]+' "$f" 2>/dev/null | tail -1)
        local last_line=$(tail -1 "$f" 2>/dev/null)

        # Check file size
        local size=$(stat -c '%s' "$f" 2>/dev/null)

        echo "  task ${task}: last modified ${age_m}m ago, size=${size}B"
        if [ -n "$last_epoch" ]; then
            echo "    last epoch: ${last_epoch}"
        fi
        echo "    last line: ${last_line:0:120}"
    done
}

echo ""
echo "=== LSTM T1 (expect ~4-5h, running 17h+) ==="
check_progress "LSTM T1 (3919077)" "results/slurm/lstm_t1_3919077_*.out"

echo ""
echo "=== LSTM T2 (expect ~4-5h, running 17h+) ==="
check_progress "LSTM T2 (3919078)" "results/slurm/lstm_t2_3919078_*.out"

echo ""
echo "=== T2 adnn N=3 on uc3n062 (running 22h+, wall=24h) ==="
check_progress "adnn N=3 (3916774)" "results/slurm/adnn_3916774_*.out"

echo ""
echo "=== Completed LSTM T1 tasks (for wall time reference) ==="
for f in results/slurm/lstm_t1_3919077_*.out; do
    if grep -q "completed" "$f" 2>/dev/null; then
        task=$(echo "$f" | grep -oP '_\K[0-9]+(?=\.out)')
        wall=$(grep "Wall-clock" "$f" 2>/dev/null | awk '{print $NF}')
        echo "  task ${task}: ${wall}"
    fi
done 2>/dev/null

echo ""
echo "=== Completed LSTM T2 tasks ==="
for f in results/slurm/lstm_t2_3919078_*.out; do
    if grep -q "completed" "$f" 2>/dev/null; then
        task=$(echo "$f" | grep -oP '_\K[0-9]+(?=\.out)')
        wall=$(grep "Wall-clock" "$f" 2>/dev/null | awk '{print $NF}')
        echo "  task ${task}: ${wall}"
    fi
done 2>/dev/null

echo ""
echo "[stuck-check] $(date)"
