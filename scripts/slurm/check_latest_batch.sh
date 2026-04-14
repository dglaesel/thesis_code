#!/bin/bash
# Check ALL jobs from the latest submission batch (1404).
# Usage: bash scripts/slurm/check_latest_batch.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " LATEST BATCH CHECK — $(date)"
echo "============================================================"

check () {
    local label="$1" jobid="$2" logprefix="$3"
    echo ""
    echo "--- ${label} (${jobid}) ---"
    local tasks=$(sacct -j "${jobid}" --format=JobID%-20,State%-15,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | grep -E "^${jobid}[_ ]" || true)
    # For non-array jobs, also check without underscore
    if [ -z "$tasks" ]; then
        tasks=$(sacct -j "${jobid}" --format=JobID%-20,State%-15,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | head -3 || true)
    fi
    [ -z "$tasks" ] && { echo "  (no sacct data)"; return; }

    local completed=$(echo "$tasks" | grep -c COMPLETED || true)
    local failed=$(echo "$tasks" | grep -c FAILED || true)
    local oom=$(echo "$tasks" | grep -c "OUT_OF_ME" || true)
    local timeout=$(echo "$tasks" | grep -c TIMEOUT || true)
    local running=$(echo "$tasks" | grep -c RUNNING || true)
    echo "  OK:${completed}  FAIL:${failed}  OOM:${oom}  TIMEOUT:${timeout}  RUN:${running}"

    # Show errors
    for state in "OUT_OF_ME" "TIMEOUT" "FAILED"; do
        local bad=$(echo "$tasks" | grep "$state" | head -2 || true)
        [ -z "$bad" ] && continue
        echo "  ${state}:"
        echo "$bad" | while read -r line; do
            local tid=$(echo "$line" | awk '{print $1}')
            # Extract task number for array jobs
            local tnum=$(echo "$tid" | grep -oP '_\K[0-9]+' || echo "")
            local errfile=""
            if [ -n "$tnum" ]; then
                errfile="results/slurm/${logprefix}_${jobid}_${tnum}.err"
            else
                errfile="results/slurm/${logprefix}_${jobid}.err"
            fi
            echo "    $line"
            if [ -f "$errfile" ] && [ -s "$errfile" ]; then
                echo "    .err (last 5 lines):"
                tail -5 "$errfile" | sed 's/^/      /'
            fi
            # Also check .out for last useful line
            local outfile=""
            if [ -n "$tnum" ]; then
                outfile="results/slurm/${logprefix}_${jobid}_${tnum}.out"
            else
                outfile="results/slurm/${logprefix}_${jobid}.out"
            fi
            if [ -f "$outfile" ]; then
                local fsize=$(stat -c '%s' "$outfile" 2>/dev/null || echo 0)
                local last_epoch=$(grep -oP 'epoch=\K[0-9]+' "$outfile" 2>/dev/null | tail -1)
                if [ -n "$last_epoch" ]; then
                    echo "    last epoch: ${last_epoch}, filesize: ${fsize}B"
                elif [ "$fsize" -lt 500 ] 2>/dev/null; then
                    echo "    NEVER STARTED (filesize=${fsize}B)"
                fi
            fi
        done
    done

    # Wall time for completed
    if [ "$completed" -gt 0 ]; then
        local fastest=$(echo "$tasks" | grep COMPLETED | awk '{print $3}' | sort | head -1)
        local slowest=$(echo "$tasks" | grep COMPLETED | awk '{print $3}' | sort | tail -1)
        echo "  Wall: fastest=${fastest}  slowest=${slowest}"
    fi
}

# LSTM T1 with gradient checkpointing
check "LSTM T1 (checkpoint, batch=4096)" 3933063 "lstm_t1"

# LSTM T2 with gradient checkpointing
check "LSTM T2 (checkpoint, batch=4096)" 3933064 "lstm_t2"

# Petroleum eval (1404)
check "Petroleum eval (episodic+carryforward)" 3933065 "pt_eval_1404"

# Equities eval (1404)
check "Equities eval (episodic+carryforward)" 3933066 "eq_eval_1404"

# Also check eval output directories
echo ""
echo "=== EVAL OUTPUT FILES ==="
echo ""
echo "Petroleum eval_1404:"
ls -la results/historical/petroleum/eval_1404/ 2>/dev/null || echo "  (directory not found)"
echo ""
echo "Equities eval_1404:"
ls -la results/equities/V_MA/eval_1404/ 2>/dev/null || echo "  (directory not found)"

# QA on LSTM
echo ""
echo "=== LSTM FILE COUNTS ==="
T1=$(find results/phase2/runs/20260224_123331/level_L1 -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
T2=$(find results/phase2/runs/20260301_141024/tier_T2/level_L1 -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
echo "  T1: ${T1}/25"
echo "  T2: ${T2}/25"

echo ""
echo "[check] $(date)"
