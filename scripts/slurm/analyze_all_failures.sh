#!/bin/bash
# Comprehensive failure analysis for ALL pipelines.
# Checks .err files, sacct states, wall times, and identifies root cause.
# Usage: bash scripts/slurm/analyze_all_failures.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " COMPREHENSIVE FAILURE ANALYSIS — $(date)"
echo "============================================================"

analyze_job () {
    local label="$1" jobid="$2" logprefix="$3"
    echo ""
    echo "=== ${label} (job ${jobid}) ==="

    local sacct_out
    sacct_out=$(sacct -j "${jobid}" --format=JobID%-20,State%-15,Elapsed,MaxRSS,ExitCode -n 2>/dev/null || true)
    if [ -z "$sacct_out" ]; then
        echo "  (no sacct data)"
        return
    fi

    # Count states
    local tasks=$(echo "$sacct_out" | grep -E "^${jobid}_[0-9]+ " || true)
    local completed=$(echo "$tasks" | grep -c COMPLETED || true)
    local failed=$(echo "$tasks" | grep -c FAILED || true)
    local oom=$(echo "$tasks" | grep -c "OUT_OF_ME" || true)
    local timeout=$(echo "$tasks" | grep -c TIMEOUT || true)
    local cancelled=$(echo "$tasks" | grep -c CANCELLED || true)
    local running=$(echo "$tasks" | grep -c RUNNING || true)
    local total=$((completed + failed + oom + timeout + cancelled + running))

    echo "  COMPLETED:${completed}  FAILED:${failed}  OOM:${oom}  TIMEOUT:${timeout}  CANCELLED:${cancelled}  RUNNING:${running}  total:${total}"

    # Wall time stats for completed
    if [ "$completed" -gt 0 ]; then
        local fastest=$(echo "$tasks" | grep COMPLETED | awk '{print $3}' | sort | head -1)
        local slowest=$(echo "$tasks" | grep COMPLETED | awk '{print $3}' | sort | tail -1)
        echo "  Wall times (COMPLETED): fastest=${fastest}  slowest=${slowest}"
    fi

    # Show first 3 failures with .err content
    local bad_count=0
    for state in "OUT_OF_ME" "TIMEOUT" "FAILED"; do
        local bad_tasks=$(echo "$tasks" | grep "$state" || true)
        [ -z "$bad_tasks" ] && continue

        echo ""
        echo "  --- ${state} tasks ---"
        echo "$bad_tasks" | head -3 | while read -r line; do
            local tid=$(echo "$line" | awk '{print $1}' | sed "s/${jobid}_//")
            local elapsed=$(echo "$line" | awk '{print $3}')
            local maxrss=$(echo "$line" | awk '{print $4}')
            echo "    task ${tid}: elapsed=${elapsed} maxrss=${maxrss}"

            # Check .err
            local errfile="results/slurm/${logprefix}_${jobid}_${tid}.err"
            local outfile="results/slurm/${logprefix}_${jobid}_${tid}.out"
            if [ -f "$errfile" ] && [ -s "$errfile" ]; then
                echo "    .err (last 3 lines):"
                tail -3 "$errfile" | sed 's/^/      /'
            fi

            # Check .out for last epoch
            if [ -f "$outfile" ]; then
                local last_epoch=$(grep -oP 'epoch=\K[0-9]+' "$outfile" 2>/dev/null | tail -1)
                local filesize=$(stat -c '%s' "$outfile" 2>/dev/null)
                if [ -n "$last_epoch" ]; then
                    echo "    last epoch: ${last_epoch}  filesize: ${filesize}B"
                elif [ "$filesize" -lt 500 ] 2>/dev/null; then
                    echo "    NEVER STARTED TRAINING (filesize=${filesize}B — only banner printed)"
                fi
            fi

            bad_count=$((bad_count + 1))
            [ $bad_count -ge 3 ] && break
        done
    done
}

# All recent jobs
analyze_job "LSTM T1 (24G)" 3919077 "lstm_t1"
analyze_job "LSTM T2 (24G)" 3919078 "lstm_t2"
analyze_job "T2 alin OOM fix (14G)" 3919125 "alin"
analyze_job "T2 adnn N=1 retry (14G)" 3917676 "adnn"
analyze_job "T2 adnn N=2 fix (14G)" 3919126 "adnn"
analyze_job "T2 adnn N=3 (18G)" 3916774 "adnn"
analyze_job "T2 adnn N=4 (32G)" 3916775 "adnn"
analyze_job "Petro train Feller fix" 3919558 "pt_qm"
analyze_job "Equities precompute fix" 3919131 "eqm_pre"
analyze_job "Equities precompute fix2" 3925970 "eqm_pre"
analyze_job "Equities train fix" 3919132 "eq_qm"
analyze_job "Equities train fix2" 3925971 "eq_qm"

echo ""
echo "============================================================"
echo " FILE COUNTS (ground truth)"
echo "============================================================"

T2_BASE="results/phase2/runs/20260301_141024/tier_T2"

echo ""
echo "T2 sig:"
echo "  alin:     $(find ${T2_BASE} -path '*/arch_alin/summary.json' 2>/dev/null | wc -l)/100"
for N in 1 2 3 4; do
    echo "  adnn N=${N}: $(find ${T2_BASE} -path "*/N_${N}/arch_adnn/summary.json" 2>/dev/null | wc -l)/25"
done

echo ""
echo "LSTM:"
echo "  T1: $(find results/phase2/runs/20260224_123331/level_L1 -path '*/arch_alstm/summary.json' 2>/dev/null | wc -l)/25"
echo "  T2: $(find ${T2_BASE} -path '*/arch_alstm/summary.json' 2>/dev/null | wc -l)/25"

echo ""
echo "Historical:"
echo "  Petro: $(find results/phase2/runs_qmax/petro_qm_gp* -name 'summary.json' 2>/dev/null | wc -l) (expect 150, has stale)"
echo "  Equity: $(find results/equities/V_MA/runs_qmax/eq_vma_qm_gp* -name 'summary.json' 2>/dev/null | wc -l)/150"

echo ""
echo "============================================================"
echo " RECOMMENDATIONS"
echo "============================================================"
echo ""
echo "For each pipeline with failures:"
echo "  OOM    → increase --mem and resubmit missing"
echo "  TIMEOUT → increase --time and resubmit missing"
echo "  FAILED (startup) → cancel zombies, resubmit with --exclude bad nodes"
echo "  FAILED (FileNotFound) → run precompute first, then training"
echo ""
echo "[analyze] $(date)"
