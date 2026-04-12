#!/bin/bash
#SBATCH --job-name=lstm-chk
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=results/slurm/lstm_check_%j.out
#SBATCH --error=results/slurm/lstm_check_%j.err

# Diagnostic script: check completion status and wall times for LSTM
# tier1 and tier2 training jobs. Reports:
#   - Which tasks have summary.json (= completed)
#   - Which tasks are missing (= failed or never ran)
#   - Actual wall time of completed tier2 tasks (from SLURM sacct)
#   - Recommendation for tier2 wall time if resubmitting
#
# Usage:
#   sbatch scripts/slurm/lstm_check_status.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

T1_TASKLIST="config/tier1_lstm_tasklist.txt"
T2_TASKLIST="config/tier2_lstm_tasklist.txt"
T1_FEATURE_RUN="20260224_123331"
T2_FEATURE_RUN="20260301_141024"
RUNS_ROOT="results/phase2/runs"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

banner "LSTM TRAINING STATUS CHECK — $(date)"

# =========================================================================
# TIER 1
# =========================================================================
banner "TIER 1 (lstm_tier1_train.sbatch)"

T1_DONE=0
T1_MISSING=0
T1_TOTAL=0

while IFS=' ' read -r H N SEED; do
    [ -z "$H" ] && continue
    T1_TOTAL=$((T1_TOTAL + 1))
    H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")
    RUN_DIR="${RUNS_ROOT}/${T1_FEATURE_RUN}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"
    if [ -f "${RUN_DIR}/summary.json" ]; then
        T1_DONE=$((T1_DONE + 1))
    else
        echo "  MISSING: H=${H} N=${N} seed=${SEED}  (${RUN_DIR}/summary.json)"
        T1_MISSING=$((T1_MISSING + 1))
        # Check if run_dir exists at all
        if [ ! -d "${RUN_DIR}" ]; then
            echo "           (directory does not exist — never started)"
        elif [ -f "${RUN_DIR}/training_loss.npy" ]; then
            echo "           (training_loss.npy exists — started but no summary.json)"
        fi
    fi
done < "${T1_TASKLIST}"

echo ""
echo "  TIER 1 SUMMARY: ${T1_DONE}/${T1_TOTAL} completed, ${T1_MISSING} missing"
if [ "${T1_MISSING}" -eq 0 ]; then
    echo "  ✓  TIER 1 IS FULLY COMPLETE"
else
    echo "  ✗  ${T1_MISSING} tasks need rerunning"
fi

# Show tier1 SLURM job history (wall times)
echo ""
echo "  Tier 1 completed job wall times (from sacct):"
# Find the tier1 job IDs from slurm log files
T1_JOBS=$(ls results/slurm/lstm_t1_*.out 2>/dev/null | sed 's/.*lstm_t1_\([0-9]*\)_.*/\1/' | sort -u | head -5)
for JID in ${T1_JOBS}; do
    echo "    Job ${JID}:"
    sacct -j "${JID}" --format=JobID,State,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | \
        grep -E "COMPLETED|FAILED|TIMEOUT|CANCELLED" | head -30 | sed 's/^/      /'
done

# =========================================================================
# TIER 2
# =========================================================================
banner "TIER 2 (lstm_tier2_train.sbatch)"

T2_DONE=0
T2_MISSING=0
T2_TOTAL=0

while IFS=' ' read -r H N SEED; do
    [ -z "$H" ] && continue
    T2_TOTAL=$((T2_TOTAL + 1))
    H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")
    RUN_DIR="${RUNS_ROOT}/${T2_FEATURE_RUN}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"
    if [ -f "${RUN_DIR}/summary.json" ]; then
        T2_DONE=$((T2_DONE + 1))
    else
        echo "  MISSING: H=${H} N=${N} seed=${SEED}  (${RUN_DIR}/summary.json)"
        T2_MISSING=$((T2_MISSING + 1))
        if [ ! -d "${RUN_DIR}" ]; then
            echo "           (directory does not exist — never started)"
        elif [ -f "${RUN_DIR}/training_loss.npy" ]; then
            echo "           (training_loss.npy exists — started but no summary.json)"
        fi
    fi
done < "${T2_TASKLIST}"

echo ""
echo "  TIER 2 SUMMARY: ${T2_DONE}/${T2_TOTAL} completed, ${T2_MISSING} missing"
if [ "${T2_MISSING}" -eq 0 ]; then
    echo "  ✓  TIER 2 IS FULLY COMPLETE"
else
    echo "  ✗  ${T2_MISSING} tasks need rerunning"
fi

# Show tier2 SLURM job history (wall times) — this is the key diagnostic
# for deciding whether to reduce the 48h wall time on resubmission.
echo ""
echo "  Tier 2 completed job wall times (from sacct):"
T2_JOBS=$(ls results/slurm/lstm_t2_*.out 2>/dev/null | sed 's/.*lstm_t2_\([0-9]*\)_.*/\1/' | sort -u | head -5)
for JID in ${T2_JOBS}; do
    echo "    Job ${JID}:"
    sacct -j "${JID}" --format=JobID,State,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | \
        grep -E "COMPLETED|FAILED|TIMEOUT|CANCELLED" | head -30 | sed 's/^/      /'
done

# Extract max wall time across all completed tier2 tasks
echo ""
echo "  Tier 2 wall time analysis:"
MAX_ELAPSED="00:00:00"
MIN_ELAPSED="99:99:99"
COUNT_COMPLETED=0
for JID in ${T2_JOBS}; do
    while read -r JOBID STATE ELAPSED REST; do
        if [ "$STATE" = "COMPLETED" ] && [[ "$JOBID" == *_* ]]; then
            COUNT_COMPLETED=$((COUNT_COMPLETED + 1))
            if [[ "$ELAPSED" > "$MAX_ELAPSED" ]]; then
                MAX_ELAPSED="$ELAPSED"
            fi
            if [[ "$ELAPSED" < "$MIN_ELAPSED" ]]; then
                MIN_ELAPSED="$ELAPSED"
            fi
        fi
    done < <(sacct -j "${JID}" --format=JobID,State,Elapsed -n 2>/dev/null | grep COMPLETED)
done

if [ "${COUNT_COMPLETED}" -gt 0 ]; then
    echo "    completed tasks: ${COUNT_COMPLETED}"
    echo "    fastest:         ${MIN_ELAPSED}"
    echo "    slowest:         ${MAX_ELAPSED}"
    echo ""
    echo "    Recommendation: if slowest < 12:00:00, use --time=18:00:00 for resubmission"
    echo "                    if slowest < 24:00:00, use --time=30:00:00 for resubmission"
    echo "                    if slowest < 36:00:00, use --time=42:00:00 for resubmission"
    echo "                    (shorter wall time = higher backfill priority)"
else
    echo "    No completed tier2 tasks found in sacct. Check if job IDs are correct."
    echo "    Looking for .out files directly..."
    for f in results/slurm/lstm_t2_*.out; do
        if [ -f "$f" ]; then
            completed_line=$(grep -l "completed" "$f" 2>/dev/null)
            if [ -n "$completed_line" ]; then
                echo "      $f: $(grep 'completed' "$f" | tail -1)"
            fi
        fi
    done 2>/dev/null
fi

# =========================================================================
# QUEUE CHECK
# =========================================================================
banner "CURRENT QUEUE"
squeue -u "$USER" 2>/dev/null || echo "  (squeue not available)"

# =========================================================================
# RECOMMENDATION
# =========================================================================
banner "RECOMMENDATIONS"

if [ "${T1_MISSING}" -eq 0 ] && [ "${T2_MISSING}" -eq 0 ]; then
    echo "  Both tiers fully complete. Nothing to do."
elif [ "${T1_MISSING}" -eq 0 ] && [ "${T2_MISSING}" -gt 0 ]; then
    echo "  Tier 1: DONE"
    echo "  Tier 2: ${T2_MISSING} tasks missing. Resubmit with:"
    echo ""
    echo "    sbatch scripts/slurm/lstm_tier2_train.sbatch"
    echo ""
    echo "  (idempotent — completed tasks will be skipped via summary.json check)"
    if [ "${COUNT_COMPLETED}" -gt 0 ]; then
        echo ""
        echo "  Consider reducing --time from 48:00:00 based on wall time analysis above."
        echo "  Shorter wall time = SLURM backfill scheduler places the job faster."
    fi
elif [ "${T1_MISSING}" -gt 0 ]; then
    echo "  Tier 1: ${T1_MISSING} tasks missing. Resubmit with:"
    echo ""
    echo "    sbatch scripts/slurm/lstm_tier1_rerun_22_23.sbatch"
    echo "  or the full array (idempotent):"
    echo "    sbatch scripts/slurm/lstm_tier1_train.sbatch"
fi

echo ""
echo "[lstm-check] completed $(date)"
