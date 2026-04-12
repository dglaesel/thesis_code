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

# NOTE: not using `set -euo pipefail` because sacct | grep | head
# pipelines trigger SIGPIPE (exit 141) when head closes early,
# which kills the script under pipefail. This is a diagnostic script;
# individual command failures are non-fatal.
set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

T1_TASKLIST="config/tier1_lstm_tasklist.txt"
T2_TASKLIST="config/tier2_lstm_tasklist.txt"
T1_FEATURE_RUN="20260224_123331"
T2_FEATURE_RUN="20260301_141024"
RUNS_ROOT="results/phase2/runs"

# Known job IDs (from submission logs). sacct needs these to query
# wall times. We also auto-discover from slurm log filenames.
T1_KNOWN_JOBS="3904834 3909711 3911934"
T2_KNOWN_JOBS="3904835"

banner () {
    echo ""
    echo "=============================================================================="
    echo " $1"
    echo "=============================================================================="
}

# Safe sacct wrapper: captures output to a variable, avoids SIGPIPE.
safe_sacct () {
    local jid="$1"
    local fmt="${2:-JobID,State,Elapsed,MaxRSS,ExitCode}"
    sacct -j "${jid}" --format="${fmt}" -n 2>/dev/null || true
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
    echo "  TIER 1 IS FULLY COMPLETE"
else
    echo "  ${T1_MISSING} tasks need rerunning"
fi

# =========================================================================
# TIER 2
# =========================================================================
banner "TIER 2 (lstm_tier2_train.sbatch)"

T2_DONE=0
T2_MISSING=0
T2_TOTAL=0
T2_MISSING_LIST=""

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
        T2_MISSING_LIST="${T2_MISSING_LIST} ${T2_TOTAL}"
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
    echo "  TIER 2 IS FULLY COMPLETE"
else
    echo "  ${T2_MISSING} tasks need rerunning"
fi

# =========================================================================
# WALL TIME ANALYSIS (both tiers, from sacct)
# =========================================================================
banner "WALL TIME ANALYSIS (sacct)"

# Collect all known job IDs + auto-discovered from slurm log filenames
T1_AUTO=$(ls results/slurm/lstm_t1_*.out 2>/dev/null | sed 's/.*lstm_t1_\([0-9]*\)_.*/\1/' | sort -u || true)
T2_AUTO=$(ls results/slurm/lstm_t2_*.out 2>/dev/null | sed 's/.*lstm_t2_\([0-9]*\)_.*/\1/' | sort -u || true)
ALL_T1_JOBS=$(echo "${T1_KNOWN_JOBS} ${T1_AUTO}" | tr ' ' '\n' | sort -u)
ALL_T2_JOBS=$(echo "${T2_KNOWN_JOBS} ${T2_AUTO}" | tr ' ' '\n' | sort -u)

echo ""
echo "  --- TIER 1 sacct (COMPLETED tasks only) ---"
echo ""
T1_SACCT_FILE=$(mktemp)
for JID in ${ALL_T1_JOBS}; do
    safe_sacct "${JID}" "JobID,State,Elapsed,MaxRSS,ExitCode" >> "${T1_SACCT_FILE}"
done
# Filter to COMPLETED array subtasks (JobID contains _)
grep "COMPLETED" "${T1_SACCT_FILE}" | grep -E "^[0-9]+_[0-9]+ " | \
    sort -t' ' -k3 | sed 's/^/    /' || echo "    (no completed tier1 tasks in sacct)"
echo ""

echo "  --- TIER 2 sacct (COMPLETED tasks only) ---"
echo ""
T2_SACCT_FILE=$(mktemp)
for JID in ${ALL_T2_JOBS}; do
    safe_sacct "${JID}" "JobID,State,Elapsed,MaxRSS,ExitCode" >> "${T2_SACCT_FILE}"
done
grep "COMPLETED" "${T2_SACCT_FILE}" | grep -E "^[0-9]+_[0-9]+ " | \
    sort -t' ' -k3 | sed 's/^/    /' || echo "    (no completed tier2 tasks in sacct)"
echo ""

# Also show FAILED / TIMEOUT for debugging
echo "  --- TIER 2 sacct (FAILED/TIMEOUT tasks) ---"
echo ""
grep -E "FAILED|TIMEOUT" "${T2_SACCT_FILE}" | grep -E "^[0-9]+_[0-9]+ " | \
    sort -t' ' -k3 | sed 's/^/    /' || echo "    (none)"
echo ""

# Extract wall time stats for completed tier2 array tasks
echo "  --- TIER 2 wall time summary ---"
echo ""
MAX_ELAPSED="00:00:00"
MIN_ELAPSED="99:99:99"
COUNT_COMPLETED=0
while read -r line; do
    ELAPSED=$(echo "$line" | awk '{print $3}')
    if [ -n "$ELAPSED" ] && [ "$ELAPSED" != "Elapsed" ]; then
        COUNT_COMPLETED=$((COUNT_COMPLETED + 1))
        if [[ "$ELAPSED" > "$MAX_ELAPSED" ]]; then MAX_ELAPSED="$ELAPSED"; fi
        if [[ "$ELAPSED" < "$MIN_ELAPSED" ]]; then MIN_ELAPSED="$ELAPSED"; fi
    fi
done < <(grep "COMPLETED" "${T2_SACCT_FILE}" | grep -E "^[0-9]+_[0-9]+ " || true)

if [ "${COUNT_COMPLETED}" -gt 0 ]; then
    echo "    completed tasks: ${COUNT_COMPLETED}"
    echo "    fastest:         ${MIN_ELAPSED}"
    echo "    slowest:         ${MAX_ELAPSED}"
    echo ""
    echo "    Recommendation:"
    if [[ "$MAX_ELAPSED" < "12:00:00" ]]; then
        echo "      slowest < 12h => use --time=18:00:00 for resubmission"
    elif [[ "$MAX_ELAPSED" < "24:00:00" ]]; then
        echo "      slowest < 24h => use --time=30:00:00 for resubmission"
    elif [[ "$MAX_ELAPSED" < "36:00:00" ]]; then
        echo "      slowest < 36h => use --time=42:00:00 for resubmission"
    else
        echo "      slowest >= 36h => keep --time=48:00:00"
    fi
    echo "    (shorter wall time = higher backfill priority on SLURM)"
else
    echo "    No completed tier2 array tasks found in sacct."
    echo ""
    echo "    Fallback: scanning .out files for completion timestamps..."
    for f in results/slurm/lstm_t2_*.out; do
        if [ -f "$f" ]; then
            if grep -q "completed" "$f" 2>/dev/null; then
                echo "      $f: $(grep 'completed' "$f" | tail -1)"
            fi
        fi
    done 2>/dev/null || echo "      (no .out files found)"
fi

rm -f "${T1_SACCT_FILE}" "${T2_SACCT_FILE}"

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
    echo "  Tier 1: DONE (${T1_DONE}/${T1_TOTAL})"
    echo "  Tier 2: ${T2_MISSING}/${T2_TOTAL} tasks missing. Resubmit with:"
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
    echo "  Tier 1: ${T1_MISSING}/${T1_TOTAL} tasks missing. Resubmit with:"
    echo ""
    echo "    sbatch scripts/slurm/lstm_tier1_train.sbatch"
    echo "  (idempotent — completed tasks skipped)"
fi

echo ""
echo "[lstm-check] completed $(date)"
