#!/bin/bash
# diagnose_lstm_t2_timeouts.sh — Deep analysis of the 14 timed-out T2 LSTM tasks.
#
# For each timed-out task:
#   1. How many epochs completed before timeout?
#   2. What was the last reported val_J / train_J?
#   3. Time per epoch (to estimate total time needed)?
#   4. Memory profile (peak, average, growth pattern)?
#   5. Was the LR scheduler triggered?
#   6. Is there a partial policy_final.pt / training_log.csv?
#
# Usage:  bash scripts/slurm/diagnose_lstm_t2_timeouts.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

SEP="════════════════════════════════════════════════════════════════════════"
SUBSEP="────────────────────────────────────────────────────────────────────────"

FEAT_T2="20260301_141024"
RUNS_ROOT="results/phase2/runs"
TASKLIST="config/tier2_lstm_tasklist.txt"

H_VALUES="0.125 0.25 0.375 0.5 0.75"
SEEDS="0 1 2 3 4"

format_h_tag() {
    python3 -c "
x = float('${1}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
"
}

echo "${SEP}"
echo " T2 LSTM TIMEOUT DIAGNOSIS  $(date)"
echo "${SEP}"

# First, identify which tasks are missing vs complete
echo ""
echo "=== Completion status ==="
echo ""

MISSING_TASKS=""
COMPLETED_TASKS=""

TASK_IDX=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            # Get elapsed time from summary
            ELAPSED=$(python3 -c "import json; d=json.load(open('${RUN_DIR}/summary.json')); print(f'{d.get(\"elapsed_s\",0)/3600:.1f}h')" 2>/dev/null)
            TEST_J=$(python3 -c "import json; d=json.load(open('${RUN_DIR}/summary.json')); print(f'{d.get(\"test_J\",0):.4f}')" 2>/dev/null)
            echo "  ✓ H=${H} seed=${SEED} (task ${TASK_IDX}): test_J=${TEST_J}, elapsed=${ELAPSED}"
            COMPLETED_TASKS="${COMPLETED_TASKS} ${TASK_IDX}"
        else
            echo "  ✗ H=${H} seed=${SEED} (task ${TASK_IDX}): MISSING"
            MISSING_TASKS="${MISSING_TASKS} ${TASK_IDX}"
        fi
        TASK_IDX=$((TASK_IDX + 1))
    done
done

echo ""
echo "  Completed: $(echo ${COMPLETED_TASKS} | wc -w) / 25"
echo "  Missing:   $(echo ${MISSING_TASKS} | wc -w) / 25"

# Now diagnose each missing task
echo ""
echo "${SEP}"
echo " DETAILED DIAGNOSIS OF TIMED-OUT TASKS"
echo "${SEP}"

for TIDX in ${MISSING_TASKS}; do
    # Parse H and SEED from tasklist
    LINE=$(sed -n "$((TIDX + 1))p" "${TASKLIST}")
    H=$(echo "$LINE" | awk '{print $1}')
    SEED=$(echo "$LINE" | awk '{print $3}')
    H_TAG=$(format_h_tag "${H}")

    echo ""
    echo "${SUBSEP}"
    echo " Task ${TIDX}: H=${H} seed=${SEED}"
    echo "${SUBSEP}"

    RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"

    # Find the most recent slurm output
    LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TIDX}.out 2>/dev/null | head -1)
    LATEST_ERR=$(ls -t results/slurm/lstm_t2_*_${TIDX}.err 2>/dev/null | head -1)

    if [ -z "${LATEST_OUT}" ]; then
        echo "  No slurm output file found for task ${TIDX}"
        continue
    fi

    echo "  Output file: ${LATEST_OUT}"
    echo "  Run dir: ${RUN_DIR}"

    # 1. Memory from JOB FEEDBACK
    MEM_USED=$(grep -oP 'Memory Utilized: \K.*' "${LATEST_OUT}" 2>/dev/null | tail -1)
    MEM_EFF=$(grep -oP 'Memory Efficiency: \K.*' "${LATEST_OUT}" 2>/dev/null | tail -1)
    WALLTIME=$(grep -oP 'Job Wall-clock time: \K.*' "${LATEST_OUT}" 2>/dev/null | tail -1)
    CPU_EFF=$(grep -oP 'CPU Efficiency: \K.*' "${LATEST_OUT}" 2>/dev/null | tail -1)

    echo ""
    echo "  Resources:"
    echo "    Wall time:  ${WALLTIME:-?}"
    echo "    Memory:     ${MEM_USED:-?} (${MEM_EFF:-?})"
    echo "    CPU eff:    ${CPU_EFF:-?}"

    # 2. Epoch progress — search for epoch lines in the output
    #    lstm_train.py prints lines like "Epoch 100/1500  train_J=0.1234  val_J=0.1200  lr=0.001"
    EPOCH_LINES=$(grep -i "epoch\|Epoch" "${LATEST_OUT}" 2>/dev/null | grep -v "num_epochs" | grep -v "epochs_per")
    N_EPOCH_LINES=$(echo "${EPOCH_LINES}" | grep -c "." 2>/dev/null || echo 0)

    echo ""
    echo "  Epoch progress: ${N_EPOCH_LINES} epoch log lines found"

    if [ "${N_EPOCH_LINES}" -gt 0 ]; then
        # First and last epoch lines
        FIRST_EPOCH=$(echo "${EPOCH_LINES}" | head -1)
        LAST_EPOCH=$(echo "${EPOCH_LINES}" | tail -1)
        echo "    First: ${FIRST_EPOCH}"
        echo "    Last:  ${LAST_EPOCH}"

        # Try to extract epoch number from last line
        LAST_EPOCH_NUM=$(echo "${LAST_EPOCH}" | grep -oP '(?:Epoch|epoch)\s*(\d+)' | grep -oP '\d+' | tail -1)
        if [ -n "${LAST_EPOCH_NUM}" ]; then
            echo "    Last epoch reached: ${LAST_EPOCH_NUM} / 1500"
            PROGRESS_PCT=$(python3 -c "print(f'{${LAST_EPOCH_NUM}/1500*100:.1f}%')" 2>/dev/null)
            echo "    Progress: ${PROGRESS_PCT}"

            # Estimate total time needed
            if [ "${LAST_EPOCH_NUM}" -gt 0 ]; then
                python3 -c "
wall_h = 24.0  # timed out at 24h
epochs_done = ${LAST_EPOCH_NUM}
total_epochs = 1500
time_per_epoch = wall_h / epochs_done
est_total_h = time_per_epoch * total_epochs
est_remaining_h = est_total_h - wall_h
print(f'    Time per epoch: {time_per_epoch*60:.1f} min')
print(f'    Estimated total: {est_total_h:.1f}h')
print(f'    Estimated remaining: {est_remaining_h:.1f}h')
print(f'    Recommended --time: {int(est_total_h * 1.2) + 1}h ({int((est_total_h * 1.2 + 1))}:00:00)')
" 2>/dev/null
            fi
        fi

        # Check for warm restart lines
        WARM_LINES=$(grep -i "warm\|restart\|audition\|init" "${LATEST_OUT}" 2>/dev/null | head -5)
        if [ -n "${WARM_LINES}" ]; then
            echo ""
            echo "  Warm restart info:"
            echo "${WARM_LINES}" | sed 's/^/    /'
        fi

        # Check for LR scheduler events
        LR_LINES=$(grep -i "lr\|learning.rate\|reduce\|plateau" "${LATEST_OUT}" 2>/dev/null | tail -5)
        if [ -n "${LR_LINES}" ]; then
            echo ""
            echo "  LR scheduler events (last 5):"
            echo "${LR_LINES}" | sed 's/^/    /'
        fi
    fi

    # 3. Check for partial files in the run directory
    echo ""
    echo "  Partial files in run dir:"
    if [ -d "${RUN_DIR}" ]; then
        ls -la "${RUN_DIR}" 2>/dev/null | grep -v "^total" | grep -v "^d" | sed 's/^/    /'
        N_FILES=$(find "${RUN_DIR}" -type f 2>/dev/null | wc -l)
        echo "    Total files: ${N_FILES}"
    else
        echo "    (directory does not exist)"
    fi

    # 4. Last 15 lines of stdout (actual training output, not JOB FEEDBACK)
    echo ""
    echo "  Last 15 lines of output (before JOB FEEDBACK):"
    # Strip the JOB FEEDBACK block at the end
    grep -B9999 "JOB FEEDBACK" "${LATEST_OUT}" 2>/dev/null | head -n -2 | tail -15 | sed 's/^/    /'
    # If no JOB FEEDBACK block, just show tail
    if ! grep -q "JOB FEEDBACK" "${LATEST_OUT}" 2>/dev/null; then
        tail -15 "${LATEST_OUT}" | sed 's/^/    /'
    fi
done

# Summary table
echo ""
echo "${SEP}"
echo " SUMMARY: ESTIMATED TIME REQUIREMENTS"
echo "${SEP}"
echo ""
printf "%-8s %-5s %-12s %-12s %-12s %-15s\n" "H" "seed" "epochs_done" "time_used" "est_total" "recommended"
echo "${SUBSEP}"

for TIDX in ${MISSING_TASKS}; do
    LINE=$(sed -n "$((TIDX + 1))p" "${TASKLIST}")
    H=$(echo "$LINE" | awk '{print $1}')
    SEED=$(echo "$LINE" | awk '{print $3}')

    LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TIDX}.out 2>/dev/null | head -1)
    if [ -z "${LATEST_OUT}" ]; then
        printf "%-8s %-5s %-12s %-12s %-12s %-15s\n" "${H}" "${SEED}" "?" "?" "?" "?"
        continue
    fi

    EPOCH_LINES=$(grep -i "epoch" "${LATEST_OUT}" 2>/dev/null | grep -v "num_epochs" | grep -v "epochs_per")
    LAST_EPOCH_NUM=$(echo "${EPOCH_LINES}" | tail -1 | grep -oP '(?:Epoch|epoch)\s*(\d+)' | grep -oP '\d+' | tail -1)

    if [ -n "${LAST_EPOCH_NUM}" ] && [ "${LAST_EPOCH_NUM}" -gt 0 ]; then
        python3 -c "
epochs = ${LAST_EPOCH_NUM}
est_h = 24.0 / epochs * 1500
rec_h = int(est_h * 1.2) + 1
print(f'${H:<8s} ${SEED:<5s} {epochs:<12d} 24h          {est_h:<12.1f}h {rec_h}:00:00')
" 2>/dev/null
    else
        printf "%-8s %-5s %-12s %-12s %-12s %-15s\n" "${H}" "${SEED}" "0?" "24h" "?" "check output"
    fi
done

# Also show completed tasks' times for comparison
echo ""
echo "  For reference — completed T2 tasks:"
TASK_IDX=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            ELAPSED=$(python3 -c "import json; d=json.load(open('${RUN_DIR}/summary.json')); print(f'{d.get(\"elapsed_s\",0)/3600:.1f}h')" 2>/dev/null)
            echo "    H=${H} seed=${SEED}: ${ELAPSED}"
        fi
        TASK_IDX=$((TASK_IDX + 1))
    done
done

echo ""
echo "[diagnose_lstm_t2_timeouts] done $(date)"
