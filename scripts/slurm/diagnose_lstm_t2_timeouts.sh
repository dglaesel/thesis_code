#!/bin/bash
# diagnose_lstm_t2_timeouts.sh — Deep analysis of failed T2 LSTM tasks.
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

# Build completion map
echo ""
echo "=== Completion status ==="
echo ""

MISSING_TASKS=""
TASK_IDX=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            ELAPSED=$(python3 -c "import json; d=json.load(open('${RUN_DIR}/summary.json')); print(f'{d.get(\"elapsed_s\",0)/3600:.1f}h')" 2>/dev/null)
            TEST_J=$(python3 -c "import json; d=json.load(open('${RUN_DIR}/summary.json')); print(f'{d.get(\"test_J\",0):.4f}')" 2>/dev/null)
            echo "  OK  task=${TASK_IDX}  H=${H}  seed=${SEED}  test_J=${TEST_J}  elapsed=${ELAPSED}"
        else
            echo "  MISS task=${TASK_IDX}  H=${H}  seed=${SEED}"
            MISSING_TASKS="${MISSING_TASKS} ${TASK_IDX}"
        fi
        TASK_IDX=$((TASK_IDX + 1))
    done
done

N_MISSING=$(echo ${MISSING_TASKS} | wc -w)
echo ""
echo "  Missing: ${N_MISSING} / 25"

if [ "${N_MISSING}" -eq 0 ]; then
    echo "  All T2 LSTM tasks complete. Nothing to diagnose."
    exit 0
fi

# Diagnose each missing task
echo ""
echo "${SEP}"
echo " DETAILED DIAGNOSIS"
echo "${SEP}"

for TIDX in ${MISSING_TASKS}; do
    LINE=$(sed -n "$((TIDX + 1))p" "${TASKLIST}")
    H=$(echo "$LINE" | awk '{print $1}')
    SEED=$(echo "$LINE" | awk '{print $3}')
    H_TAG=$(format_h_tag "${H}")
    RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"

    echo ""
    echo "${SUBSEP}"
    echo " Task ${TIDX}: H=${H} seed=${SEED}"
    echo "${SUBSEP}"

    # Find most recent slurm output for this task index
    LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TIDX}.out 2>/dev/null | head -1)
    LATEST_ERR=$(ls -t results/slurm/lstm_t2_*_${TIDX}.err 2>/dev/null | head -1)

    if [ -z "${LATEST_OUT}" ]; then
        echo "  No slurm output file found"
        continue
    fi

    echo "  File: ${LATEST_OUT} ($(stat -c '%s' "${LATEST_OUT}") bytes)"

    # --- Resources from JOB FEEDBACK ---
    WALLTIME=$(grep 'Job Wall-clock time:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
    MEM_USED=$(grep 'Memory Utilized:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
    MEM_EFF=$(grep 'Memory Efficiency:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
    CPU_EFF=$(grep 'CPU Efficiency:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
    STATE=$(grep 'State:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)

    echo "  State:     ${STATE:-?}"
    echo "  Wall time: ${WALLTIME:-?}"
    echo "  Memory:    ${MEM_USED:-?} (${MEM_EFF:-?})"
    echo "  CPU eff:   ${CPU_EFF:-?}"

    # --- Epoch progress ---
    # lstm_train.py prints: "  ep=  20  train_J=0.1234  val_J=0.1200  lr=1.0e-03"
    N_EP_LINES=$(grep -c 'ep=' "${LATEST_OUT}" 2>/dev/null || echo 0)
    echo ""
    echo "  Epoch lines found: ${N_EP_LINES}"

    if [ "${N_EP_LINES}" -gt 0 ]; then
        FIRST_EP=$(grep 'ep=' "${LATEST_OUT}" 2>/dev/null | head -1)
        LAST_EP=$(grep 'ep=' "${LATEST_OUT}" 2>/dev/null | tail -1)
        echo "    First: ${FIRST_EP}"
        echo "    Last:  ${LAST_EP}"

        # Extract last epoch number
        LAST_EP_NUM=$(echo "${LAST_EP}" | sed -n 's/.*ep=\s*\([0-9]*\).*/\1/p')
        if [ -n "${LAST_EP_NUM}" ] && [ "${LAST_EP_NUM}" -gt 0 ]; then
            echo "    Progress: ${LAST_EP_NUM} / 1500 ($(python3 -c "print(f'{${LAST_EP_NUM}/1500*100:.1f}%')"))"
            python3 -c "
e = ${LAST_EP_NUM}
est = 24.0 / e * 1500
rec = int(est * 1.3) + 1
print(f'    Time/epoch: {24.0/e*60:.1f} min')
print(f'    Est total:  {est:.1f}h')
print(f'    Recommended --time: {rec}h')
"
        fi

        # Check val_J trend (first vs last)
        FIRST_VAL=$(echo "${FIRST_EP}" | sed -n 's/.*val_J=\([0-9.-]*\).*/\1/p')
        LAST_VAL=$(echo "${LAST_EP}" | sed -n 's/.*val_J=\([0-9.-]*\).*/\1/p')
        if [ -n "${FIRST_VAL}" ] && [ -n "${LAST_VAL}" ]; then
            echo "    val_J: ${FIRST_VAL} -> ${LAST_VAL}"
        fi

        # LR changes
        LR_CHANGES=$(grep 'ep=' "${LATEST_OUT}" 2>/dev/null | sed -n 's/.*lr=\([0-9.e-]*\).*/\1/p' | sort -u)
        N_LR=$(echo "${LR_CHANGES}" | wc -l)
        echo "    LR values seen: ${N_LR} ($(echo ${LR_CHANGES} | tr '\n' ' '))"
    else
        echo "    >>> NO EPOCH OUTPUT — task likely hung on startup or data loading"
    fi

    # --- Warm restart info ---
    N_RESTARTS=$(grep -c 'restart' "${LATEST_OUT}" 2>/dev/null || echo 0)
    if [ "${N_RESTARTS}" -gt 0 ]; then
        echo ""
        echo "  Warm restarts:"
        grep 'restart' "${LATEST_OUT}" 2>/dev/null | sed 's/^/    /'
    fi

    # --- Partial files in run dir ---
    echo ""
    echo "  Files in run dir:"
    if [ -d "${RUN_DIR}" ]; then
        find "${RUN_DIR}" -type f -printf "    %s\t%f\n" 2>/dev/null | sort -k2
        N_FILES=$(find "${RUN_DIR}" -type f 2>/dev/null | wc -l)
        if [ "${N_FILES}" -eq 0 ]; then
            echo "    (empty directory)"
        fi
    else
        echo "    (directory does not exist)"
    fi

    # --- .err file ---
    if [ -n "${LATEST_ERR}" ] && [ -f "${LATEST_ERR}" ]; then
        ERR_SIZE=$(stat -c '%s' "${LATEST_ERR}" 2>/dev/null || echo 0)
        if [ "${ERR_SIZE}" -gt 0 ]; then
            echo ""
            echo "  Error log (${ERR_SIZE} bytes):"
            cat "${LATEST_ERR}" | tail -10 | sed 's/^/    /'
        fi
    fi

    # --- Last 20 lines of stdout before JOB FEEDBACK ---
    echo ""
    echo "  Last 20 lines of training output:"
    # Get everything before JOB FEEDBACK, take last 20 lines
    BEFORE_FEEDBACK=$(sed '/JOB FEEDBACK/,$d' "${LATEST_OUT}" 2>/dev/null)
    if [ -n "${BEFORE_FEEDBACK}" ]; then
        echo "${BEFORE_FEEDBACK}" | tail -20 | sed 's/^/    /'
    else
        tail -20 "${LATEST_OUT}" | sed 's/^/    /'
    fi
done

# Summary table
echo ""
echo "${SEP}"
echo " SUMMARY TABLE"
echo "${SEP}"
echo ""
printf "%-8s %-5s %-8s %-10s %-14s %-10s %-12s %-8s\n" \
       "H" "seed" "task" "epochs" "progress" "est_total" "memory" "verdict"
echo "${SUBSEP}"

for TIDX in ${MISSING_TASKS}; do
    LINE=$(sed -n "$((TIDX + 1))p" "${TASKLIST}")
    H=$(echo "$LINE" | awk '{print $1}')
    SEED=$(echo "$LINE" | awk '{print $3}')

    LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TIDX}.out 2>/dev/null | head -1)

    EPOCHS="?"
    EST="?"
    MEM="?"
    VERDICT="?"

    if [ -n "${LATEST_OUT}" ]; then
        N_EP=$(grep -c 'ep=' "${LATEST_OUT}" 2>/dev/null || echo 0)
        MEM=$(grep 'Memory Utilized:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1 | awk '{print $1, $2}')
        CPU=$(grep 'CPU Efficiency:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1 | awk '{print $1}')

        if [ "${N_EP}" -gt 0 ]; then
            LAST_EP=$(grep 'ep=' "${LATEST_OUT}" 2>/dev/null | tail -1)
            EPOCHS=$(echo "${LAST_EP}" | sed -n 's/.*ep=\s*\([0-9]*\).*/\1/p')
            if [ -n "${EPOCHS}" ] && [ "${EPOCHS}" -gt 0 ]; then
                EST=$(python3 -c "print(f'{24.0/${EPOCHS}*1500:.0f}h')")
                PROGRESS="${EPOCHS}/1500"
                VERDICT="SLOW"
            else
                EPOCHS="parse?"
                PROGRESS="?"
                VERDICT="CHECK"
            fi
        else
            EPOCHS="0"
            PROGRESS="0/1500"
            if [ "${CPU}" = "0.00%" ]; then
                VERDICT="HUNG"
            else
                VERDICT="LOADING?"
            fi
        fi
    fi

    printf "%-8s %-5s %-8s %-10s %-14s %-10s %-12s %-8s\n" \
           "${H}" "${SEED}" "${TIDX}" "${EPOCHS}" "${PROGRESS:-?}" "${EST}" "${MEM:-?}" "${VERDICT}"
done

# Reference: completed tasks
echo ""
echo "  Reference (completed T2 tasks):"
TASK_IDX=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            python3 -c "
import json
d = json.load(open('${RUN_DIR}/summary.json'))
e = d.get('elapsed_s', 0)
j = d.get('test_J', 0)
print(f'    H=${H} seed=${SEED} task=${TASK_IDX}: {e/3600:.1f}h, test_J={j:.4f}')
"
        fi
        TASK_IDX=$((TASK_IDX + 1))
    done
done

echo ""
echo "[diagnose_lstm_t2_timeouts] done $(date)"
