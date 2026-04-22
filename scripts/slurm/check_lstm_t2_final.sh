#!/bin/bash
# check_lstm_t2_final.sh — Check T2 LSTM status after the $TMPDIR resubmission.
# Reports completion, test_J for completed tasks, and error logs for failures.
#
# Usage:  bash scripts/slurm/check_lstm_t2_final.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEAT_T2="20260301_141024"
RUNS_ROOT="results/phase2/runs"
H_VALUES="0.125 0.25 0.375 0.5 0.75"
SEEDS="0 1 2 3 4"

format_h_tag() {
    python3 -c "
x = float('${1}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
"
}

echo "================================================================"
echo " T2 LSTM FINAL STATUS  $(date)"
echo "================================================================"
echo ""

N_OK=0
N_FAIL=0

printf "%-8s %-5s %-10s %-10s %-10s %-8s\n" "H" "seed" "test_J" "test_W" "elapsed" "status"
echo "----------------------------------------------------------------"

for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        SUMMARY="${RUN_DIR}/summary.json"

        if [ -f "${SUMMARY}" ]; then
            INFO=$(python3 -c "
import json
with open('${SUMMARY}') as f:
    d = json.load(f)
j = d.get('test_J', 0)
w = d.get('test_W', 0)
e = d.get('elapsed_s', 0)
print(f'{j:.4f} {w:.4f} {e/3600:.1f}h')
")
            printf "%-8s %-5s %-10s %-10s %-10s %-8s\n" "${H}" "${SEED}" ${INFO} "OK"
            N_OK=$((N_OK + 1))
        else
            printf "%-8s %-5s %-10s %-10s %-10s %-8s\n" "${H}" "${SEED}" "-" "-" "-" "FAIL"
            N_FAIL=$((N_FAIL + 1))

            # Find the latest slurm output for this task
            TASK_LINE=$(grep -n "^${H} " config/tier2_lstm_tasklist.txt 2>/dev/null | grep " ${SEED}$" | head -1)
            if [ -n "${TASK_LINE}" ]; then
                TASK_IDX=$(($(echo "${TASK_LINE}" | cut -d: -f1) - 1))
                LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TASK_IDX}.out 2>/dev/null | head -1)
                if [ -n "${LATEST_OUT}" ]; then
                    STATE=$(grep 'State:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
                    MEM=$(grep 'Memory Utilized:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
                    CPU=$(grep 'CPU Efficiency:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)
                    WALL=$(grep 'Job Wall-clock time:' "${LATEST_OUT}" 2>/dev/null | awk -F': ' '{print $2}' | tail -1)

                    echo "    State: ${STATE:-?}  Wall: ${WALL:-?}  Mem: ${MEM:-?}  CPU: ${CPU:-?}"

                    # Show staging info if present
                    STAGING=$(grep 'staging' "${LATEST_OUT}" 2>/dev/null | head -2)
                    if [ -n "${STAGING}" ]; then
                        echo "    Staging: $(echo "${STAGING}" | tail -1)"
                    fi

                    # Show last epoch if any
                    LAST_EP=$(grep 'ep=' "${LATEST_OUT}" 2>/dev/null | tail -1)
                    if [ -n "${LAST_EP}" ]; then
                        echo "    Last epoch: ${LAST_EP}"
                    else
                        echo "    No epoch output (hung or crashed before training)"
                    fi

                    # Show .err if non-empty
                    LATEST_ERR="${LATEST_OUT%.out}.err"
                    if [ -f "${LATEST_ERR}" ]; then
                        ERR_SIZE=$(stat -c '%s' "${LATEST_ERR}" 2>/dev/null || echo 0)
                        if [ "${ERR_SIZE}" -gt 0 ]; then
                            echo "    ERR:"
                            tail -3 "${LATEST_ERR}" | sed 's/^/      /'
                        fi
                    fi
                fi
            fi
        fi
    done
done

echo ""
echo "================================================================"
echo "  Complete: ${N_OK}/25   Failed: ${N_FAIL}/25"
echo "================================================================"

if [ "${N_OK}" -eq 25 ]; then
    echo ""
    echo "  ALL T2 LSTM COMPLETE. Results by H:"
    echo ""
    python3 -c "
import json, glob, os, statistics
from collections import defaultdict

base = '${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1'
by_h = defaultdict(list)
for s in glob.glob(os.path.join(base, '**', 'summary.json'), recursive=True):
    with open(s) as f:
        d = json.load(f)
    parts = s.replace(os.sep, '/').split('/')
    h_tag = [p for p in parts if p.startswith('H_')][0].replace('H_','').replace('p','.')
    by_h[h_tag].append(d.get('test_J', 0))

print(f'{\"H\":>8s} {\"n\":>3s} {\"mean\":>10s} {\"std\":>10s}')
print('-' * 35)
for h in sorted(by_h.keys(), key=float):
    vals = by_h[h]
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0
    print(f'{h:>8s} {len(vals):>3d} {m:>10.4f} {s:>10.4f}')
"
fi

echo ""
echo "[check_lstm_t2_final] done $(date)"
