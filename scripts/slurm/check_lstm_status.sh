#!/bin/bash
# check_lstm_status.sh — Full LSTM benchmark status report.
# Checks both T1 and T2, reports test_J, batch_size (from training_log if
# available), elapsed time, and flags missing tasks.
#
# Usage:  bash scripts/slurm/check_lstm_status.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

FEATURES_T1="results/phase2/features/20260224_123331"
FEATURES_T2="results/phase2/features/20260301_141024"
RUNS_ROOT="results/phase2/runs"
# Use same run IDs as the sbatch scripts
FEATURE_RUN_ID_T1="20260224_123331"
FEATURE_RUN_ID_T2="20260301_141024"

SEP="──────────────────────────────────────────────────────────────────────────────��─"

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
echo " LSTM BENCHMARK STATUS REPORT  $(date)"
echo "${SEP}"
echo ""

for TIER in T1 T2; do
    if [ "${TIER}" = "T1" ]; then
        FEAT_RUN="${FEATURE_RUN_ID_T1}"
        TIER_PREFIX=""
    else
        FEAT_RUN="${FEATURE_RUN_ID_T2}"
        TIER_PREFIX="tier_T2/"
    fi

    echo "=== ${TIER} LSTM ==="
    echo ""
    printf "%-8s %-5s %-10s %-10s %-10s %-8s %-12s %-6s %-20s\n" \
           "H" "seed" "test_J" "val_J" "test_W" "epochs" "elapsed" "batch" "status"
    echo "${SEP}"

    N_COMPLETE=0
    N_MISSING=0
    N_PARTIAL=0
    MISSING_LIST=""

    for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        for SEED in ${SEEDS}; do
            RUN_DIR="${RUNS_ROOT}/${FEAT_RUN}/${TIER_PREFIX}level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
            SUMMARY="${RUN_DIR}/summary.json"
            TLOG="${RUN_DIR}/training_log.csv"
            POLICY="${RUN_DIR}/policy_final.pt"

            if [ -f "${SUMMARY}" ]; then
                # Extract fields from summary.json
                INFO=$(python3 -c "
import json, os, glob
with open('${SUMMARY}') as f:
    d = json.load(f)
test_j = d.get('test_J', d.get('test_j', '?'))
val_j = d.get('best_val_J', d.get('val_J', '?'))
test_w = d.get('test_W', d.get('test_w', '?'))
epochs = d.get('num_epochs', d.get('total_epochs', '?'))
elapsed = d.get('elapsed_s', d.get('elapsed_seconds', 0))
batch = d.get('batch_size', '?')

# Try training_log.csv
tlog = '${TLOG}'
if batch == '?' and os.path.exists(tlog):
    try:
        import csv
        with open(tlog) as tf:
            reader = csv.DictReader(tf)
            for row in reader:
                if 'batch_size' in row:
                    batch = row['batch_size']
                break
    except:
        pass

# Try to find batch size from slurm .out files by grepping for the H/seed combo
if batch == '?':
    tier_tag = '${TIER}'.lower()
    for outf in sorted(glob.glob(f'results/slurm/lstm_{tier_tag}_*.out'), reverse=True):
        try:
            with open(outf) as of:
                content = of.read()
            if f'H=${H}' in content and f'seed=${SEED}' in content:
                # Look for --batch-size in the python command
                import re
                m = re.search(r'--batch-size\s+(\d+)', content)
                if m:
                    batch = m.group(1)
                else:
                    # default was used (no --batch-size flag) = 4096
                    if 'lstm_train.py' in content:
                        batch = '4096d'  # 'd' = default
                break
        except:
            pass

policy_path = '${POLICY}'
policy_kb = 0
if os.path.exists(policy_path):
    policy_kb = os.path.getsize(policy_path) // 1024

hours = elapsed / 3600
print(f'{test_j:>10.4f} {val_j:>10.4f} {test_w:>10.4f} {epochs:>8} {hours:>8.1f}h {batch:>6s} {policy_kb}KB')
" 2>/dev/null || echo "     ERROR parsing summary")

                printf "%-8s %-5s %s\n" "${H}" "${SEED}" "${INFO}"
                N_COMPLETE=$((N_COMPLETE + 1))

            elif [ -d "${RUN_DIR}" ]; then
                # Directory exists but no summary — partial/failed
                N_FILES=$(find "${RUN_DIR}" -type f 2>/dev/null | wc -l)
                printf "%-8s %-5s %-10s %-10s %-10s %-8s %-12s %-6s %-20s\n" \
                       "${H}" "${SEED}" "-" "-" "-" "-" "-" "-" "PARTIAL (${N_FILES} files)"
                N_PARTIAL=$((N_PARTIAL + 1))
            else
                printf "%-8s %-5s %-10s %-10s %-10s %-8s %-12s %-6s %-20s\n" \
                       "${H}" "${SEED}" "-" "-" "-" "-" "-" "-" "MISSING"
                N_MISSING=$((N_MISSING + 1))
                MISSING_LIST="${MISSING_LIST}  ${TIER} H=${H} seed=${SEED}\n"
            fi
        done
    done

    echo ""
    echo "${TIER} summary: ${N_COMPLETE}/25 complete, ${N_PARTIAL} partial, ${N_MISSING} missing"
    echo ""
done

# --- Check recent LSTM sacct ---
echo "${SEP}"
echo " RECENT LSTM JOBS (sacct)"
echo "${SEP}"
echo ""

sacct -u "$(whoami)" \
    --format=JobID%20,JobName%15,State%18,ExitCode%8,Elapsed%12,MaxRSS%12,End%22 \
    --noheader --parsable2 \
    -S 2026-04-13 \
    | grep -i lstm \
    | grep -v '\.batch' \
    | grep -v '\.extern' \
    | while IFS='|' read -r jobid name state exit_code elapsed maxrss end_time; do
        printf "%-20s %-15s %-18s %-8s %-12s %-12s %-22s\n" \
               "${jobid}" "${name}" "${state}" "${exit_code}" "${elapsed}" "${maxrss}" "${end_time}"
    done

echo ""

# --- Print missing list for easy resubmission ---
if [ -n "${MISSING_LIST}" ]; then
    echo "${SEP}"
    echo " MISSING TASKS (need resubmission):"
    echo "${SEP}"
    echo -e "${MISSING_LIST}"
fi

echo "[check_lstm_status] done $(date)"
