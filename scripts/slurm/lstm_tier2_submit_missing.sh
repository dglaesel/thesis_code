#!/bin/bash
# Submit ONLY the missing LSTM tier2 tasks.
#
# Runs on the LOGIN NODE (not sbatch). Scans the tasklist for missing
# summary.json files, builds the exact --array= spec, and submits
# lstm_tier2_train.sbatch with only those indices.
#
# Usage (from project root):
#   bash scripts/slurm/lstm_tier2_submit_missing.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TASKLIST="config/tier2_lstm_tasklist.txt"
FEATURE_RUN_ID="20260301_141024"
RUNS_ROOT="results/phase2/runs"
SBATCH_SCRIPT="scripts/slurm/lstm_tier2_train.sbatch"

echo "Scanning for missing tier2 LSTM tasks..."

MISSING_INDICES=""
TASK_IDX=0

while IFS=' ' read -r H N SEED; do
    [ -z "$H" ] && continue
    H_TAG=$(python3 -c "
x = float('${H}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
")
    RUN_DIR="${RUNS_ROOT}/${FEATURE_RUN_ID}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alstm"
    if [ ! -f "${RUN_DIR}/summary.json" ]; then
        if [ -z "$MISSING_INDICES" ]; then
            MISSING_INDICES="${TASK_IDX}"
        else
            MISSING_INDICES="${MISSING_INDICES},${TASK_IDX}"
        fi
        echo "  missing: idx=${TASK_IDX}  H=${H} N=${N} seed=${SEED}"
    fi
    TASK_IDX=$((TASK_IDX + 1))
done < "${TASKLIST}"

if [ -z "$MISSING_INDICES" ]; then
    echo ""
    echo "All ${TASK_IDX} tasks already have summary.json. Nothing to submit."
    exit 0
fi

N_MISSING=$(echo "$MISSING_INDICES" | tr ',' '\n' | wc -l)
echo ""
echo "Missing tasks: ${N_MISSING} / ${TASK_IDX}"
echo "Array spec:    --array=${MISSING_INDICES}"
echo ""

sbatch --array="${MISSING_INDICES}" --exclude=uc3n001,uc3n022,uc3n048,uc3n062 --mem=16G --time=18:00:00 "${SBATCH_SCRIPT}"
