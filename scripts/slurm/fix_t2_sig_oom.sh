#!/bin/bash
# Fix T2 sig OOM: alin (43/100 at 10G) + adnn N=2 (3/25 at 12G).
# Scans for missing summary.json and resubmits only those tasks at 14G.
# Usage: bash scripts/slurm/fix_t2_sig_oom.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

RUN_ID="20260301_141024"
T2_BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

# --- alin: find missing tasks ---
echo "Scanning alin missing tasks..."
ALIN_MISSING=""
IDX=0
while IFS=' ' read -r H N SEED; do
    [ -z "$H" ] && continue
    H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
    if [ ! -f "${T2_BASE}/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N}/arch_alin/summary.json" ]; then
        ALIN_MISSING="${ALIN_MISSING:+${ALIN_MISSING},}${IDX}"
    fi
    IDX=$((IDX + 1))
done < config/t2_alin_rerun_tasklist.txt

if [ -n "$ALIN_MISSING" ]; then
    N_MISS=$(echo "$ALIN_MISSING" | tr ',' '\n' | wc -l)
    echo "  ${N_MISS} alin tasks missing. Submitting with 14G..."
    sbatch --export=ALL,RUN_ID=${RUN_ID},TASKLIST=config/t2_alin_rerun_tasklist.txt \
        --array=${ALIN_MISSING} --mem=14G \
        --exclude=uc3n001 --time=04:00:00 \
        scripts/slurm/phase2_tier2_train_alin_array.sbatch
else
    echo "  alin: all complete"
fi

# --- adnn N=2: find missing tasks ---
echo "Scanning adnn N=2 missing tasks..."
ADNN2_MISSING=""
IDX=0
while IFS=' ' read -r H SEED; do
    [ -z "$H" ] && continue
    H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
    if [ ! -f "${T2_BASE}/H_${H_TAG}/seed_${SEED}/integrator_exact/N_2/arch_adnn/summary.json" ]; then
        ADNN2_MISSING="${ADNN2_MISSING:+${ADNN2_MISSING},}${IDX}"
    fi
    IDX=$((IDX + 1))
done < config/t2_adnn_rerun_tasklist.txt

if [ -n "$ADNN2_MISSING" ]; then
    N_MISS=$(echo "$ADNN2_MISSING" | tr ',' '\n' | wc -l)
    echo "  ${N_MISS} adnn N=2 tasks missing. Submitting with 14G..."
    sbatch --export=ALL,RUN_ID=${RUN_ID},N=2,TASKLIST=config/t2_adnn_rerun_tasklist.txt \
        --array=${ADNN2_MISSING} --mem=14G \
        --exclude=uc3n001 --time=12:00:00 \
        scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
else
    echo "  adnn N=2: all complete"
fi

echo "Done."
