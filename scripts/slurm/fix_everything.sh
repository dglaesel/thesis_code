#!/bin/bash
# Master fix: cancels all stuck/broken jobs, resubmits everything missing.
# Single command, fully automated, proper dependency chains.
#
# Usage: bash scripts/slurm/fix_everything.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

EXCLUDE="uc3n001,uc3n022,uc3n048,uc3n062"
RUN_ID="20260301_141024"
T2_BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

echo "============================================================"
echo " MASTER FIX — $(date)"
echo " Excludes: ${EXCLUDE}"
echo "============================================================"

# ===========================================================================
# 1. Cancel everything stuck/broken
# ===========================================================================
echo ""
echo "[1] Cancelling all stuck jobs..."

# LSTM (will resubmit with batch=2048)
for jid in $(squeue -u "$USER" --name=t1-lstm,t2-lstm -h -o "%A" 2>/dev/null | sort -u); do
    scancel "$jid" 2>/dev/null && echo "  cancelled $jid" || true
done

# Stuck adnn N=3 on uc3n062
for jid in $(squeue -u "$USER" --name=t2-adnn -h -o "%i %N" 2>/dev/null | grep uc3n062 | awk '{print $1}'); do
    scancel "$jid" 2>/dev/null && echo "  cancelled adnn $jid (uc3n062)" || true
done

# Stuck gate jobs
for jid in $(squeue -u "$USER" --name=pt-gate -h -o "%A" 2>/dev/null); do
    scancel "$jid" 2>/dev/null && echo "  cancelled gate $jid" || true
done

sleep 5  # let cancellations propagate

# ===========================================================================
# 2. LSTM: clear old results (keep 7 completed T1), resubmit with batch=2048
# ===========================================================================
echo ""
echo "[2] LSTM: clearing incomplete results, resubmitting with batch=2048..."

# Clear T2 (all 0/25 — nothing to keep)
for f in $(find results/phase2/runs/${RUN_ID}/tier_T2/level_L1 -path "*/arch_alstm/summary.json" 2>/dev/null); do
    rm -rf "$(dirname "$f")"
done

# T1: keep existing summary.json (7 valid results), clear only incomplete dirs
# The submit-missing scripts will detect what's missing

echo "  Submitting LSTM T1 (batch=2048, 16G, 24h)..."
bash scripts/slurm/lstm_tier1_submit_missing.sh

echo "  Submitting LSTM T2 (batch=2048, 16G, 24h, all 25)..."
sbatch --mem=16G --time=24:00:00 --array=0-24%150 --exclude=${EXCLUDE} \
    scripts/slurm/lstm_tier2_train.sbatch

# ===========================================================================
# 3. T2 sig: resubmit all missing (alin, adnn N=1, N=3)
# ===========================================================================
echo ""
echo "[3] T2 sig: resubmitting missing tasks..."

# alin: scan for missing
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
    echo "  alin: ${N_MISS} missing, submitting with 14G, 6h..."
    sbatch --export=ALL,RUN_ID=${RUN_ID},TASKLIST=config/t2_alin_rerun_tasklist.txt \
        --array=${ALIN_MISSING} --mem=14G --time=06:00:00 \
        --exclude=${EXCLUDE} \
        scripts/slurm/phase2_tier2_train_alin_array.sbatch
else
    echo "  alin: all complete"
fi

# adnn: scan per N
for N_LEVEL in 1 2 3 4; do
    ADNN_MISSING=""
    IDX=0
    while IFS=' ' read -r H SEED; do
        [ -z "$H" ] && continue
        H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
        if [ ! -f "${T2_BASE}/H_${H_TAG}/seed_${SEED}/integrator_exact/N_${N_LEVEL}/arch_adnn/summary.json" ]; then
            ADNN_MISSING="${ADNN_MISSING:+${ADNN_MISSING},}${IDX}"
        fi
        IDX=$((IDX + 1))
    done < config/t2_adnn_rerun_tasklist.txt

    if [ -n "$ADNN_MISSING" ]; then
        N_MISS=$(echo "$ADNN_MISSING" | tr ',' '\n' | wc -l)
        case ${N_LEVEL} in
            1) TIME="08:00:00"; MEM="14G" ;;
            2) TIME="12:00:00"; MEM="14G" ;;
            3) TIME="24:00:00"; MEM="18G" ;;
            4) TIME="36:00:00"; MEM="32G" ;;
        esac
        echo "  adnn N=${N_LEVEL}: ${N_MISS} missing, submitting (${TIME}, ${MEM})..."
        sbatch --export=ALL,RUN_ID=${RUN_ID},N=${N_LEVEL},TASKLIST=config/t2_adnn_rerun_tasklist.txt \
            --array=${ADNN_MISSING} --time=${TIME} --mem=${MEM} \
            --exclude=${EXCLUDE} \
            scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
    else
        echo "  adnn N=${N_LEVEL}: all complete"
    fi
done

# ===========================================================================
# 4. Petroleum: check features, submit missing training
# ===========================================================================
echo ""
echo "[4] Petroleum: checking features and training..."
bash scripts/slurm/fix_petro_missing.sh

# ===========================================================================
# 5. Equities: precompute (14G) → gate → training (dependency chain)
# ===========================================================================
echo ""
echo "[5] Equities: precompute + training with dependency chain..."

# Find missing equities features
EQ_GRID="results/equities/V_MA/15min/param_grid.json"
EQ_FEAT="results/equities/V_MA/features"
EQ_RUNS="results/equities/V_MA/runs_qmax"
EQ_TASKLIST="config/equities_qmax_precompute_tasklist.txt"

EQ_FEAT_MISSING=""
EQ_TRAIN_MISSING=""

python3 -c "
import json, os
g = json.load(open('${EQ_GRID}'))
tasklist = open('${EQ_TASKLIST}').readlines()
feat_gps = set()
train_tasks = []
for ti, line in enumerate(tasklist):
    parts = line.strip().split()
    if len(parts) < 3: continue
    idx, H, seed = parts[0], float(parts[1]), int(parts[2])
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')
    feat_ok = os.path.exists(f'${EQ_FEAT}/eq_vma_qm_gp{idx}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/pool_logsig_N4_fp32.npy')
    train_ok = os.path.exists(f'${EQ_RUNS}/eq_vma_qm_gp{idx}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact/N_4/arch_adnn/summary.json')
    if not feat_ok:
        feat_gps.add(int(idx))
    elif not train_ok:
        train_tasks.append(ti)
print(f'FEAT={(\",\".join(str(g) for g in sorted(feat_gps))) if feat_gps else \"\"}')
print(f'TRAIN={(\",\".join(str(t) for t in train_tasks)) if train_tasks else \"\"}')
print(f'N_FEAT={len(feat_gps)}')
print(f'N_TRAIN={len(train_tasks)}')
" > /tmp/eq_fix.txt 2>&1

eval $(grep "^FEAT=" /tmp/eq_fix.txt)
eval $(grep "^TRAIN=" /tmp/eq_fix.txt)
eval $(grep "^N_FEAT=" /tmp/eq_fix.txt)
eval $(grep "^N_TRAIN=" /tmp/eq_fix.txt)

echo "  Equities: ${N_FEAT} feat missing, ${N_TRAIN} train missing"

if [ "$N_FEAT" -gt 0 ] && [ -n "$FEAT" ]; then
    PRECOMP_JOB=$(sbatch --parsable --array=${FEAT} --exclude=${EXCLUDE} --mem=14G \
        scripts/slurm/equities_qmax_precompute_array.sbatch)
    echo "  Precompute submitted: ${PRECOMP_JOB}"

    if [ "$N_TRAIN" -gt 0 ] && [ -n "$TRAIN" ]; then
        # Chain training AFTER precompute
        sbatch --dependency=afterany:${PRECOMP_JOB} \
            --array=${TRAIN} --exclude=${EXCLUDE} --mem=16G --time=02:00:00 \
            scripts/slurm/equities_qmax_train.sbatch
        echo "  Training chained after precompute"
    fi
elif [ "$N_TRAIN" -gt 0 ] && [ -n "$TRAIN" ]; then
    sbatch --array=${TRAIN} --exclude=${EXCLUDE} --mem=16G --time=02:00:00 \
        scripts/slurm/equities_qmax_train.sbatch
    echo "  Training submitted (features all present)"
else
    echo "  Equities: all complete!"
fi

# ===========================================================================
# Summary
# ===========================================================================
echo ""
echo "============================================================"
echo " ALL FIXES SUBMITTED — $(date)"
echo " Monitor: squeue -u \$USER | head -20"
echo " QA check: bash scripts/slurm/qa_completed_results.sh"
echo "============================================================"
