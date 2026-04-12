#!/bin/bash
# Fix all failures — no login-node waiting. All chained via SLURM deps.
#
# Usage: bash scripts/slurm/fix_failures_v2.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

RUN_ID="20260301_141024"

echo "============================================================"
echo " FIX FAILURES v2 — $(date)"
echo "============================================================"

# 1. Petro precompute (3 grid points) → gate check → training (12 tasks)
echo ""
echo "[1] Petroleum: precompute → gate → training"

# Check if precompute already running
EXISTING_PRE=$(squeue -u "$USER" --name=pqm-pre -h -o "%A" 2>/dev/null | head -1 | sed 's/_.*//')
if [ -n "$EXISTING_PRE" ]; then
    echo "  Precompute already running (job ${EXISTING_PRE}), chaining gate after it"
    PRECOMP_JOB="${EXISTING_PRE}"
else
    PRECOMP_JOB=$(sbatch --parsable --array=14,28,29 --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_precompute_array.sbatch)
    echo "  Precompute submitted: ${PRECOMP_JOB}"
fi

GATE_JOB=$(sbatch --parsable --dependency=afterok:${PRECOMP_JOB} \
    scripts/slurm/petro_train_if_ready.sbatch)
echo "  Gate check chained: ${GATE_JOB} (runs after precompute, submits training if features OK)"

# 2. T2 sig adnn N=1 — resubmit with 14G
echo ""
echo "[2] T2 sig adnn N=1: resubmit with 14G"

N1_FEATS=$(find results/phase2/features/${RUN_ID}/tier_T2/level_L1 -name "pool_logsig_N1_fp32.npy" 2>/dev/null | wc -l)
if [ "$N1_FEATS" -ge 25 ]; then
    sbatch --export=ALL,RUN_ID=${RUN_ID},N=1,TASKLIST=config/t2_adnn_rerun_tasklist.txt \
        --array=0-24%150 \
        --exclude=uc3n001 \
        --time=06:00:00 --mem=14G \
        scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
    echo "  Submitted (${N1_FEATS} features verified)"
else
    echo "  SKIPPED: only ${N1_FEATS}/25 N=1 features found"
fi

echo ""
echo "============================================================"
echo " DONE. Everything chained. Monitor: squeue -u \$USER"
echo "============================================================"
