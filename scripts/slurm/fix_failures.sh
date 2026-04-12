#!/bin/bash
# Fix all failures from the current batch. Run on LOGIN NODE.
#
# 1. Petroleum: rerun 3 failed precompute grid points, WAIT and verify,
#    then submit 12 training tasks only if features exist
# 2. T2 sig adnn N=1: resubmit all 25 with more memory (14G)
# 3. Equities training: already resubmitted with 16G (job 3917491)
#
# Usage: bash scripts/slurm/fix_failures.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

GRID_JSON="results/historical/petroleum/param_grid.json"
FEAT_ROOT="results/phase2/features"

echo "============================================================"
echo " FIX FAILURES — $(date)"
echo "============================================================"

# =========================================================================
# 1. Petroleum: rerun 3 precompute grid points that didn't produce logsig
# =========================================================================
echo ""
echo "[1/4] Rerunning failed petroleum precompute (gp_014, gp_028, gp_029)..."

sbatch --array=14,28,29 --exclude=uc3n001,uc3n048,uc3n062 \
    scripts/slurm/petroleum_qmax_precompute_array.sbatch

echo "  Precompute submitted. Waiting for completion..."

# Poll until all 3 grid points have pool_logsig_N4_fp32.npy for all 3 seeds
NEEDED_FILES=()
for GP_IDX in 14 28 29; do
    IDX=$(printf "%03d" ${GP_IDX})
    H=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(g['grid_points'][${GP_IDX}]['H'])")
    H_TAG=$(python3 -c "x=float('${H}'); s=f'{x:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))")
    for SEED in 0 1 2; do
        NEEDED_FILES+=("${FEAT_ROOT}/petro_qm_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/pool_logsig_N4_fp32.npy")
    done
done

echo "  Waiting for 9 feature files to appear..."
MAX_WAIT=1800  # 30 min max
ELAPSED=0
while true; do
    ALL_FOUND=true
    for f in "${NEEDED_FILES[@]}"; do
        if [ ! -f "$f" ]; then
            ALL_FOUND=false
            break
        fi
    done
    if $ALL_FOUND; then
        echo "  All 9 feature files found after ${ELAPSED}s"
        break
    fi
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "  TIMEOUT after ${MAX_WAIT}s — missing files:"
        for f in "${NEEDED_FILES[@]}"; do
            [ ! -f "$f" ] && echo "    $f"
        done
        echo "  Skipping petroleum training resubmit. Fix precompute first."
        break
    fi
    sleep 30
    ELAPSED=$((ELAPSED + 30))
    echo "    ... ${ELAPSED}s elapsed, still waiting"
done

# =========================================================================
# 2. Petroleum: resubmit 12 training tasks ONLY if features verified
# =========================================================================
echo ""
echo "[2/4] Verifying features before submitting petroleum training..."

MISSING_FEATS=0
for f in "${NEEDED_FILES[@]}"; do
    if [ ! -f "$f" ]; then
        MISSING_FEATS=$((MISSING_FEATS + 1))
    fi
done

if [ $MISSING_FEATS -eq 0 ]; then
    echo "  All features verified. Submitting 12 training tasks..."
    sbatch --array=42,43,44,84,85,86,87,88,89,122,148,149 \
        --time=02:00:00 --exclude=uc3n001,uc3n048,uc3n062 \
        scripts/slurm/petroleum_qmax_train.sbatch
    echo "  Petroleum training submitted"
else
    echo "  ERROR: ${MISSING_FEATS} feature files still missing. NOT submitting training."
    echo "  Run the precompute manually and retry."
fi

# =========================================================================
# 3. T2 sig adnn N=1: all 25 OOM'd at 10G, need 14G
# =========================================================================
echo ""
echo "[3/4] Resubmitting T2 sig adnn N=1 with 14G memory..."

RUN_ID="20260301_141024"

# Verify the feature files exist for N=1 before submitting
N1_FEATS=$(find results/phase2/features/${RUN_ID}/tier_T2/level_L1 -name "pool_logsig_N1_fp32.npy" 2>/dev/null | wc -l)
echo "  N=1 feature files found: ${N1_FEATS} (need 25)"

if [ "$N1_FEATS" -ge 25 ]; then
    sbatch --export=ALL,RUN_ID=${RUN_ID},N=1,TASKLIST=config/t2_adnn_rerun_tasklist.txt \
        --array=0-24%150 \
        --exclude=uc3n001 \
        --time=06:00:00 --mem=14G \
        scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
    echo "  T2 adnn N=1 submitted with 14G"
else
    echo "  ERROR: only ${N1_FEATS} N=1 feature files. Need precompute first."
fi

# =========================================================================
# 4. Summary
# =========================================================================
echo ""
echo "============================================================"
echo " DONE. Monitor: squeue -u \$USER | head -20"
echo " Recheck: bash scripts/slurm/check_all_jobs.sh"
echo "============================================================"
