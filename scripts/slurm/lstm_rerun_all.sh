#!/bin/bash
# Clear old LSTM results (wrong v_bar=5.0) and resubmit both tiers.
#
# The original LSTM runs used v_bar=5.0 (hardcoded default) while the
# signature policies used v_bar_from_H (31-54 depending on H). This
# made the comparison unfair. lstm_train.py now auto-computes v_bar
# from H when --v-bar is not passed.
#
# This script:
#   1. Deletes all arch_alstm summary.json files (so the idempotent
#      check in the sbatch won't skip them)
#   2. Submits tier1 and tier2 with the corrected code
#
# Usage (from project root on HPC):
#   bash scripts/slurm/lstm_rerun_all.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

T1_FEATURE_RUN="20260224_123331"
T2_FEATURE_RUN="20260301_141024"
RUNS_ROOT="results/phase2/runs"

echo "============================================================"
echo " LSTM rerun: clearing old results (v_bar=5.0 bug)"
echo "============================================================"

# --- Tier 1: clear old summary.json + policy files ---
T1_BASE="${RUNS_ROOT}/${T1_FEATURE_RUN}/level_L1"
T1_COUNT=0
while IFS= read -r f; do
    dir=$(dirname "$f")
    echo "  removing: $dir/"
    rm -rf "$dir"
    T1_COUNT=$((T1_COUNT + 1))
done < <(find "${T1_BASE}" -path "*/arch_alstm/summary.json" 2>/dev/null)
echo "  tier1: cleared ${T1_COUNT} old runs"

# --- Tier 2: clear old summary.json + policy files ---
T2_BASE="${RUNS_ROOT}/${T2_FEATURE_RUN}/tier_T2/level_L1"
T2_COUNT=0
while IFS= read -r f; do
    dir=$(dirname "$f")
    echo "  removing: $dir/"
    rm -rf "$dir"
    T2_COUNT=$((T2_COUNT + 1))
done < <(find "${T2_BASE}" -path "*/arch_alstm/summary.json" 2>/dev/null)
echo "  tier2: cleared ${T2_COUNT} old runs"

echo ""

# --- Cancel any running tier2 jobs from the old submission ---
OLD_T2=$(squeue -u "$USER" --name=t2-lstm -h -o "%A" 2>/dev/null | head -1)
if [ -n "$OLD_T2" ]; then
    echo "  cancelling old tier2 job ${OLD_T2}..."
    scancel "${OLD_T2}"
fi

echo ""
echo "Submitting corrected LSTM training (v_bar auto-computed from H)..."
echo ""

# --- Submit both tiers ---
echo "  tier1:"
sbatch scripts/slurm/lstm_tier1_train.sbatch
echo "  tier2:"
sbatch scripts/slurm/lstm_tier2_train.sbatch

echo ""
echo "Both submitted. Monitor with: squeue -u \$USER"
echo "Check results with: sbatch scripts/slurm/lstm_check_status.sbatch"
