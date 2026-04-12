#!/bin/bash
# LSTM OOM fix: hidden=64 needs ~14.6GB peak (autograd graph over 500 steps).
# Resubmit both tiers with 24G. Clears old OOM results first.
# Usage: bash scripts/slurm/fix_lstm_oom.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "Clearing old LSTM OOM results..."
for base in results/phase2/runs/20260224_123331/level_L1 results/phase2/runs/20260301_141024/tier_T2/level_L1; do
    while IFS= read -r f; do rm -rf "$(dirname "$f")"; done \
        < <(find "$base" -path "*/arch_alstm/summary.json" 2>/dev/null)
done

echo "Submitting LSTM T1 (24G)..."
sbatch --mem=24G --array=0-24%150 --exclude=uc3n001 scripts/slurm/lstm_tier1_train.sbatch

echo "Submitting LSTM T2 (24G)..."
sbatch --mem=24G --array=0-24%150 --exclude=uc3n001 scripts/slurm/lstm_tier2_train.sbatch

echo "Done."
