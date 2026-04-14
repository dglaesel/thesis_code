#!/bin/bash
# Final LSTM fix: clear batch=2048 results, keep batch=4096 results,
# resubmit missing with gradient checkpointing (batch=4096, 16G, 18h).
#
# The gradient checkpointing in rollout_recurrent reduces memory from
# ~19 GB to ~5 GB by recomputing activations during backward pass.
# This allows batch=4096 (clean gradients) in 16G allocation.
# Expected time: ~10h per task (vs 14h without checkpointing).
#
# Usage: bash scripts/slurm/fix_lstm_final.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " LSTM FINAL FIX — gradient checkpointing + batch=4096"
echo "============================================================"

# Cancel any running LSTM jobs
echo ""
echo "[1] Cancelling running LSTM jobs..."
for jid in $(squeue -u "$USER" --name=t1-lstm,t2-lstm -h -o "%A" 2>/dev/null | sort -u); do
    scancel "$jid" 2>/dev/null && echo "  cancelled $jid" || true
done
sleep 3

# Identify which T1 results have batch=4096 (good) vs batch=2048 (bad)
# batch=4096 tasks took 7-15h; batch=2048 took 3-6h.
# We can distinguish by elapsed_s in summary.json: >20000s = batch=4096
echo ""
echo "[2] Identifying batch=4096 vs batch=2048 T1 results..."

T1_BASE="results/phase2/runs/20260224_123331/level_L1"
T2_BASE="results/phase2/runs/20260301_141024/tier_T2/level_L1"

python3 -c "
import json, os, glob

t1_files = sorted(glob.glob('${T1_BASE}/*/seed_*/integrator_exact/N_4/arch_alstm/summary.json'))
keep = 0
delete = 0
for f in t1_files:
    d = json.load(open(f))
    elapsed = d.get('elapsed_s', 0)
    H = d.get('H', '?')
    seed = d.get('seed', '?')
    # batch=4096 tasks took 25000-54000s; batch=2048 took 8000-22000s
    if elapsed > 22000:
        print(f'  KEEP: H={H} seed={seed} elapsed={elapsed/3600:.1f}h (batch=4096)')
        keep += 1
    else:
        print(f'  DELETE: H={H} seed={seed} elapsed={elapsed/3600:.1f}h (batch=2048)')
        os.remove(f)
        # Also remove policy_final.pt and training_log.csv
        d_dir = os.path.dirname(f)
        for fname in ['policy_final.pt', 'training_log.csv']:
            p = os.path.join(d_dir, fname)
            if os.path.exists(p):
                os.remove(p)
        delete += 1
print(f'\nT1: kept {keep}, deleted {delete}')
"

# Clear ALL T2 results (all were batch=2048 or timed out)
echo ""
echo "[3] Clearing all T2 LSTM results..."
T2_COUNT=0
for f in $(find ${T2_BASE} -path "*/arch_alstm/summary.json" 2>/dev/null); do
    rm -rf "$(dirname "$f")"
    T2_COUNT=$((T2_COUNT + 1))
done
echo "  Deleted ${T2_COUNT} T2 LSTM directories"

# Resubmit missing T1
echo ""
echo "[4] Submitting missing LSTM T1 (batch=4096, checkpointing, 16G, 18h)..."
bash scripts/slurm/lstm_tier1_submit_missing.sh

# Resubmit all T2
echo ""
echo "[5] Submitting all LSTM T2 (batch=4096, checkpointing, 16G, 18h)..."
sbatch --mem=16G --time=18:00:00 --array=0-24%150 \
    --exclude=uc3n001,uc3n022,uc3n048,uc3n062 \
    scripts/slurm/lstm_tier2_train.sbatch

echo ""
echo "============================================================"
echo " DONE. LSTM with gradient checkpointing submitted."
echo " Expected: ~10h per task at batch=4096, fits in 16G."
echo " Monitor: squeue -u \$USER | grep lstm"
echo "============================================================"
