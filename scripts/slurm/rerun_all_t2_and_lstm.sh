#!/bin/bash
# ONE COMMAND to rerun everything affected by the v_bar bug:
#   - All 200 signature T2 training tasks (alin + adnn, N=1-4)
#   - All 50 LSTM tasks (T1 + T2, input_dim=3, hidden=64)
#
# Features are NOT rerun (v_bar doesn't affect path simulation).
# Old summary.json files are deleted so --force overwrites cleanly.
#
# Usage (from project root on HPC):
#   bash scripts/slurm/rerun_all_t2_and_lstm.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

RUN_ID="20260301_141024"
RUNS_ROOT="results/phase2/runs"
T2_BASE="${RUNS_ROOT}/${RUN_ID}/tier_T2"

echo "============================================================"
echo " FULL RERUN: Sig T2 (200 tasks) + LSTM T1+T2 (50 tasks)"
echo " v_bar fix + LSTM input_dim=3 + hidden=64"
echo "============================================================"

# ===========================================================================
# 1. Cancel any running T2/LSTM jobs
# ===========================================================================
echo ""
echo "[1/5] Cancelling any running T2/LSTM jobs..."
for name in t2-alin t2-adnn t1-lstm t2-lstm; do
    JOBS=$(squeue -u "$USER" --name="${name}" -h -o "%A" 2>/dev/null | head -5)
    for j in $JOBS; do
        echo "  cancelling ${name} job ${j}"
        scancel "$j" 2>/dev/null || true
    done
done

# ===========================================================================
# 2. Clear old T2 signature summary.json files
# ===========================================================================
echo ""
echo "[2/5] Clearing old T2 signature results..."
T2_SIG_COUNT=0
while IFS= read -r f; do
    rm -f "$f"
    T2_SIG_COUNT=$((T2_SIG_COUNT + 1))
done < <(find "${T2_BASE}" -path "*/arch_a*/summary.json" 2>/dev/null | grep -v arch_alstm)
echo "  deleted ${T2_SIG_COUNT} old T2 sig summary.json files"

# ===========================================================================
# 3. Clear old LSTM results (both tiers)
# ===========================================================================
echo ""
echo "[3/5] Clearing old LSTM results..."

T1_LSTM_BASE="${RUNS_ROOT}/20260224_123331/level_L1"
T2_LSTM_BASE="${T2_BASE}/level_L1"
LSTM_COUNT=0

for base in "${T1_LSTM_BASE}" "${T2_LSTM_BASE}"; do
    while IFS= read -r f; do
        dir=$(dirname "$f")
        rm -rf "$dir"
        LSTM_COUNT=$((LSTM_COUNT + 1))
    done < <(find "${base}" -path "*/arch_alstm/summary.json" 2>/dev/null)
done
echo "  deleted ${LSTM_COUNT} old LSTM run directories"

# ===========================================================================
# 4. Generate tasklists and submit T2 signature training
# ===========================================================================
echo ""
echo "[4/5] Submitting T2 signature training (200 tasks)..."

# --- alin: 100 tasks (5H x 4N x 5seed) ---
ALIN_TASKLIST=$(mktemp /tmp/t2_alin_tasklist.XXXXXX)
python3 -c "
for H in [0.125, 0.25, 0.375, 0.5, 0.75]:
    for N in [1, 2, 3, 4]:
        for seed in range(5):
            print(f'{H} {N} {seed}')
" > "${ALIN_TASKLIST}"
N_ALIN=$(wc -l < "${ALIN_TASKLIST}")
echo "  alin tasklist: ${N_ALIN} tasks"

# Copy tasklist to persistent location
cp "${ALIN_TASKLIST}" config/t2_alin_rerun_tasklist.txt

sbatch --export=ALL,RUN_ID=${RUN_ID},TASKLIST=config/t2_alin_rerun_tasklist.txt \
    --array=0-$((N_ALIN - 1))%150 \
    --exclude=uc3n001 \
    --time=04:00:00 --mem=10G \
    scripts/slurm/phase2_tier2_train_alin_array.sbatch
echo "  alin submitted"

# --- adnn N=1: 25 tasks (5H x 5seed) ---
ADNN_TASKLIST=$(mktemp /tmp/t2_adnn_tasklist.XXXXXX)
python3 -c "
for H in [0.125, 0.25, 0.375, 0.5, 0.75]:
    for seed in range(5):
        print(f'{H} {seed}')
" > "${ADNN_TASKLIST}"
N_ADNN=$(wc -l < "${ADNN_TASKLIST}")
cp "${ADNN_TASKLIST}" config/t2_adnn_rerun_tasklist.txt

echo "  adnn tasklist: ${N_ADNN} tasks per N level"

for N_LEVEL in 1 2 3 4; do
    case ${N_LEVEL} in
        1) TIME="06:00:00"; MEM="14G" ;;
        2) TIME="12:00:00"; MEM="14G" ;;
        3) TIME="24:00:00"; MEM="18G" ;;
        4) TIME="36:00:00"; MEM="32G" ;;
    esac
    sbatch --export=ALL,RUN_ID=${RUN_ID},N=${N_LEVEL},TASKLIST=config/t2_adnn_rerun_tasklist.txt \
        --array=0-$((N_ADNN - 1))%150 \
        --exclude=uc3n001 \
        --time=${TIME} --mem=${MEM} \
        scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
    echo "  adnn N=${N_LEVEL} submitted (time=${TIME}, mem=${MEM})"
done

# ===========================================================================
# 5. Submit LSTM T1 + T2
# ===========================================================================
echo ""
echo "[5/5] Submitting LSTM T1 + T2 (50 tasks)..."

sbatch --array=0-24%150 --exclude=uc3n001 scripts/slurm/lstm_tier1_train.sbatch
echo "  LSTM T1 submitted (25 tasks)"

sbatch --array=0-24%150 --exclude=uc3n001 scripts/slurm/lstm_tier2_train.sbatch
echo "  LSTM T2 submitted (25 tasks)"

# ===========================================================================
# Summary
# ===========================================================================
echo ""
echo "============================================================"
echo " SUBMITTED:"
echo "   T2 sig alin:  ${N_ALIN} tasks (all N, %150)"
echo "   T2 sig adnn:  ${N_ADNN} x 4 = $((N_ADNN * 4)) tasks (per-N arrays, %150)"
echo "   LSTM T1:      25 tasks (%150)"
echo "   LSTM T2:      25 tasks (%150)"
echo "   TOTAL:        $((N_ALIN + N_ADNN * 4 + 50)) tasks"
echo ""
echo " Monitor: squeue -u \$USER | head -30"
echo " Check T2 sig: find ${T2_BASE} -path '*/summary.json' | grep -v alstm | wc -l"
echo " Check LSTM: sbatch scripts/slurm/lstm_check_status.sbatch"
echo "============================================================"
