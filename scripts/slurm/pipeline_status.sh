#!/bin/bash
# pipeline_status.sh
#
# One-line health check for every active pipeline in this project. Designed
# to be run from the login node first thing in the morning to see what
# completed overnight, what's still in flight, and whether anything is stuck.
#
# Read-only. Never modifies, deletes, or kills anything.
#
# Usage:
#   bash scripts/slurm/pipeline_status.sh
#   bash scripts/slurm/pipeline_status.sh | tee /tmp/morning_check.log
#
# What it reports (compactly):
#   - Petroleum: precompute, training, qmax_1104 evaluation outputs
#   - Equities V/MA: precompute, training
#   - LSTM Tier 1 + Tier 2: completion counts
#   - Recent .out activity for known job patterns
#   - Current queue (filtered to one line per job family)

set -uo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
count_glob() {
    # Count files matching a glob; never errors on no-match.
    local pattern="$1"
    local n
    n=$(ls $pattern 2>/dev/null | wc -l)
    echo "$n"
}

status_line() {
    # Pretty status line: NAME  COUNT/EXPECTED  TAG
    local name="$1"
    local n="$2"
    local expected="$3"
    local tag

    if [ "$n" -eq 0 ]; then
        tag="EMPTY"
    elif [ "$n" -eq "$expected" ]; then
        tag="COMPLETE"
    elif [ "$n" -lt "$expected" ]; then
        tag="$(( expected - n )) missing"
    else
        tag="OVER ($((n - expected)) extra — possible stale)"
    fi
    printf "  %-28s %5d / %-5d  %s\n" "$name" "$n" "$expected" "$tag"
}

file_age_min() {
    # Print "N min ago" given a file path. Empty string if file doesn't exist.
    local f="$1"
    if [ ! -f "$f" ]; then
        echo ""
        return
    fi
    local mtime now diff
    mtime=$(stat -c '%Y' "$f" 2>/dev/null)
    now=$(date +%s)
    diff=$(( (now - mtime) / 60 ))
    if [ "$diff" -lt 60 ]; then
        echo "${diff} min ago"
    elif [ "$diff" -lt 1440 ]; then
        echo "$(( diff / 60 ))h$(( diff % 60 ))m ago"
    else
        echo "$(( diff / 1440 ))d ago"
    fi
}

echo "=============================================================================="
echo " PIPELINE STATUS  $(date)"
echo "=============================================================================="

# ----------------------------------------------------------------------------
# Petroleum
# ----------------------------------------------------------------------------
echo ""
echo "=== PETROLEUM ==="

PT_PRE_COUNT=$(count_glob "results/phase2/features/petro_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/pool_Z_fp32.npy")
PT_TRAIN_COUNT=$(count_glob "results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json")

status_line "Phase 2 precompute"  "$PT_PRE_COUNT"   150
status_line "Phase 2 training"    "$PT_TRAIN_COUNT" 150

# Eval qmax_1104 outputs
EVAL_DIR="historicalstudy_petro/results/qmax_1104"
echo ""
echo "  Evaluation qmax_1104:"
if [ -d "$EVAL_DIR" ]; then
    for f in episodic_overlay_none.json carryforward_overlay_none.json summary.json; do
        if [ -f "${EVAL_DIR}/${f}" ]; then
            sz=$(stat -c '%s' "${EVAL_DIR}/${f}")
            age=$(file_age_min "${EVAL_DIR}/${f}")
            printf "    %-32s  %8d bytes  (%s)\n" "$f" "$sz" "$age"
        else
            printf "    %-32s  %s\n" "$f" "MISSING"
        fi
    done
    # Tarball check
    LATEST_TAR=$(ls -t results/historical/petroleum_qmax_eval_1104_*.tar.gz 2>/dev/null | head -1)
    if [ -n "$LATEST_TAR" ]; then
        sz=$(stat -c '%s' "$LATEST_TAR")
        age=$(file_age_min "$LATEST_TAR")
        printf "    tarball: %s  (%d bytes, %s)\n" "$(basename "$LATEST_TAR")" "$sz" "$age"
    else
        echo "    tarball: NOT YET PRODUCED"
    fi
else
    echo "    (output dir does not exist yet)"
fi

# Most recent pt_eval .out file
echo ""
echo "  Recent pt_eval .out activity:"
LATEST_PT_EVAL_OUT=$(ls -t results/slurm/pt_eval_1104_*.out 2>/dev/null | head -1)
if [ -n "$LATEST_PT_EVAL_OUT" ]; then
    age=$(file_age_min "$LATEST_PT_EVAL_OUT")
    sz=$(stat -c '%s' "$LATEST_PT_EVAL_OUT")
    nlines=$(wc -l < "$LATEST_PT_EVAL_OUT")
    printf "    %s  (%d bytes, %d lines, %s)\n" "$(basename "$LATEST_PT_EVAL_OUT")" "$sz" "$nlines" "$age"
    # Last meaningful line
    last=$(tail -3 "$LATEST_PT_EVAL_OUT" | head -1)
    echo "    last line: ${last}"
else
    echo "    (no pt_eval output files yet)"
fi

# ----------------------------------------------------------------------------
# Equities V/MA
# ----------------------------------------------------------------------------
echo ""
echo "=== EQUITIES V/MA ==="

EQ_PRE_COUNT=$(count_glob "results/equities/V_MA/features/eq_vma_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/pool_Z_fp32.npy")
EQ_TRAIN_COUNT=$(count_glob "results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json")

status_line "Phase 2 precompute"  "$EQ_PRE_COUNT"   150
status_line "Phase 2 training"    "$EQ_TRAIN_COUNT" 150

# ----------------------------------------------------------------------------
# LSTM Phase 2
# ----------------------------------------------------------------------------
echo ""
echo "=== LSTM PHASE 2 ==="

LSTM_T1_COUNT=$(count_glob "results/phase2/runs/20260224_123331/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json")
LSTM_T2_COUNT=$(count_glob "results/phase2/runs/20260301_141024/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json")

status_line "Tier 1 (sig run 0224)" "$LSTM_T1_COUNT" 25
status_line "Tier 2 (sig run 0301)" "$LSTM_T2_COUNT" 25

# ----------------------------------------------------------------------------
# Recent slurm output activity for active job patterns
# ----------------------------------------------------------------------------
echo ""
echo "=== RECENT SLURM .out FILES (last 10) ==="
ls -t results/slurm/{pt_eval_1104_,eqm_pre_rerun_,pt_qm_,eq_qm_,lstm_t1_,lstm_t2_}*.out 2>/dev/null \
    | head -10 \
    | while read -r f; do
        age=$(file_age_min "$f")
        sz=$(stat -c '%s' "$f" 2>/dev/null || echo 0)
        printf "  %-50s  %8d bytes  (%s)\n" "$(basename "$f")" "$sz" "$age"
      done

# ----------------------------------------------------------------------------
# Current queue
# ----------------------------------------------------------------------------
echo ""
echo "=== CURRENT QUEUE ==="
squeue -u "$USER" -o "%.18i %.12j %.2t %.10M %.10L %.20R" 2>/dev/null | head -40 || echo "  (squeue unavailable)"

# ----------------------------------------------------------------------------
# Quick health summary at the bottom
# ----------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo " HEADLINE"
echo "=============================================================================="

n_running=$(squeue -u "$USER" -h -t R 2>/dev/null | wc -l)
n_pending=$(squeue -u "$USER" -h -t PD 2>/dev/null | wc -l)
echo "  Running jobs:  $n_running"
echo "  Pending jobs:  $n_pending"

# Headline status
echo ""
PETRO_DONE=0
EQ_DONE=0
LSTM_DONE=0
[ "$PT_TRAIN_COUNT" -eq 150 ] && PETRO_DONE=1
[ "$EQ_TRAIN_COUNT" -eq 150 ] && EQ_DONE=1
[ "$LSTM_T1_COUNT" -eq 25 ] && [ "$LSTM_T2_COUNT" -eq 25 ] && LSTM_DONE=1

echo "  Petro training:    $([ $PETRO_DONE -eq 1 ] && echo "READY" || echo "$PT_TRAIN_COUNT/150")"
echo "  Petro eval 1104:   $([ -f "${EVAL_DIR}/summary.json" ] && echo "READY" || echo "NOT YET")"
echo "  Equities training: $([ $EQ_DONE -eq 1 ] && echo "READY" || echo "$EQ_TRAIN_COUNT/150")"
echo "  LSTM T1:           $([ "$LSTM_T1_COUNT" -eq 25 ] && echo "READY" || echo "$LSTM_T1_COUNT/25")"
echo "  LSTM T2:           $([ "$LSTM_T2_COUNT" -eq 25 ] && echo "READY" || echo "$LSTM_T2_COUNT/25")"

echo "=============================================================================="
