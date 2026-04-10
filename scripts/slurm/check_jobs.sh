#!/bin/bash
# Post-mortem analysis of all recently submitted jobs.
# Usage: bash scripts/slurm/check_jobs.sh

cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"

echo "============================================"
echo " JOB STATUS REPORT  $(date)"
echo "============================================"

# Jobs we submitted (latest, from log_1004_2)
PETRO_PRE=3898498        # still relevant: COMPLETED, kept for sanity
PETRO_TRAIN=3898499      # still relevant: 149/150 COMPLETED
EQ_SETUP=3904829         # NEW: equities qmax setup (configs + tasklist)
EQ_PRE=3904830           # NEW: equities qmax precompute (ARRAY 0-149%75)
EQ_TRAIN=3904831         # NEW: equities qmax training (ARRAY 0-149%75)
LSTM_T1=3904834          # NEW: lstm tier1 array
LSTM_T2=3904835          # NEW: lstm tier2 array

check_precompute() {
  local name="$1"
  local jobid="$2"
  local glob="$3"
  echo ""
  echo "--- ${name} (${jobid}) ---"
  local out="results/slurm/${glob}_${jobid}.out"
  local err="results/slurm/${glob}_${jobid}.err"
  if [ ! -f "$out" ]; then
    echo "  .out not found: $out"
    return
  fi
  # Look for final status
  grep -E "State:|Tasks:|Failed:|Complete|COMPLETED|FAILED|TIMEOUT|OUT_OF_MEMORY" "$out" | tail -15
  # Last error lines
  if [ -f "$err" ]; then
    local n_err=$(wc -l < "$err")
    if [ "$n_err" -gt 0 ]; then
      echo "  [.err tail:]"
      tail -10 "$err" | sed 's/^/    /'
    fi
  fi
}

check_array() {
  local name="$1"
  local jobid="$2"
  local glob="$3"
  echo ""
  echo "--- ${name} (${jobid}) ---"
  local out_files=$(ls results/slurm/${glob}_${jobid}_*.out 2>/dev/null)
  if [ -z "$out_files" ]; then
    echo "  No .out files found"
    return
  fi
  local total=$(echo "$out_files" | wc -l)
  local completed=0
  local failed=0
  local oom=0
  local timeout=0
  local running=0
  for f in $out_files; do
    if grep -q "State: COMPLETED" "$f" 2>/dev/null; then
      completed=$((completed+1))
    elif grep -q "State: FAILED" "$f" 2>/dev/null; then
      failed=$((failed+1))
    elif grep -q "State: OUT_OF_MEMORY" "$f" 2>/dev/null; then
      oom=$((oom+1))
    elif grep -q "State: TIMEOUT" "$f" 2>/dev/null; then
      timeout=$((timeout+1))
    else
      running=$((running+1))
    fi
  done
  echo "  Total .out files: ${total}"
  echo "  Completed: ${completed}"
  echo "  Failed:    ${failed}"
  echo "  OOM:       ${oom}"
  echo "  Timeout:   ${timeout}"
  echo "  Running/unknown: ${running}"

  # Show first failure error if any
  if [ "$failed" -gt 0 ] || [ "$oom" -gt 0 ]; then
    local first_bad=$(grep -l -E "State: (FAILED|OUT_OF_MEMORY)" results/slurm/${glob}_${jobid}_*.out 2>/dev/null | head -1)
    if [ -n "$first_bad" ]; then
      local bad_err="${first_bad%.out}.err"
      echo "  [First failure: $(basename $first_bad)]"
      if [ -f "$bad_err" ]; then
        tail -5 "$bad_err" | sed 's/^/    /'
      fi
    fi
  fi

  # Show first completed summary if any
  if [ "$completed" -gt 0 ]; then
    local first_ok=$(grep -l "State: COMPLETED" results/slurm/${glob}_${jobid}_*.out 2>/dev/null | head -1)
    if [ -n "$first_ok" ]; then
      echo "  [First success: $(basename $first_ok)]"
      grep -E "test_J|best_val|elapsed|Wall-clock" "$first_ok" 2>/dev/null | head -5 | sed 's/^/    /'
    fi
  fi
}

check_precompute "Petroleum precompute" "${PETRO_PRE}" "pqm_pre"
check_array     "Petroleum training"   "${PETRO_TRAIN}" "pt_qm"
check_precompute "Equities setup"      "${EQ_SETUP}" "eqm_setup"
check_array     "Equities precompute"  "${EQ_PRE}" "eqm_pre"
check_array     "Equities training"    "${EQ_TRAIN}" "eq_qm"
check_array     "LSTM Tier 1"          "${LSTM_T1}" "lstm_t1"
check_array     "LSTM Tier 2"          "${LSTM_T2}" "lstm_t2"

echo ""
echo "============================================"
echo "--- Current queue ---"
squeue -u $USER 2>/dev/null

echo ""
echo "--- Feature directory progress ---"
P_DONE=$(ls results/phase2/features/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
E_DONE=$(ls results/equities/V_MA/features/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
LSTM_T1_RESULTS=$(ls results/phase2/runs/20260224_123331/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json 2>/dev/null | wc -l)
LSTM_T2_RESULTS=$(ls results/phase2/runs/20260301_141024/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json 2>/dev/null | wc -l)
echo "  Petroleum precompute files:  ${P_DONE}/150"
echo "  Equities precompute files:   ${E_DONE}/150"
echo "  LSTM Tier 1 summaries:       ${LSTM_T1_RESULTS}/25"
echo "  LSTM Tier 2 summaries:       ${LSTM_T2_RESULTS}/25"

echo "============================================"
