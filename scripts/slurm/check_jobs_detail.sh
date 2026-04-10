#!/bin/bash
# Exhaustive per-task analysis of all jobs.
# Usage: bash scripts/slurm/check_jobs_detail.sh
# Output is auto-saved to results/slurm/detailed_check.log

cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"
mkdir -p results/slurm
LOG=results/slurm/detailed_check.log
exec > >(tee "${LOG}") 2>&1

PETRO_PRE=3898498        # Petroleum precompute (still relevant: COMPLETED)
PETRO_TRAIN=3898499      # Petroleum training (149/150 COMPLETED)
EQ_SETUP=3904829         # NEW: equities setup (single-job)
EQ_PRE=3904830           # NEW: equities precompute (ARRAY 0-149%75)
EQ_TRAIN=3904831         # NEW: equities training (ARRAY 0-149%75)
LSTM_T1=3904834          # NEW: lstm tier1 array
LSTM_T2=3904835          # NEW: lstm tier2 array

echo "################################################################"
echo "# EXHAUSTIVE JOB ANALYSIS  $(date)"
echo "################################################################"

# ========================================
# Helper: extract per-task metrics
# ========================================
extract_task_metrics() {
  local f="$1"
  if [ ! -f "$f" ]; then return; fi
  local state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
  local exitcode=$(grep "exit code" "$f" | head -1 | grep -oE "exit code [0-9]+")
  local mem=$(grep "Memory Utilized" "$f" | head -1 | awk '{print $3, $4}')
  local memeff=$(grep "Memory Efficiency" "$f" | head -1 | awk '{print $3}')
  local walltime=$(grep "Wall-clock" "$f" | head -1 | awk '{print $NF}')
  local cpuutil=$(grep "CPU Utilized" "$f" | head -1 | awk '{print $3}')
  local cpueff=$(grep "CPU Efficiency" "$f" | head -1 | awk '{print $3}')
  local node=$(grep "NodeName" "$f" | head -1 | cut -d= -f2)
  echo "state=${state:-UNK} mem=${mem:-?} memeff=${memeff:-?} wall=${walltime:-?} cpu=${cpuutil:-?} cpueff=${cpueff:-?} node=${node:-?} ${exitcode:-}"
}

extract_err_summary() {
  local f="$1"
  if [ ! -f "$f" ]; then return; fi
  # Last traceback
  if grep -q "Traceback" "$f" 2>/dev/null; then
    echo "  [traceback]"
    sed -n '/Traceback/,$p' "$f" | tail -15 | sed 's/^/    /'
  elif grep -q "Killed" "$f" 2>/dev/null; then
    echo "  [killed]"
    grep "Killed" "$f" | tail -2 | sed 's/^/    /'
  elif grep -q "oom_kill" "$f" 2>/dev/null; then
    echo "  [oom]"
    grep "oom_kill" "$f" | tail -2 | sed 's/^/    /'
  elif grep -q "TIME LIMIT" "$f" 2>/dev/null; then
    echo "  [timeout]"
    grep "TIME LIMIT" "$f" | tail -2 | sed 's/^/    /'
  fi
}

# ========================================
# SECTION 1: PETROLEUM PRECOMPUTE
# ========================================
echo ""
echo "################################################################"
echo "# 1. PETROLEUM PRECOMPUTE (${PETRO_PRE})"
echo "################################################################"
echo ""
echo "=== Job-level stats ==="
grep -E "State:|Wall-clock|Memory Util|Memory Eff|CPU Util|CPU Eff|Tasks:|Failed:|Time:|Total:|NodeName" results/slurm/pqm_pre_${PETRO_PRE}.out 2>/dev/null | head -30

echo ""
echo "=== Config generation ==="
grep -E "Generated.*configs|Loaded.*grid|Written.*configs" results/slurm/pqm_pre_${PETRO_PRE}.out 2>/dev/null

echo ""
echo "=== Task start/done count ==="
n_start=$(grep -c "\[precompute\].*start" results/slurm/pqm_pre_${PETRO_PRE}.out 2>/dev/null)
n_done=$(grep -c "\[precompute\].*done" results/slurm/pqm_pre_${PETRO_PRE}.out 2>/dev/null)
echo "Tasks started: ${n_start}"
echo "Tasks done:    ${n_done}"

echo ""
echo "=== Errors in .err ==="
if [ -f "results/slurm/pqm_pre_${PETRO_PRE}.err" ]; then
  n_err=$(wc -l < "results/slurm/pqm_pre_${PETRO_PRE}.err")
  echo "err file lines: ${n_err}"
  if [ "$n_err" -gt 0 ]; then
    echo "Last 10 lines:"
    tail -10 "results/slurm/pqm_pre_${PETRO_PRE}.err" | sed 's/^/  /'
  fi
fi

# ========================================
# SECTION 2: PETROLEUM TRAINING
# ========================================
echo ""
echo "################################################################"
echo "# 2. PETROLEUM TRAINING (${PETRO_TRAIN})"
echo "################################################################"
echo ""
total=$(ls results/slurm/pt_qm_${PETRO_TRAIN}_*.out 2>/dev/null | wc -l)
echo "Total .out files: ${total}"

echo ""
echo "=== State distribution ==="
for f in results/slurm/pt_qm_${PETRO_TRAIN}_*.out; do
  grep -oE "State: [A-Z_]+" "$f" 2>/dev/null | head -1
done | sort | uniq -c

echo ""
echo "=== Wall-clock distribution (min/median/max) ==="
grep -h "Wall-clock" results/slurm/pt_qm_${PETRO_TRAIN}_*.out 2>/dev/null | awk '{print $NF}' | sort -u > /tmp/pt_wall.txt
echo "Unique walltimes:"
cat /tmp/pt_wall.txt | head -20

echo ""
echo "=== Memory peak distribution ==="
grep -h "Memory Utilized" results/slurm/pt_qm_${PETRO_TRAIN}_*.out 2>/dev/null | awk '{print $3, $4}' | sort | uniq -c | sort -rn | head -15

echo ""
echo "=== CPU efficiency ==="
grep -h "CPU Efficiency" results/slurm/pt_qm_${PETRO_TRAIN}_*.out 2>/dev/null | awk '{print $3}' | sort | uniq -c | sort -rn | head -10

echo ""
echo "=== test_J distribution (sorted, all 150 tasks) ==="
for f in results/slurm/pt_qm_${PETRO_TRAIN}_*.out; do
  taskid=$(basename "$f" .out | sed "s/pt_qm_${PETRO_TRAIN}_//")
  val_j=$(grep -oE "best_val_J=[0-9.-]+" "$f" | head -1 | sed 's/best_val_J=//')
  test_j=$(grep -oE "test_J=[0-9.-]+" "$f" | head -1 | sed 's/test_J=//')
  if [ -n "$val_j" ]; then
    echo "$taskid val=${val_j} test=${test_j}"
  fi
done | sort -t= -k3 -n | head -10
echo "---"
for f in results/slurm/pt_qm_${PETRO_TRAIN}_*.out; do
  taskid=$(basename "$f" .out | sed "s/pt_qm_${PETRO_TRAIN}_//")
  val_j=$(grep -oE "best_val_J=[0-9.-]+" "$f" | head -1 | sed 's/best_val_J=//')
  test_j=$(grep -oE "test_J=[0-9.-]+" "$f" | head -1 | sed 's/test_J=//')
  if [ -n "$val_j" ]; then
    echo "$taskid val=${val_j} test=${test_j}"
  fi
done | sort -t= -k3 -n | tail -10

echo ""
echo "=== Tasks WITHOUT test_J (failed or incomplete) ==="
for f in results/slurm/pt_qm_${PETRO_TRAIN}_*.out; do
  if ! grep -q "test_J" "$f" 2>/dev/null; then
    taskid=$(basename "$f" .out | sed "s/pt_qm_${PETRO_TRAIN}_//")
    state=$(grep -oE "State: [A-Z_]+" "$f" | head -1)
    echo "  task ${taskid}: ${state:-UNKNOWN}"
  fi
done

echo ""
echo "=== Sample of .err contents (any non-empty) ==="
for f in results/slurm/pt_qm_${PETRO_TRAIN}_*.err; do
  if [ -s "$f" ]; then
    taskid=$(basename "$f" .err | sed "s/pt_qm_${PETRO_TRAIN}_//")
    n=$(wc -l < "$f")
    if [ "$n" -gt 0 ]; then
      echo "--- task ${taskid} .err (${n} lines) ---"
      tail -5 "$f" | sed 's/^/  /'
      break  # just show first non-empty for brevity
    fi
  fi
done

# ========================================
# SECTION 3a: EQUITIES SETUP (single-job)
# ========================================
echo ""
echo "################################################################"
echo "# 3a. EQUITIES SETUP (${EQ_SETUP})"
echo "################################################################"
echo ""
SET_OUT="results/slurm/eqm_setup_${EQ_SETUP}.out"
SET_ERR="results/slurm/eqm_setup_${EQ_SETUP}.err"
echo "=== Setup .out ==="
if [ -f "$SET_OUT" ]; then
  cat "$SET_OUT"
else
  echo "  (file not found: $SET_OUT)"
fi
echo ""
echo "=== Setup .err ==="
if [ -f "$SET_ERR" ]; then
  if [ -s "$SET_ERR" ]; then
    cat "$SET_ERR"
  else
    echo "  (empty)"
  fi
else
  echo "  (file not found: $SET_ERR)"
fi

# ========================================
# SECTION 3b: EQUITIES PRECOMPUTE (ARRAY)
# ========================================
echo ""
echo "################################################################"
echo "# 3b. EQUITIES PRECOMPUTE (${EQ_PRE}, ARRAY)"
echo "################################################################"
echo ""
total=$(ls results/slurm/eqm_pre_${EQ_PRE}_*.out 2>/dev/null | wc -l)
echo "Total array .out files: ${total} (expected 150)"

echo ""
echo "=== State distribution ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  grep -oE "State: [A-Z_]+" "$f" 2>/dev/null | head -1
done | sort | uniq -c

echo ""
echo "=== Failed/OOM/Timeout task IDs ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
  case "$state" in
    FAILED|OUT_OF_MEMORY|TIMEOUT)
      tid=$(basename "$f" .out | sed "s/eqm_pre_${EQ_PRE}_//")
      gp=$(grep "eqm-pre" "$f" | head -1 | grep -oE "gp_[0-9]+")
      seed=$(grep "eqm-pre" "$f" | head -1 | grep -oE "seed=[0-9]")
      mem=$(grep "Memory Utilized" "$f" | head -1 | awk '{print $3, $4}')
      memeff=$(grep "Memory Efficiency" "$f" | head -1 | awk '{print $3}')
      wall=$(grep "Wall-clock" "$f" | head -1 | awk '{print $NF}')
      echo "  task=${tid} ${gp} ${seed} state=${state} mem=${mem} memeff=${memeff} wall=${wall}"
      ;;
  esac
done | head -30

echo ""
echo "=== First failing task .err (full) ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
  case "$state" in
    FAILED|OUT_OF_MEMORY|TIMEOUT)
      tid=$(basename "$f" .out | sed "s/eqm_pre_${EQ_PRE}_//")
      err="results/slurm/eqm_pre_${EQ_PRE}_${tid}.err"
      echo "--- task ${tid} (state=${state}) ---"
      echo "  .out tail:"
      tail -20 "$f" | sed 's/^/    /'
      if [ -s "$err" ]; then
        echo "  .err tail:"
        tail -20 "$err" | sed 's/^/    /'
      else
        echo "  .err is empty"
      fi
      break
      ;;
  esac
done

echo ""
echo "=== First COMPLETED task summary ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  if grep -q "State: COMPLETED" "$f" 2>/dev/null; then
    tid=$(basename "$f" .out | sed "s/eqm_pre_${EQ_PRE}_//")
    echo "--- task ${tid} ---"
    grep -E "Memory Util|Memory Eff|Wall-clock|CPU Util|CPU Eff" "$f" | sed 's/^/  /'
    break
  fi
done

echo ""
echo "=== Walltime distribution (completed only) ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  if grep -q "State: COMPLETED" "$f" 2>/dev/null; then
    grep "Wall-clock" "$f" | head -1 | awk '{print $NF}'
  fi
done | sort | uniq -c | head -15

echo ""
echo "=== Memory peak (any state) ==="
for f in results/slurm/eqm_pre_${EQ_PRE}_*.out; do
  [ -f "$f" ] || continue
  grep "Memory Utilized" "$f" | head -1 | awk '{print $3, $4}'
done | sort | uniq -c | sort -rn | head -15

# ========================================
# SECTION 4: EQUITIES TRAINING (if exists)
# ========================================
echo ""
echo "################################################################"
echo "# 4. EQUITIES TRAINING (${EQ_TRAIN}, ARRAY)"
echo "################################################################"
total=$(ls results/slurm/eq_qm_${EQ_TRAIN}_*.out 2>/dev/null | wc -l)
echo "Total .out files: ${total} (0 = never started due to DependencyNeverSatisfied)"

# ========================================
# SECTION 5: LSTM TIER 1
# ========================================
echo ""
echo "################################################################"
echo "# 5. LSTM TIER 1 (${LSTM_T1})"
echo "################################################################"
echo ""
echo "=== Per-task detail (25 tasks) ==="
printf "%-4s %-20s %-10s %-10s %-12s %-10s %-10s %s\n" "task" "state" "H" "seed" "mem" "memeff" "walltime" "epochs_done"
for i in $(seq 0 24); do
  f="results/slurm/lstm_t1_${LSTM_T1}_${i}.out"
  if [ -f "$f" ]; then
    state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
    mem=$(grep "Memory Utilized" "$f" | head -1 | awk '{print $3 $4}')
    memeff=$(grep "Memory Efficiency" "$f" | head -1 | awk '{print $3}')
    walltime=$(grep "Wall-clock" "$f" | head -1 | awk '{print $NF}')
    h=$(grep "lstm-t1.*H=" "$f" | head -1 | awk '{print $3}' | sed 's/H=//')
    seed=$(grep "lstm-t1.*H=" "$f" | head -1 | awk '{print $4}' | sed 's/seed=//')
    # How many restarts reached? How many epoch log lines?
    epochs=$(grep -c "ep=" "$f" 2>/dev/null)
    restart=$(grep -oE "restart [0-9]+/[0-9]+" "$f" | tail -1)
    printf "%-4d %-20s %-10s %-10s %-12s %-10s %-10s %-20s %s\n" "$i" "${state:-UNK}" "${h:-?}" "${seed:-?}" "${mem:-?}" "${memeff:-?}" "${walltime:-?}" "${epochs:-0} evals" "${restart:-?}"
  fi
done

echo ""
echo "=== Completed task summary files ==="
for f in results/phase2/runs/20260224_123331/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json; do
  if [ -f "$f" ]; then
    python3 -c "
import json
d = json.load(open('$f'))
print(f'  H={d[\"H\"]:.3f} seed={d[\"seed\"]}: test_J={d[\"test_J\"]:.6f} val_J={d[\"best_val_J\"]:.6f} elapsed={d[\"elapsed_s\"]:.0f}s')
"
  fi
done

echo ""
echo "=== LSTM T1 training progress snapshots (last epoch line per task) ==="
for i in $(seq 0 24); do
  f="results/slurm/lstm_t1_${LSTM_T1}_${i}.out"
  if [ -f "$f" ]; then
    last_ep=$(grep "ep=" "$f" | tail -1)
    if [ -n "$last_ep" ]; then
      h=$(grep "lstm-t1.*H=" "$f" | head -1 | awk '{print $3}')
      printf "  task %2d %s  %s\n" "$i" "${h}" "${last_ep}"
    fi
  fi
done

echo ""
echo "=== LSTM T1 err files (first non-empty) ==="
for i in $(seq 0 24); do
  f="results/slurm/lstm_t1_${LSTM_T1}_${i}.err"
  if [ -s "$f" ]; then
    echo "--- task $i .err ---"
    tail -10 "$f" | sed 's/^/  /'
    break
  fi
done

echo ""
echo "=== LSTM T1 memory peak by H value ==="
for i in $(seq 0 24); do
  f="results/slurm/lstm_t1_${LSTM_T1}_${i}.out"
  if [ -f "$f" ]; then
    h=$(grep "lstm-t1.*H=" "$f" | head -1 | awk '{print $3}' | sed 's/H=//')
    mem=$(grep "Memory Utilized" "$f" | head -1 | awk '{print $3}' | sed 's/GB//' | sed 's/MB/0/')
    state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
    if [ -n "$mem" ] && [ -n "$h" ]; then
      echo "$h $mem $state"
    fi
  fi
done | sort -n | awk '
{
  h=$1; mem=$2; state=$3
  if (!(h in count)) count[h]=0
  count[h]++
  if (mem > max[h]) max[h]=mem
  if (state == "OUT_OF_MEMORY") oom[h]++
}
END {
  print "  H      count  max_mem_GB  n_oom"
  for (h in count) printf "  %-6s %-6d %-11s %d\n", h, count[h], max[h], oom[h]+0
}' | sort

# ========================================
# SECTION 6: LSTM TIER 2
# ========================================
echo ""
echo "################################################################"
echo "# 6. LSTM TIER 2 (${LSTM_T2})"
echo "################################################################"
echo ""
echo "=== Per-task detail ==="
printf "%-4s %-20s %-10s %-10s %-12s %-10s %-10s\n" "task" "state" "H" "seed" "mem" "memeff" "walltime"
for i in $(seq 0 24); do
  f="results/slurm/lstm_t2_${LSTM_T2}_${i}.out"
  if [ -f "$f" ]; then
    state=$(grep -oE "State: [A-Z_]+" "$f" | head -1 | sed 's/State: //')
    mem=$(grep "Memory Utilized" "$f" | head -1 | awk '{print $3 $4}')
    memeff=$(grep "Memory Efficiency" "$f" | head -1 | awk '{print $3}')
    walltime=$(grep "Wall-clock" "$f" | head -1 | awk '{print $NF}')
    h=$(grep "lstm-t2.*H=" "$f" | head -1 | awk '{print $3}' | sed 's/H=//')
    seed=$(grep "lstm-t2.*H=" "$f" | head -1 | awk '{print $4}' | sed 's/seed=//')
    printf "%-4d %-20s %-10s %-10s %-12s %-10s %-10s\n" "$i" "${state:-UNK}" "${h:-?}" "${seed:-?}" "${mem:-?}" "${memeff:-?}" "${walltime:-?}"
  fi
done

echo ""
echo "=== LSTM T2 err files (first non-empty) ==="
for i in $(seq 0 24); do
  f="results/slurm/lstm_t2_${LSTM_T2}_${i}.err"
  if [ -s "$f" ]; then
    echo "--- task $i .err ---"
    tail -10 "$f" | sed 's/^/  /'
    break
  fi
done

# ========================================
# SECTION 7: FEATURE DIRECTORY STATE
# ========================================
echo ""
echo "################################################################"
echo "# 7. FEATURE DIRECTORIES"
echo "################################################################"
echo ""
P_DONE=$(ls results/phase2/features/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
E_DONE=$(ls results/equities/V_MA/features/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
echo "Petroleum precompute files:  ${P_DONE}/150"
echo "Equities precompute files:   ${E_DONE}/150"

echo ""
echo "=== Equities: which gp_IDX have all 3 seeds done? ==="
for i in $(seq -w 0 49); do
  cnt=$(ls results/equities/V_MA/features/eq_vma_qm_gp${i}/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
  if [ "$cnt" -eq 0 ]; then
    echo "  gp_${i}: MISSING (0/3)"
  elif [ "$cnt" -lt 3 ]; then
    echo "  gp_${i}: partial (${cnt}/3)"
  fi
done | head -30

# ========================================
# SECTION 8: RUN DIRECTORIES (completed training runs)
# ========================================
echo ""
echo "################################################################"
echo "# 8. TRAINING RUN DIRECTORIES"
echo "################################################################"
echo ""
PT_RUNS=$(ls results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | wc -l)
EQ_RUNS=$(ls results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | wc -l)
LSTM_T1_RUNS=$(ls results/phase2/runs/20260224_123331/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json 2>/dev/null | wc -l)
LSTM_T2_RUNS=$(ls results/phase2/runs/20260301_141024/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_alstm/summary.json 2>/dev/null | wc -l)
echo "Petroleum Q-MAX training summaries: ${PT_RUNS}/150"
echo "Equities Q-MAX training summaries:  ${EQ_RUNS}/150"
echo "LSTM Tier 1 summaries:              ${LSTM_T1_RUNS}/25"
echo "LSTM Tier 2 summaries:              ${LSTM_T2_RUNS}/25"

echo ""
echo "=== Petroleum training summary stats (if available) ==="
if [ "$PT_RUNS" -gt 0 ]; then
  python3 <<'EOF'
import json, glob
files = glob.glob('results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json')
if files:
    tests = []
    vals = []
    for f in files:
        try:
            d = json.load(open(f))
            if 'test_J' in d: tests.append(d['test_J'])
            if 'best_val_J' in d: vals.append(d['best_val_J'])
        except: pass
    if tests:
        tests.sort()
        print(f'  test_J: n={len(tests)} min={tests[0]:.6f} median={tests[len(tests)//2]:.6f} max={tests[-1]:.6f}')
    if vals:
        vals.sort()
        print(f'  val_J:  n={len(vals)} min={vals[0]:.6f} median={vals[len(vals)//2]:.6f} max={vals[-1]:.6f}')
EOF
fi

# ========================================
# SECTION 9: CURRENT QUEUE
# ========================================
echo ""
echo "################################################################"
echo "# 9. CURRENT QUEUE"
echo "################################################################"
squeue -u $USER 2>/dev/null

# ========================================
# SECTION 10: DISK USAGE
# ========================================
echo ""
echo "################################################################"
echo "# 10. DISK USAGE"
echo "################################################################"
du -sh results/phase2/features 2>/dev/null
du -sh results/phase2/runs 2>/dev/null
du -sh results/phase2/runs_qmax 2>/dev/null
du -sh results/equities/V_MA/features 2>/dev/null
du -sh results/equities/V_MA/runs_qmax 2>/dev/null
du -sh results/slurm 2>/dev/null

echo ""
echo "################################################################"
echo "# END OF REPORT"
echo "################################################################"
