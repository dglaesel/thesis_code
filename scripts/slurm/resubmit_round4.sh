#!/bin/bash
# Round 4: Resubmit ALL remaining Tier 2 training + filtration K=1000.
#
# Lessons from prior rounds:
#   - Round 2: 20-25 concurrent tasks → I/O contention → 0 completions
#   - Round 3: per-H with 5 concurrent → works (d3: 4/25, d4: 6/25)
#   - Memory was never the bottleneck (32-62% utilization)
#   - Per-task DNN time: ~10-20h, alin: ~1-2h (estimated)
#
# Strategy: split into per-(ARCH, N, H) jobs, each running 5 seeds.
#   - 5 concurrent tasks per job (1 per seed)
#   - 6 CPUs, low memory, no contention
#   - Smaller jobs = faster queue scheduling
#
# Resource table (5 concurrent tasks) — Round 5 (post Bus-error diagnosis):
#   Round 4 had 72 Bus errors across ALL memory levels (16G-50G).
#   Root cause: 5 concurrent seeds × ~8GB features each exceeded cgroup limits.
#   Fix: scale memory by N (logsig dim drives feature size), roughly 2× Round 4.
#
#   ┌──────┬───┬───────┬──────────┬──────────────────────────────────┐
#   │ Arch │ N │ Mem   │ Walltime │ Reasoning                        │
#   ├──────┼───┼───────┼──────────┼──────────────────────────────────┤
#   │ alin │ 1 │ 32G   │ 10h      │ 5 seeds × small logsig           │
#   │ alin │ 2 │ 40G   │ 10h      │ 5 seeds × moderate logsig        │
#   │ alin │ 3 │ 56G   │ 10h      │ 5 seeds × larger logsig          │
#   │ alin │ 4 │ 72G   │ 10h      │ 5 seeds × full logsig dim        │
#   │ adnn │ 1 │ 40G   │ 16h      │ alin baseline + DNN overhead     │
#   │ adnn │ 2 │ 56G   │ 16h      │ alin baseline + DNN overhead     │
#   │ adnn │ 3 │ 80G   │ 24h      │ alin baseline + DNN overhead     │
#   │ adnn │ 4 │ 96G   │ 24h      │ alin baseline + DNN overhead     │
#   └──────┴───┴───────┴──────────┴──────────────────────────────────┘
#
# Jobs submitted:
#   Main training: 8 combos × 5 H = 40 jobs (5 seeds each)
#   Filtration:    K=1000 training = 1 job (5 concurrent, 24h)
#   Total:         41 jobs
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/resubmit_round4.sh [RUN_ID]

set -euo pipefail

# --- Accept RUN_ID ---
if [ -n "${1:-}" ]; then
  RUN_ID="$1"
elif [ -z "${RUN_ID:-}" ]; then
  RUN_ID=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep -v '_filtK' \
    | sort -u -r | head -1)
  if [ -z "$RUN_ID" ]; then
    echo "ERROR: No Tier 2 features found. Pass RUN_ID as argument."
    exit 1
  fi
  echo "[auto-detect] RUN_ID: ${RUN_ID}"
fi

RUNS="results/phase2/runs"
SCRIPT="scripts/slurm/phase2_tier2_train_perH.sbatch"

echo "============================================================"
echo " Resubmit Round 4 — RUN_ID: ${RUN_ID}"
echo "============================================================"
echo ""

# --- Cancel zombie jobs ---
echo "[cleanup] Cancelling DependencyNeverSatisfied jobs..."
CANCELLED=0
for JOB in $(squeue -u "$USER" -h -t PD -o "%i %r" 2>/dev/null | grep DependencyNeverSatisfied | awk '{print $1}'); do
  scancel "${JOB}" 2>/dev/null && CANCELLED=$((CANCELLED + 1))
done
echo "  Cancelled ${CANCELLED} zombie jobs"
echo ""

mkdir -p results/slurm

# --- Detect running jobs to avoid duplicate submissions ---
RUNNING_JOBS=$(squeue -u "$USER" -h -t R -o "%j" 2>/dev/null || true)
SKIP_D4=false
SKIP_FILT_K500=false

if echo "$RUNNING_JOBS" | grep -q "t2-d4"; then
  SKIP_D4=true
  echo "[detect] t2-d4 jobs still running — skipping adnn N=4"
fi
if echo "$RUNNING_JOBS" | grep -q "filt-trn"; then
  SKIP_FILT_K500=true
  echo "[detect] filt-trn job still running — skipping K=500 training"
fi
echo ""

# --- Resource lookup ---
get_mem() {
  local ARCH=$1 N=$2
  case "${ARCH}" in
    alin)
      case "${N}" in
        1) echo "32G" ;;
        2) echo "40G" ;;
        3) echo "56G" ;;
        4) echo "72G" ;;
      esac ;;
    adnn)
      case "${N}" in
        1) echo "40G" ;;
        2) echo "56G" ;;
        3) echo "80G" ;;
        4) echo "96G" ;;
      esac ;;
  esac
}

get_time() {
  local ARCH=$1 N=$2
  case "${ARCH}" in
    alin) echo "10:00:00" ;;
    adnn)
      case "${N}" in
        1) echo "16:00:00" ;;
        2) echo "16:00:00" ;;
        3) echo "24:00:00" ;;
        4) echo "24:00:00" ;;
      esac ;;
  esac
}

get_jobname() {
  local ARCH=$1 N=$2 H=$3
  local H_SHORT=$(echo "$H" | sed 's/0\.//')
  case "${ARCH}" in
    alin) echo "t2-a${N}-${H_SHORT}" ;;
    adnn) echo "t2-d${N}-${H_SHORT}" ;;
  esac
}

# Expected epochs per arch (for stale detection)
expected_epochs() {
  case "$1" in
    alin) echo 1500 ;;
    adnn) echo 1560 ;;  # 1500 + (3-1)*30 audition
  esac
}

# --- Check what's already done (epoch-validated) ---
H_VALUES=(0.125 0.25 0.375 0.5 0.75)
N_VALUES=(1 2 3 4)
ARCH_VALUES=(alin adnn)
SEED_LIST=(0 1 2 3 4)

count_done() {
  local ARCH=$1 N=$2 H=$3
  local HD="H_$(echo $H | sed 's/\./p/')"
  local EXP=$(expected_epochs $ARCH)
  local DONE=0
  for S in "${SEED_LIST[@]}"; do
    F="${RUNS}/${RUN_ID}/tier_T2/level_L1/${HD}/seed_${S}/integrator_exact/N_${N}/arch_${ARCH}/summary.json"
    if [ -f "$F" ]; then
      EP=$(python3 -c "import json; print(json.load(open('${F}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      [ "${EP}" = "${EXP}" ] && DONE=$((DONE+1))
    fi
  done
  echo $DONE
}

# ==============================================================
# PART 1: Main training (per-H jobs)
# ==============================================================
echo "============================================================"
echo " Part 1: Main training (per ARCH × N × H)"
echo "============================================================"
echo ""

TOTAL_JOBS=0
SKIPPED=0

printf "  %-6s %-3s %-7s %-5s %-6s %-10s %s\n" "Arch" "N" "H" "Done" "Mem" "Time" "Action"
printf "  %-6s %-3s %-7s %-5s %-6s %-10s %s\n" "----" "--" "-----" "----" "-----" "---------" "------"

for ARCH in "${ARCH_VALUES[@]}"; do
  for N in "${N_VALUES[@]}"; do
    MEM=$(get_mem $ARCH $N)
    TIME=$(get_time $ARCH $N)

    for H in "${H_VALUES[@]}"; do
      DONE=$(count_done $ARCH $N $H)
      JNAME=$(get_jobname $ARCH $N $H)

      if [ "$DONE" -eq 5 ]; then
        printf "  %-6s %-3s %-7s %s/5   %-6s %-10s SKIP (done)\n" "$ARCH" "$N" "$H" "$DONE" "$MEM" "$TIME"
        SKIPPED=$((SKIPPED+1))
        continue
      fi

      if [ "${ARCH}" = "adnn" ] && [ "${N}" = "4" ] && [ "${SKIP_D4}" = "true" ]; then
        printf "  %-6s %-3s %-7s %s/5   %-6s %-10s SKIP (running)\n" "$ARCH" "$N" "$H" "$DONE" "$MEM" "$TIME"
        SKIPPED=$((SKIPPED+1))
        continue
      fi

      JOB=$(
        sbatch --parsable \
          --job-name="${JNAME}" \
          --time="${TIME}" \
          --mem="${MEM}" \
          --export=ALL,RUN_ID="${RUN_ID}",ARCH="${ARCH}",N="${N}",H="${H}" \
          "${SCRIPT}"
      )
      printf "  %-6s %-3s %-7s %s/5   %-6s %-10s job %s\n" "$ARCH" "$N" "$H" "$DONE" "$MEM" "$TIME" "$JOB"
      TOTAL_JOBS=$((TOTAL_JOBS+1))
    done
  done
done

echo ""
echo "  Submitted: ${TOTAL_JOBS} jobs, skipped: ${SKIPPED} (done or running)"

# ==============================================================
# PART 2: Filtration training
# ==============================================================
echo ""
echo "============================================================"
echo " Part 2: Filtration training"
echo "============================================================"

# --- K=500: skip if still running ---
if [ "${SKIP_FILT_K500}" = "true" ]; then
  echo "  K=500: running — skipped"
else
  FILT_RUN_500="${RUN_ID}_filtK500"
  # Check if any training results exist with correct epochs
  FILT500_DONE=$(find "${RUNS}/${FILT_RUN_500}" -name summary.json 2>/dev/null | wc -l)
  if [ "$FILT500_DONE" -ge 10 ]; then
    echo "  K=500: ${FILT500_DONE}/10 results — skipped (done)"
  else
    TRN500=$(
      sbatch --parsable \
        --mem=96G \
        --time=24:00:00 \
        --cpus-per-task=6 \
        --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500,MAX_PARALLEL=5 \
        scripts/slurm/phase2_filtration_train.sbatch
    )
    echo "  [submit] K=500 train:  job ${TRN500}  (10 tasks, MAX_PARALLEL=5, 96G, 24h)"
    TOTAL_JOBS=$((TOTAL_JOBS+1))
  fi
fi

# --- K=1000 ---

FILT_RUN_1000="${RUN_ID}_filtK1000"
FEAT_1000="results/phase2/features/${FILT_RUN_1000}/tier_T2"
N_1000=$(find "$FEAT_1000" -name windows_meta.json 2>/dev/null | wc -l)

echo "  K=1000 precompute features: ${N_1000}/10"

if [ "$N_1000" -ge 10 ]; then
  # Precompute done — submit training with reduced concurrency (lesson learned)
  TRN1000=$(
    sbatch --parsable \
      --mem=192G \
      --time=24:00:00 \
      --cpus-per-task=6 \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000,MAX_PARALLEL=5 \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "  [submit] K=1000 train: job ${TRN1000}  (10 tasks, MAX_PARALLEL=5, 192G, 24h)"
  TOTAL_JOBS=$((TOTAL_JOBS+1))
else
  echo "  WARNING: K=1000 precompute incomplete (${N_1000}/10). Skipping training."
  echo "  Fix precompute first, then submit training manually."
fi

# ==============================================================
# Summary
# ==============================================================
echo ""
echo "============================================================"
echo " Summary"
echo "============================================================"
echo "  RUN_ID:           ${RUN_ID}"
echo "  Main training:    per-(ARCH,N,H) × 5 seeds, 6 CPUs each"
echo "  Filtration:       K=500 + K=1000 (MAX_PARALLEL=5)"
echo "  Total submitted:  ${TOTAL_JOBS} jobs"
echo "  Skipped:          ${SKIPPED} combos (done or running)"
echo ""
echo "  Key improvements over Round 3:"
echo "    - Max 5 concurrent tasks per job (was 20-25)"
echo "    - Per-(ARCH,N,H) split (was per-arch or per-N)"
echo "    - Memory scaled to actual usage per N"
echo ""
echo "  Monitor:  squeue -u \$USER"
echo "  Status:   bash scripts/slurm/check_tier2_all.sh ${RUN_ID}"
echo "============================================================"
