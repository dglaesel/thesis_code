#!/bin/bash
#SBATCH --job-name=alin-prof
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/alin_prof_%j.out
#SBATCH --error=results/slurm/alin_prof_%j.err

# Memory-profiling wrapper for alin training.
# Runs one real seed with 30G headroom and logs memory every 5s.
# Submitted by submit_profile_alin.sh — env vars: RUN_ID, N.
#
# Outputs:
#   .out file:  header + summary with peak memory values
#   CSV file:   time-series of VmRSS, VmPeak, VmHWM, cgroup memory.current
#   sacct:      SLURM-level MaxRSS (the enforced metric)

set -uo pipefail
# Note: no -e so we always reach the summary, even if training fails

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- Parameters ---
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
N=${N:?ERROR: set N}
WINDOWS=${WINDOWS:-5,20,50}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}
BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

h_dir() { echo "H_$(echo "$1" | sed 's/\./p/')"; }

# --- Find first incomplete seed ---
SEED=""
H=""
for TRY_H in 0.5 0.25 0.125 0.375 0.75; do
  HD=$(h_dir "$TRY_H")
  for S in 0 1 2 3 4; do
    DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_alin"
    SUMMARY="${DIR}/summary.json"
    if [ -f "$SUMMARY" ]; then
      EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
      if [ "$EPOCHS" = "1500" ]; then
        continue
      fi
    fi
    SEED=$S
    H=$TRY_H
    break 2
  done
done

if [ -z "$SEED" ]; then
  echo "[profile] N=${N}: all seeds complete, nothing to profile"
  exit 0
fi

# --- Discover cgroup memory files ---
CG_MEM_FILE=""
CG_MAX_FILE=""
CG_PATH=$(head -1 /proc/self/cgroup 2>/dev/null | cut -d: -f3)
if [ -n "$CG_PATH" ]; then
  # Try cgroup v2, then v1
  for prefix in "/sys/fs/cgroup${CG_PATH}" "/sys/fs/cgroup/memory${CG_PATH}"; do
    if [ -f "${prefix}/memory.current" ]; then
      CG_MEM_FILE="${prefix}/memory.current"
      CG_MAX_FILE="${prefix}/memory.max"
      break
    elif [ -f "${prefix}/memory.usage_in_bytes" ]; then
      CG_MEM_FILE="${prefix}/memory.usage_in_bytes"
      CG_MAX_FILE="${prefix}/memory.limit_in_bytes"
      break
    fi
  done
fi

# --- Setup ---
MEM_LOG="results/slurm/alin_prof_mem_N${N}_${SLURM_JOB_ID}.csv"
mkdir -p results/slurm

echo "============================================"
echo " MEMORY PROFILE: alin N=${N} H=${H} seed=${SEED}"
echo " job_id=${SLURM_JOB_ID}"
echo " node=$(hostname)"
echo " slurm_mem=${SLURM_MEM_PER_NODE:-?}M"
echo " cgroup_mem_file=${CG_MEM_FILE:-not_found}"
echo " cgroup_max_file=${CG_MAX_FILE:-not_found}"
echo " mem_log=${MEM_LOG}"
echo " started=$(date)"
echo "============================================"
echo ""

# Print cgroup limit
if [ -n "$CG_MAX_FILE" ] && [ -f "$CG_MAX_FILE" ]; then
  CG_MAX=$(cat "$CG_MAX_FILE" 2>/dev/null || echo "?")
  echo "[profile] cgroup memory limit = ${CG_MAX} bytes ($(echo "$CG_MAX" | awk '{printf "%.1f GB", $1/1073741824}'))"
fi

# Print initial memory state
echo "[profile] initial /proc/self/status:"
grep -E 'Vm(Peak|RSS|HWM|Size)|RssAnon|RssFile|RssShmem' /proc/self/status 2>/dev/null || true
echo ""

# --- Start background memory monitor ---
MAIN_PID=$$
{
  echo "elapsed_s,vm_rss_kb,vm_peak_kb,vm_hwm_kb,rss_anon_kb,rss_file_kb,cgroup_current_bytes"
  START=$(date +%s)
  while true; do
    sleep 5
    NOW=$(date +%s)
    ELAPSED=$((NOW - START))

    # Find the python child process
    PYID=$(pgrep -P ${MAIN_PID} -f python 2>/dev/null | head -1)
    if [ -z "$PYID" ]; then
      continue
    fi

    # Read /proc/$PYID/status
    if [ -r "/proc/$PYID/status" ]; then
      RSS=$(awk '/^VmRSS:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      PEAK=$(awk '/^VmPeak:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      HWM=$(awk '/^VmHWM:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      ANON=$(awk '/^RssAnon:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      FILE=$(awk '/^RssFile:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
    else
      RSS=0; PEAK=0; HWM=0; ANON=0; FILE=0
    fi

    # Read cgroup memory
    CG=0
    if [ -n "$CG_MEM_FILE" ] && [ -r "$CG_MEM_FILE" ]; then
      CG=$(cat "$CG_MEM_FILE" 2>/dev/null || echo 0)
    fi

    echo "${ELAPSED},${RSS},${PEAK},${HWM},${ANON},${FILE},${CG}"
  done
} > "$MEM_LOG" &
MON_PID=$!

# --- Run training ---
echo "[profile] starting training..."
echo ""

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --level L1 \
  --H "${H}" \
  --seed "${SEED}" \
  --N "${N}" \
  --arch alin \
  --integrator exact \
  --split-mode index \
  --run-id "${RUN_ID}" \
  --tier T2 \
  --windows "${WINDOWS}" \
  --feature-run-id "${FEATURE_RUN_ID}" \
  --device cpu \
  --force \
  --preload \
  --num-epochs 1500

TRAIN_EXIT=$?

# --- Stop monitor ---
kill $MON_PID 2>/dev/null
wait $MON_PID 2>/dev/null || true

# --- Print summary ---
echo ""
echo "============================================"
echo " MEMORY PROFILE RESULTS: N=${N}"
echo "============================================"
echo ""

echo "  Training exit code:   ${TRAIN_EXIT}"
echo "  H=${H}  seed=${SEED}"
echo ""

# Final /proc/self/status
echo "  Final /proc/self/status:"
grep -E 'Vm(Peak|RSS|HWM|Size)|RssAnon|RssFile|RssShmem' /proc/self/status 2>/dev/null | sed 's/^/    /' || true
echo ""

# Parse CSV log for peaks
if [ -f "$MEM_LOG" ]; then
  SAMPLES=$(tail -n +2 "$MEM_LOG" | wc -l)
  echo "  Monitor samples:      ${SAMPLES} (every 5s)"
  echo ""

  if [ "$SAMPLES" -gt 0 ]; then
    # Extract peaks from CSV
    MAX_RSS=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($2+0>m)m=$2+0} END{print m}')
    MAX_PEAK=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($3+0>m)m=$3+0} END{print m}')
    MAX_HWM=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($4+0>m)m=$4+0} END{print m}')
    MAX_ANON=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($5+0>m)m=$5+0} END{print m}')
    MAX_FILE=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($6+0>m)m=$6+0} END{print m}')
    MAX_CG=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($7+0>m)m=$7+0} END{print m}')

    echo "  --- /proc peaks (Python process) ---"
    echo "  VmPeak (all-time):    $(awk "BEGIN{printf \"%.2f GB\", ${MAX_PEAK}/1048576}")"
    echo "  VmHWM  (RSS peak):    $(awk "BEGIN{printf \"%.2f GB\", ${MAX_HWM}/1048576}")"
    echo "  Max sampled VmRSS:    $(awk "BEGIN{printf \"%.2f GB\", ${MAX_RSS}/1048576}")"
    echo "  Max RssAnon (heap):   $(awk "BEGIN{printf \"%.2f GB\", ${MAX_ANON}/1048576}")"
    echo "  Max RssFile (pcache): $(awk "BEGIN{printf \"%.2f GB\", ${MAX_FILE}/1048576}")"
    echo ""
    if [ "$MAX_CG" -gt 0 ] 2>/dev/null; then
      echo "  --- cgroup (what SLURM enforces) ---"
      echo "  Peak memory.current:  $(awk "BEGIN{printf \"%.2f GB\", ${MAX_CG}/1073741824}")"
      echo ""
    fi

    # Print the memory timeline (first 5 + last 5 samples)
    echo "  --- Timeline (first/last 5 samples) ---"
    echo "  elapsed_s  VmRSS(GB)  cgroup(GB)  RssAnon(GB)  RssFile(GB)"
    tail -n +2 "$MEM_LOG" | head -5 | awk -F, '{printf "  %7ds    %6.2f     %6.2f      %6.2f       %6.2f\n", $1, $2/1048576, $7/1073741824, $5/1048576, $6/1048576}'
    if [ "$SAMPLES" -gt 10 ]; then
      echo "  ..."
    fi
    if [ "$SAMPLES" -gt 5 ]; then
      tail -n +2 "$MEM_LOG" | tail -5 | awk -F, '{printf "  %7ds    %6.2f     %6.2f      %6.2f       %6.2f\n", $1, $2/1048576, $7/1073741824, $5/1048576, $6/1048576}'
    fi
  fi
fi

echo ""
echo "  Memory log: ${MEM_LOG}"
echo ""
echo "[profile] N=${N} H=${H} seed=${SEED} completed $(date)"
echo "[profile] sacct command:"
echo "  sacct -j ${SLURM_JOB_ID} --format=JobID,State,MaxRSS,MaxVMSize,Elapsed"
