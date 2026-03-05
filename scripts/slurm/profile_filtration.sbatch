#!/bin/bash
#SBATCH --job-name=filt-prof
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --output=results/slurm/filt_prof_%j.out
#SBATCH --error=results/slurm/filt_prof_%j.err

# Single-task filtration profiling job.
# Runs ONE training task (standard or oracle) and monitors memory + runtime.
#
# Env vars (all required):
#   RUN_ID    — base run ID (e.g. 20260301_141024)
#   FILT_K    — K value (500, 1000, or 1500)
#   VARIANT   — "standard" or "oracle"
#   SEED      — seed (0-4)
#
# Optional:
#   N         — signature depth (default: 4)
#   HIDDEN    — DNN hidden size (default: 64)
#
# Example:
#   sbatch --export=ALL,RUN_ID=20260301_141024,FILT_K=1000,VARIANT=oracle,SEED=0 \
#     scripts/slurm/profile_filtration.sbatch

set -uo pipefail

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
FILT_K=${FILT_K:?ERROR: set FILT_K (500, 1000, or 1500)}
VARIANT=${VARIANT:?ERROR: set VARIANT (standard or oracle)}
SEED=${SEED:?ERROR: set SEED (0-4)}
N=${N:-4}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

FILT_RUN_ID="${RUN_ID}_filtK${FILT_K}"

# Validate variant
if [ "$VARIANT" != "standard" ] && [ "$VARIANT" != "oracle" ]; then
  echo "ERROR: VARIANT must be 'standard' or 'oracle', got '${VARIANT}'"
  exit 1
fi

ORACLE_FLAG=""
if [ "$VARIANT" = "oracle" ]; then
  ORACLE_FLAG="--oracle"
fi

# --- Discover cgroup memory files ---
CG_MEM_FILE=""
CG_MAX_FILE=""
CG_PATH=$(head -1 /proc/self/cgroup 2>/dev/null | cut -d: -f3)
if [ -n "$CG_PATH" ]; then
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
MEM_LOG="results/slurm/filt_prof_mem_K${FILT_K}_${VARIANT}_s${SEED}_${SLURM_JOB_ID}.csv"
mkdir -p results/slurm

echo "============================================"
echo " FILTRATION PROFILE"
echo " K=${FILT_K}  variant=${VARIANT}  seed=${SEED}  N=${N}"
echo " run_id=${FILT_RUN_ID}"
echo " job_id=${SLURM_JOB_ID}"
echo " node=$(hostname)"
echo " slurm_mem=${SLURM_MEM_PER_NODE:-?}M"
echo " cpus=${SLURM_CPUS_PER_TASK:-?}"
echo " hidden=${HIDDEN}"
echo " cgroup_mem_file=${CG_MEM_FILE:-not_found}"
echo " mem_log=${MEM_LOG}"
echo " started=$(date)"
echo "============================================"
echo ""

if [ -n "$CG_MAX_FILE" ] && [ -f "$CG_MAX_FILE" ]; then
  CG_MAX=$(cat "$CG_MAX_FILE" 2>/dev/null || echo "?")
  echo "[profile] cgroup memory limit = ${CG_MAX} bytes ($(echo "$CG_MAX" | awk '{printf "%.1f GB", $1/1073741824}'))"
fi

echo "[profile] initial /proc/self/status:"
grep -E 'Vm(Peak|RSS|HWM|Size)|RssAnon|RssFile|RssShmem' /proc/self/status 2>/dev/null || true
echo ""

# --- Start background memory monitor (every 60s) ---
MAIN_PID=$$
{
  echo "elapsed_s,vm_rss_kb,vm_peak_kb,vm_hwm_kb,rss_anon_kb,rss_file_kb,cgroup_current_bytes"
  START=$(date +%s)
  while true; do
    sleep 60
    NOW=$(date +%s)
    ELAPSED=$((NOW - START))

    PYID=$(pgrep -P ${MAIN_PID} -f python 2>/dev/null | head -1)
    if [ -z "$PYID" ]; then
      continue
    fi

    if [ -r "/proc/$PYID/status" ]; then
      RSS=$(awk '/^VmRSS:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      PEAK=$(awk '/^VmPeak:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      HWM=$(awk '/^VmHWM:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      ANON=$(awk '/^RssAnon:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
      FILE=$(awk '/^RssFile:/{print $2}' /proc/$PYID/status 2>/dev/null || echo 0)
    else
      RSS=0; PEAK=0; HWM=0; ANON=0; FILE=0
    fi

    CG=0
    if [ -n "$CG_MEM_FILE" ] && [ -r "$CG_MEM_FILE" ]; then
      CG=$(cat "$CG_MEM_FILE" 2>/dev/null || echo 0)
    fi

    echo "${ELAPSED},${RSS},${PEAK},${HWM},${ANON},${FILE},${CG}"
  done
} > "$MEM_LOG" &
MON_PID=$!

# --- Run training ---
echo "[profile] starting filtration training: K=${FILT_K} ${VARIANT} seed=${SEED}..."
echo ""

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --level L1 \
  --H 0.25 \
  --seed "${SEED}" \
  --N "${N}" \
  --arch adnn \
  --integrator exact \
  --split-mode index \
  --run-id "${FILT_RUN_ID}" \
  --tier T2 \
  --K "${FILT_K}" \
  --windows "${WINDOWS}" \
  --hidden "${HIDDEN}" \
  --feature-run-id "${FILT_RUN_ID}" \
  --device cpu \
  --force \
  --preload \
  --num-epochs 1500 \
  ${ORACLE_FLAG}

TRAIN_EXIT=$?

# --- Stop monitor ---
kill $MON_PID 2>/dev/null
wait $MON_PID 2>/dev/null || true

# --- Print summary ---
echo ""
echo "============================================"
echo " FILTRATION PROFILE RESULTS"
echo " K=${FILT_K}  variant=${VARIANT}  seed=${SEED}  N=${N}"
echo "============================================"
echo ""

echo "  Training exit code:   ${TRAIN_EXIT}"
echo ""

echo "  Final /proc/self/status:"
grep -E 'Vm(Peak|RSS|HWM|Size)|RssAnon|RssFile|RssShmem' /proc/self/status 2>/dev/null | sed 's/^/    /' || true
echo ""

if [ -f "$MEM_LOG" ]; then
  SAMPLES=$(tail -n +2 "$MEM_LOG" | wc -l)
  echo "  Monitor samples:      ${SAMPLES} (every 60s)"
  echo ""

  if [ "$SAMPLES" -gt 0 ]; then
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
echo "[profile] K=${FILT_K} ${VARIANT} seed=${SEED} N=${N} completed $(date)"
echo "[profile] sacct command:"
echo "  sacct -j ${SLURM_JOB_ID} --format=JobID,State,MaxRSS,MaxVMSize,Elapsed"
