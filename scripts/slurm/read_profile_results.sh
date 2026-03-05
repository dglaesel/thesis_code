#!/bin/bash
# Read alin memory profiling results and produce recommended --mem values.
#
# Usage: bash scripts/slurm/read_profile_results.sh
#
# Reads job IDs from results/slurm/profile_alin_jobids.txt,
# queries sacct for each, and prints a summary table + case block.

set -euo pipefail

JOBID_FILE="results/slurm/profile_alin_jobids.txt"
if [ ! -f "$JOBID_FILE" ]; then
  echo "ERROR: ${JOBID_FILE} not found. Run submit_profile_alin.sh first."
  exit 1
fi

echo "============================================"
echo " Alin memory profiling results"
echo "============================================"
echo ""

# --- Detailed per-N report ---
while read N JOBID; do
  echo "--- N=${N}  (job ${JOBID}) ---"

  # sacct for the .batch step (has real MaxRSS)
  SACCT_LINE=$(sacct -j "${JOBID}.batch" \
    --format=State,MaxRSS,MaxVMSize,Elapsed \
    --noheader --parsable2 2>/dev/null | head -1)

  STATE=$(echo "$SACCT_LINE" | cut -d'|' -f1)
  MAXRSS=$(echo "$SACCT_LINE" | cut -d'|' -f2)
  MAXVM=$(echo "$SACCT_LINE" | cut -d'|' -f3)
  ELAPSED=$(echo "$SACCT_LINE" | cut -d'|' -f4)

  echo "  sacct State:    ${STATE:-?}"
  echo "  sacct Elapsed:  ${ELAPSED:-?}"
  echo "  sacct MaxRSS:   ${MAXRSS:-?}"
  echo "  sacct MaxVMSize:${MAXVM:-?}"

  # Parse MaxRSS to GB
  PEAK_GB=""
  PEAK_KB=0
  if [[ "${MAXRSS:-}" =~ ([0-9]+)K$ ]]; then
    PEAK_KB=${BASH_REMATCH[1]}
    PEAK_GB=$(awk "BEGIN{printf \"%.2f\", ${PEAK_KB}/1048576}")
  elif [[ "${MAXRSS:-}" =~ ([0-9]+)M$ ]]; then
    PEAK_KB=$((${BASH_REMATCH[1]} * 1024))
    PEAK_GB=$(awk "BEGIN{printf \"%.2f\", ${PEAK_KB}/1048576}")
  fi

  if [ -n "$PEAK_GB" ]; then
    echo "  sacct peak:     ${PEAK_GB} GB"
  fi

  # Check memory log CSV for cgroup peaks
  MEM_LOG="results/slurm/alin_prof_mem_N${N}_${JOBID}.csv"
  if [ -f "$MEM_LOG" ]; then
    SAMPLES=$(tail -n +2 "$MEM_LOG" | wc -l)
    if [ "$SAMPLES" -gt 0 ]; then
      MAX_CG=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($7+0>m)m=$7+0} END{printf "%.2f", m/1073741824}')
      MAX_ANON=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($5+0>m)m=$5+0} END{printf "%.2f", m/1048576}')
      MAX_FILE=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($6+0>m)m=$6+0} END{printf "%.2f", m/1048576}')
      echo "  cgroup peak:    ${MAX_CG} GB  (${SAMPLES} samples)"
      echo "  RssAnon peak:   ${MAX_ANON} GB  (heap+stack)"
      echo "  RssFile peak:   ${MAX_FILE} GB  (page cache)"
    fi
  fi

  # Check .out file for training exit code
  OUT_FILE="results/slurm/alin_prof_${JOBID}.out"
  if [ -f "$OUT_FILE" ]; then
    EXIT_LINE=$(grep "Training exit code:" "$OUT_FILE" 2>/dev/null | tail -1)
    if [ -n "$EXIT_LINE" ]; then
      echo "  ${EXIT_LINE}"
    fi
  fi

  echo ""
done < "$JOBID_FILE"

# --- Summary table ---
echo "============================================"
echo " Summary"
echo "============================================"
echo ""
printf "%-4s  %-10s  %-10s  %-10s  %-10s  %-8s\n" \
  "N" "State" "Elapsed" "sacctRSS" "peak(GB)" "--mem"
printf "%-4s  %-10s  %-10s  %-10s  %-10s  %-8s\n" \
  "----" "----------" "----------" "----------" "----------" "--------"

# Collect for case block
declare -A SUGGESTED_MEM

while read N JOBID; do
  SACCT_LINE=$(sacct -j "${JOBID}.batch" \
    --format=State,MaxRSS,Elapsed \
    --noheader --parsable2 2>/dev/null | head -1)

  STATE=$(echo "$SACCT_LINE" | cut -d'|' -f1)
  MAXRSS=$(echo "$SACCT_LINE" | cut -d'|' -f2)
  ELAPSED=$(echo "$SACCT_LINE" | cut -d'|' -f3)

  PEAK_GB="?"
  SUGGESTED="?"
  PEAK_KB=0

  if [[ "${MAXRSS:-}" =~ ([0-9]+)K$ ]]; then
    PEAK_KB=${BASH_REMATCH[1]}
  elif [[ "${MAXRSS:-}" =~ ([0-9]+)M$ ]]; then
    PEAK_KB=$((${BASH_REMATCH[1]} * 1024))
  fi

  if [ "$PEAK_KB" -gt 0 ]; then
    PEAK_GB=$(awk "BEGIN{printf \"%.2f\", ${PEAK_KB}/1048576}")
    # 1.2x safety, round up to nearest GB, minimum 4G
    SUGGESTED=$(awk "BEGIN{x=${PEAK_KB}/1048576*1.2; x=(x==int(x))?x:int(x)+1; if(x<4)x=4; printf \"%d\", x}")
  fi

  # Also check cgroup peak (may be higher than sacct MaxRSS)
  MEM_LOG="results/slurm/alin_prof_mem_N${N}_${JOBID}.csv"
  CG_PEAK_GB="?"
  if [ -f "$MEM_LOG" ]; then
    CG_PEAK_KB=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($7+0>m)m=$7+0} END{printf "%.0f", m/1024}')
    if [ "$CG_PEAK_KB" -gt "$PEAK_KB" ] 2>/dev/null; then
      # cgroup peak is higher — use that instead
      CG_PEAK_GB=$(awk "BEGIN{printf \"%.2f\", ${CG_PEAK_KB}/1048576}")
      SUGGESTED=$(awk "BEGIN{x=${CG_PEAK_KB}/1048576*1.2; x=(x==int(x))?x:int(x)+1; if(x<4)x=4; printf \"%d\", x}")
      PEAK_GB="${CG_PEAK_GB}*"
    fi
  fi

  printf "%-4s  %-10s  %-10s  %-10s  %-10s  %-8s\n" \
    "$N" "${STATE:-?}" "${ELAPSED:-?}" "${MAXRSS:-?}" "${PEAK_GB}" "${SUGGESTED}G"

  SUGGESTED_MEM[$N]="${SUGGESTED}"
done < "$JOBID_FILE"

echo ""
echo "  (* = cgroup peak used instead of sacct MaxRSS)"
echo ""

# --- Case block ---
echo "Paste into resubmit_alin.sh:"
echo ""
echo "  case \$N in"
for N in 1 2 3 4; do
  MEM="${SUGGESTED_MEM[$N]:-??}"
  echo "    ${N}) MEM=\"${MEM}G\" ;;"
done
echo "  esac"
echo ""
echo "Also update sbatch default: #SBATCH --mem=${SUGGESTED_MEM[4]:-??}G"
