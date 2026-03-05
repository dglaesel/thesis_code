#!/bin/bash
# Read adnn H=0.125 profiling results. Compare with H=0.5 results to set walltimes.
#
# Usage: bash scripts/slurm/read_profile_adnn_h0125_results.sh

set -euo pipefail

JOBID_FILE="results/slurm/profile_adnn_h0125_jobids.txt"
if [ ! -f "$JOBID_FILE" ]; then
  echo "ERROR: ${JOBID_FILE} not found. Run submit_profile_adnn_h0125.sh first."
  exit 1
fi

echo "============================================"
echo " adnn H=0.125 profiling results"
echo "============================================"
echo ""

while read N JOBID; do
  echo "--- N=${N}  (job ${JOBID}) ---"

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

  PEAK_KB=0
  if [[ "${MAXRSS:-}" =~ ([0-9]+)K$ ]]; then
    PEAK_KB=${BASH_REMATCH[1]}
    echo "  sacct peak:     $(awk "BEGIN{printf \"%.2f\", ${PEAK_KB}/1048576}") GB"
  elif [[ "${MAXRSS:-}" =~ ([0-9]+)M$ ]]; then
    PEAK_KB=$((${BASH_REMATCH[1]} * 1024))
    echo "  sacct peak:     $(awk "BEGIN{printf \"%.2f\", ${PEAK_KB}/1048576}") GB"
  fi

  MEM_LOG="results/slurm/adnn_prof_h0125_mem_N${N}_${JOBID}.csv"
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

  OUT_FILE="results/slurm/adnn_prof_h0125_${JOBID}.out"
  if [ -f "$OUT_FILE" ]; then
    EXIT_LINE=$(grep "Training exit code:" "$OUT_FILE" 2>/dev/null | tail -1)
    if [ -n "$EXIT_LINE" ]; then
      echo "  ${EXIT_LINE}"
    fi
  fi

  echo ""
done < "$JOBID_FILE"

# --- Summary ---
echo "============================================"
echo " Summary: H=0.125 vs H=0.5"
echo "============================================"
echo ""
printf "%-4s  %-10s  %-12s  %-10s  %-10s\n" "N" "State" "Elapsed" "cgroup(GB)" "sacctRSS"
printf "%-4s  %-10s  %-12s  %-10s  %-10s\n" "----" "----------" "------------" "----------" "----------"

while read N JOBID; do
  SACCT_LINE=$(sacct -j "${JOBID}.batch" \
    --format=State,MaxRSS,Elapsed \
    --noheader --parsable2 2>/dev/null | head -1)

  STATE=$(echo "$SACCT_LINE" | cut -d'|' -f1)
  MAXRSS=$(echo "$SACCT_LINE" | cut -d'|' -f2)
  ELAPSED=$(echo "$SACCT_LINE" | cut -d'|' -f3)

  CG_GB="?"
  MEM_LOG="results/slurm/adnn_prof_h0125_mem_N${N}_${JOBID}.csv"
  if [ -f "$MEM_LOG" ]; then
    CG_GB=$(tail -n +2 "$MEM_LOG" | awk -F, '{if($7+0>m)m=$7+0} END{printf "%.2f", m/1073741824}')
  fi

  printf "%-4s  %-10s  %-12s  %-10s  %-10s\n" \
    "$N" "${STATE:-?}" "${ELAPSED:-?}" "${CG_GB}" "${MAXRSS:-?}"
done < "$JOBID_FILE"

# Compare with H=0.5 if available
H05_FILE="results/slurm/profile_adnn_jobids.txt"
if [ -f "$H05_FILE" ]; then
  echo ""
  echo "  H=0.5 comparison (from earlier profiling):"
  while read N JOBID; do
    SACCT_LINE=$(sacct -j "${JOBID}.batch" \
      --format=Elapsed --noheader --parsable2 2>/dev/null | head -1)
    echo "    N=${N}: ${SACCT_LINE:-?}"
  done < "$H05_FILE"
fi

echo ""
echo "  Use max(H=0.5, H=0.125) elapsed × 1.5 for --time values."
