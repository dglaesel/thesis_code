#!/bin/bash
# Show Tier 2 training job progress: how far each got before TIMEOUT.
#
# For each training .out file:
#   - counts completed tasks (lines containing "summary.json saved" or "[done]")
#   - shows tail of .out (last tasks running)
#   - shows tail of .err (timeout signal, errors)
#
# Usage:
#   bash scripts/slurm/show_train_logs.sh

set -uo pipefail

LOGDIR="results/slurm"

echo "============================================================"
echo " Tier 2 Training Job Logs"
echo "============================================================"
echo ""

for OUT in ${LOGDIR}/tier2_train_*.out; do
  [ -f "$OUT" ] || continue
  BASE=$(basename "$OUT" .out)
  ERR="${LOGDIR}/${BASE}.err"

  # Extract job name and ID from filename
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo " ${BASE}"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

  # Count completed tasks
  DONE=$(grep -c 'summary.json' "$OUT" 2>/dev/null || echo 0)
  STARTED=$(grep -c '\[t2-' "$OUT" 2>/dev/null || echo 0)
  LINES=$(wc -l < "$OUT" 2>/dev/null || echo 0)

  echo "  Tasks completed (summary.json): ${DONE}"
  echo "  Tasks started:                  ${STARTED}"
  echo "  Total output lines:             ${LINES}"

  # SLURM job feedback if present
  WALLTIME=$(grep -oP 'Job Wall-clock time:\s*\K\S+' "$OUT" 2>/dev/null | tail -1)
  STATE=$(grep -oP 'State:\s*\K\S+' "$OUT" 2>/dev/null | tail -1)
  MEM=$(grep -oP 'Memory Utilized:\s*\K.*' "$OUT" 2>/dev/null | tail -1)
  [ -n "$STATE" ] && echo "  SLURM state:  ${STATE}"
  [ -n "$WALLTIME" ] && echo "  Wall time:    ${WALLTIME}"
  [ -n "$MEM" ] && echo "  Memory used:  ${MEM}"

  echo ""
  echo "  --- .out (last 20 lines) ---"
  tail -20 "$OUT" | sed 's/^/  /'

  if [ -f "$ERR" ] && [ -s "$ERR" ]; then
    echo ""
    echo "  --- .err (last 15 lines) ---"
    tail -15 "$ERR" | sed 's/^/  /'
  fi
  echo ""
done

# Also show filtration training if running
FILT_TRAIN=$(ls ${LOGDIR}/filt*trn*.out 2>/dev/null)
if [ -n "$FILT_TRAIN" ]; then
  echo ""
  echo "============================================================"
  echo " Filtration Training Logs"
  echo "============================================================"
  for OUT in ${FILT_TRAIN}; do
    BASE=$(basename "$OUT" .out)
    ERR="${LOGDIR}/${BASE}.err"

    echo ""
    echo "━━━ ${BASE} ━━━"

    DONE=$(grep -c 'summary.json' "$OUT" 2>/dev/null || echo 0)
    LINES=$(wc -l < "$OUT" 2>/dev/null || echo 0)
    STATE=$(grep -oP 'State:\s*\K\S+' "$OUT" 2>/dev/null | tail -1)

    echo "  Tasks completed: ${DONE}   Lines: ${LINES}   State: ${STATE:-running?}"
    echo ""
    echo "  --- .out (last 20 lines) ---"
    tail -20 "$OUT" | sed 's/^/  /'

    if [ -f "$ERR" ] && [ -s "$ERR" ]; then
      echo ""
      echo "  --- .err (last 10 lines) ---"
      tail -10 "$ERR" | sed 's/^/  /'
    fi
  done
fi
