#!/bin/bash
# Show logs from all failed/killed/OOM jobs: precompute, filtration, filt-fix.
#
# Covers:
#   - Tier 2 precompute (.err → NameError that caused DependencyNeverSatisfied)
#   - Filtration precompute (.err → OOM kills)
#   - Filtration fix jobs (.out/.err → timeout or OOM)
#   - Any other non-empty .err files from tier2/filtration
#
# Usage:
#   bash scripts/slurm/show_killed_logs.sh

set -uo pipefail

LOGDIR="results/slurm"

echo "============================================================"
echo " Failed / Killed / OOM Job Logs"
echo "============================================================"

# ── 1. Tier 2 Precompute (caused first DependencyNeverSatisfied) ─────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " 1. Tier 2 Precompute"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

for F in ${LOGDIR}/tier2_precompute_*.err; do
  [ -f "$F" ] || continue
  SIZE=$(wc -c < "$F")
  if [ "$SIZE" -gt 0 ]; then
    echo ""
    echo "  ── $(basename $F) (${SIZE} bytes) ──"
    # Show unique errors (dedup repeated NameError stacktraces)
    echo "  Unique error lines:"
    sort -u "$F" | grep -v '^$' | head -20 | sed 's/^/    /'
    echo ""
    echo "  Last 10 lines:"
    tail -10 "$F" | sed 's/^/    /'
  fi
done

for F in ${LOGDIR}/tier2_precompute_*.out; do
  [ -f "$F" ] || continue
  echo ""
  echo "  ── $(basename $F) ──"
  STATE=$(grep -oP 'State:\s*\K.*' "$F" 2>/dev/null | tail -1)
  WALLTIME=$(grep -oP 'Job Wall-clock time:\s*\K\S+' "$F" 2>/dev/null | tail -1)
  TASKS_DONE=$(grep -c 'windows metadata saved' "$F" 2>/dev/null || echo 0)
  echo "  State: ${STATE:-unknown}   Walltime: ${WALLTIME:-?}   Features completed: ${TASKS_DONE}"
  echo "  Last 5 lines:"
  tail -5 "$F" | sed 's/^/    /'
done

# ── 2. Filtration Precompute (OOM kills) ─────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " 2. Filtration Precompute (all attempts)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

for F in $(ls ${LOGDIR}/filtration_pre_*.err 2>/dev/null | sort); do
  [ -f "$F" ] || continue
  SIZE=$(wc -c < "$F")
  [ "$SIZE" -eq 0 ] && continue

  JOBID=$(basename "$F" .err | sed 's/filtration_pre_//')
  OOM_COUNT=$(grep -c 'oom_kill' "$F" 2>/dev/null || echo 0)
  KILL_COUNT=$(grep -c 'Killed' "$F" 2>/dev/null || echo 0)

  echo ""
  echo "  ── Job ${JOBID}: ${OOM_COUNT} OOM events, ${KILL_COUNT} killed processes ──"
  tail -5 "$F" | sed 's/^/    /'
done

# Matching .out files — show memory + state
for F in $(ls ${LOGDIR}/filtration_pre_*.out 2>/dev/null | sort); do
  [ -f "$F" ] || continue
  JOBID=$(basename "$F" .out | sed 's/filtration_pre_//')
  STATE=$(grep -oP 'State:\s*\K.*' "$F" 2>/dev/null | tail -1)
  MEM=$(grep -oP 'Memory Utilized:\s*\K.*' "$F" 2>/dev/null | tail -1)
  MEMEFF=$(grep -oP 'Memory Efficiency:\s*\K.*' "$F" 2>/dev/null | tail -1)
  WALLTIME=$(grep -oP 'Job Wall-clock time:\s*\K\S+' "$F" 2>/dev/null | tail -1)
  DONE=$(grep -c 'done\. Artifacts in' "$F" 2>/dev/null || echo 0)
  FAIL=$(grep -oP '\d+ failed' "$F" 2>/dev/null | tail -1)

  [ -z "$STATE" ] && continue
  echo "  Job ${JOBID}: ${STATE}  wall=${WALLTIME}  mem=${MEM} (${MEMEFF})  completed=${DONE}  ${FAIL:-}"
done

# ── 3. Filtration Fix Jobs ───────────────────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " 3. Filtration Fix / Resubmit Jobs"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

for F in $(ls ${LOGDIR}/filt*fix*.out ${LOGDIR}/filt*fix*.err 2>/dev/null | sort); do
  [ -f "$F" ] || continue
  SIZE=$(wc -c < "$F")
  EXT="${F##*.}"
  JOBID=$(basename "$F" ".${EXT}" | grep -oP '\d+$')

  echo ""
  echo "  ── $(basename $F) ──"

  if [ "$EXT" = "out" ]; then
    STATE=$(grep -oP 'State:\s*\K.*' "$F" 2>/dev/null | tail -1)
    WALLTIME=$(grep -oP 'Job Wall-clock time:\s*\K\S+' "$F" 2>/dev/null | tail -1)
    MEM=$(grep -oP 'Memory Utilized:\s*\K.*' "$F" 2>/dev/null | tail -1)
    DONE=$(grep -c 'done\. Artifacts in' "$F" 2>/dev/null || echo 0)
    echo "  State: ${STATE:-?}  Wall: ${WALLTIME:-?}  Mem: ${MEM:-?}  Completed: ${DONE}"
    echo "  Last 10 lines:"
    tail -10 "$F" | sed 's/^/    /'
  else
    # .err file
    if [ "$SIZE" -gt 0 ]; then
      OOM=$(grep -c 'oom_kill' "$F" 2>/dev/null || echo 0)
      KILL=$(grep -c 'Killed' "$F" 2>/dev/null || echo 0)
      TIMEOUT=$(grep -c 'TIMEOUT\|TIME LIMIT\|DUE TO TIME' "$F" 2>/dev/null || echo 0)
      echo "  OOM: ${OOM}  Killed: ${KILL}  Timeout: ${TIMEOUT}"
      tail -5 "$F" | sed 's/^/    /'
    else
      echo "  (empty)"
    fi
  fi
done

# ── 4. Summary: all non-COMPLETED tier2 jobs via sacct ───────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " 4. sacct — Non-COMPLETED Jobs"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if command -v sacct &>/dev/null; then
  printf "  %-10s %-15s %-18s %-12s %-8s %s\n" "JobID" "Name" "State" "Elapsed" "Exit" "MaxRSS"
  printf "  %-10s %-15s %-18s %-12s %-8s %s\n" "-----" "----" "-----" "-------" "----" "------"

  sacct --noheader --parsable2 \
    --format=JobID,JobName%15,State%18,Elapsed,ExitCode,MaxRSS \
    --name=p2-t2-pre,t2-alin,t2-dnn12,t2-d3,t2-d4,filt-pre,filt-trn,filt-fix \
    --starttime=$(date -d '-7 days' +%Y-%m-%d 2>/dev/null || date -v-7d +%Y-%m-%d 2>/dev/null || echo '2026-02-23') \
    2>/dev/null \
    | grep -v '\.batch' | grep -v '\.extern' \
    | grep -vi 'COMPLETED\|RUNNING' \
    | while IFS='|' read -r JID JNAME JSTATE JELAPSED JEXIT JMEM; do
      printf "  %-10s %-15s %-18s %-12s %-8s %s\n" "$JID" "$JNAME" "$JSTATE" "$JELAPSED" "$JEXIT" "$JMEM"
    done
  echo ""
else
  echo "  sacct not available"
fi
