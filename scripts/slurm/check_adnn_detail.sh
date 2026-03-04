#!/bin/bash
# Check every adnn combo: directory contents + epoch count + timing
# Usage: bash scripts/slurm/check_adnn_detail.sh [RUN_ID]

RUN_ID=${1:-20260301_141024}
BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"
EXPECTED_EPOCHS=1560

h_dir() {
  echo "$1" | sed 's/\./p/' | sed 's/^/H_/'
}

TOTAL=0; GOOD=0; STALE=0; EMPTY=0; MISSING=0
TIMING_SUM=0; TIMING_COUNT=0

printf "%-6s %-4s %-5s  %-8s  %-8s  %-8s  %s\n" "H" "N" "seed" "status" "epochs" "time_h" "contents"
printf "%-6s %-4s %-5s  %-8s  %-8s  %-8s  %s\n" "-----" "---" "----" "-------" "-------" "------" "--------"

for H in ${H_LIST}; do
  HD=$(h_dir "$H")
  for N in ${N_LIST}; do
    for S in ${SEED_LIST}; do
      TOTAL=$((TOTAL+1))
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_adnn"

      if [ ! -d "$DIR" ]; then
        printf "%-6s %-4s %-5s  %-8s  %-8s  %-8s  %s\n" "$H" "$N" "$S" "NO_DIR" "-" "-" "-"
        MISSING=$((MISSING+1))
        continue
      fi

      CONTENTS=$(ls "$DIR" 2>/dev/null | tr '\n' ' ')
      if [ -z "$CONTENTS" ]; then
        CONTENTS="(empty)"
      fi

      SUMMARY="${DIR}/summary.json"
      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        SECS=$(python3 -c "import json; print(int(json.load(open('${SUMMARY}')).get('elapsed_seconds', 0)))" 2>/dev/null || echo "0")
        HRS=$(python3 -c "print(f'{${SECS}/3600:.1f}')" 2>/dev/null || echo "?")

        if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
          printf "%-6s %-4s %-5s  \e[32m%-8s\e[0m  %-8s  %-8s  %s\n" "$H" "$N" "$S" "OK" "$EPOCHS" "${HRS}h" "$CONTENTS"
          GOOD=$((GOOD+1))
          TIMING_SUM=$((TIMING_SUM+SECS))
          TIMING_COUNT=$((TIMING_COUNT+1))
        else
          printf "%-6s %-4s %-5s  \e[33m%-8s\e[0m  %-8s  %-8s  %s\n" "$H" "$N" "$S" "STALE" "$EPOCHS" "${HRS}h" "$CONTENTS"
          STALE=$((STALE+1))
        fi
      else
        printf "%-6s %-4s %-5s  \e[31m%-8s\e[0m  %-8s  %-8s  %s\n" "$H" "$N" "$S" "EMPTY" "-" "-" "$CONTENTS"
        EMPTY=$((EMPTY+1))
      fi
    done
  done
done

echo ""
echo "==============================="
echo " Summary: adnn (${TOTAL} combos)"
echo "==============================="
echo "  OK (1560 epochs):  ${GOOD}"
echo "  STALE (wrong ep):  ${STALE}"
echo "  EMPTY (no summary):${EMPTY}"
echo "  NO_DIR:            ${MISSING}"
echo "  Total:             ${TOTAL}"

if [ "$TIMING_COUNT" -gt 0 ]; then
  AVG=$((TIMING_SUM / TIMING_COUNT))
  AVG_HRS=$(python3 -c "print(f'{${AVG}/3600:.1f}')" 2>/dev/null || echo "?")
  echo ""
  echo "  Avg elapsed per seed: ${AVG_HRS}h (${AVG}s) across ${TIMING_COUNT} completed"
fi

echo ""
echo "  Per (N) breakdown:"
for N in ${N_LIST}; do
  OK_N=0; TOT_N=0
  for H in ${H_LIST}; do
    HD=$(h_dir "$H")
    for S in ${SEED_LIST}; do
      TOT_N=$((TOT_N+1))
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_adnn"
      SUMMARY="${DIR}/summary.json"
      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
        if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
          OK_N=$((OK_N+1))
        fi
      fi
    done
  done
  printf "    N=%s: %2d/25\n" "$N" "$OK_N"
done
