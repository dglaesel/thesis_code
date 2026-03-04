#!/bin/bash
# Check every alin combo: directory contents + epoch count
# Usage: bash scripts/slurm/check_alin_detail.sh [RUN_ID]

RUN_ID=${1:-20260301_141024}
BASE="results/phase2/runs/${RUN_ID}/tier_T2/level_L1"

H_LIST="0.125 0.25 0.375 0.5 0.75"
N_LIST="1 2 3 4"
SEED_LIST="0 1 2 3 4"

h_dir() {
  echo "$1" | sed 's/\./p/'| sed 's/^/H_/'
}

TOTAL=0; GOOD=0; STALE=0; EMPTY=0; MISSING=0

printf "%-6s %-4s %-5s  %-8s  %-8s  %s\n" "H" "N" "seed" "status" "epochs" "contents"
printf "%-6s %-4s %-5s  %-8s  %-8s  %s\n" "-----" "---" "----" "-------" "-------" "--------"

for H in ${H_LIST}; do
  HD=$(h_dir "$H")
  for N in ${N_LIST}; do
    for S in ${SEED_LIST}; do
      TOTAL=$((TOTAL+1))
      DIR="${BASE}/${HD}/seed_${S}/integrator_exact/N_${N}/arch_alin"

      if [ ! -d "$DIR" ]; then
        printf "%-6s %-4s %-5s  %-8s  %-8s  %s\n" "$H" "$N" "$S" "NO_DIR" "-" "-"
        MISSING=$((MISSING+1))
        continue
      fi

      # List contents
      CONTENTS=$(ls "$DIR" 2>/dev/null | tr '\n' ' ')
      if [ -z "$CONTENTS" ]; then
        CONTENTS="(empty)"
      fi

      SUMMARY="${DIR}/summary.json"
      if [ -f "$SUMMARY" ]; then
        EPOCHS=$(python3 -c "import json; d=json.load(open('${SUMMARY}')); print(d.get('total_epochs', d.get('epochs','?')))" 2>/dev/null || echo "?")
        if [ "$EPOCHS" = "1500" ]; then
          printf "%-6s %-4s %-5s  \e[32m%-8s\e[0m  %-8s  %s\n" "$H" "$N" "$S" "OK" "$EPOCHS" "$CONTENTS"
          GOOD=$((GOOD+1))
        else
          printf "%-6s %-4s %-5s  \e[33m%-8s\e[0m  %-8s  %s\n" "$H" "$N" "$S" "STALE" "$EPOCHS" "$CONTENTS"
          STALE=$((STALE+1))
        fi
      else
        printf "%-6s %-4s %-5s  \e[31m%-8s\e[0m  %-8s  %s\n" "$H" "$N" "$S" "EMPTY" "-" "$CONTENTS"
        EMPTY=$((EMPTY+1))
      fi
    done
  done
done

echo ""
echo "==============================="
echo " Summary: alin (${TOTAL} combos)"
echo "==============================="
echo "  OK (1500 epochs):  ${GOOD}"
echo "  STALE (wrong ep):  ${STALE}"
echo "  EMPTY (no summary):${EMPTY}"
echo "  NO_DIR:            ${MISSING}"
echo "  Total:             ${TOTAL}"
