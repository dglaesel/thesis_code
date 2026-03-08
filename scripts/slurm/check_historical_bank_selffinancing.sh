#!/bin/bash
# Check historical policy bank SELF-FINANCING retraining status.
# Usage: bash scripts/slurm/check_historical_bank_selffinancing.sh

set -euo pipefail

RESULTS_DIR=${RESULTS_DIR:-results/historical}
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_selffinancing_configs}
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
RUNS_DIR="results/phase2/runs_selffinancing"
SEED_LIST="0 1 2"
EXPECTED_EPOCHS=2560  # adnn = 2500 + (3-1)*30 warm restarts

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

echo ""
echo "════════════════════════════════════════════════════════"
echo " Historical Bank — SELF-FINANCING Retraining Status"
echo " alpha=0.0, phi=0.005, v_bar=10.0, capital-constrained"
echo "════════════════════════════════════════════════════════"

if [ ! -f "${GRID_JSON}" ]; then
    echo -e "  ${RED}NOT FOUND: ${GRID_JSON}${NC}"
    exit 1
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo "  Grid points: ${N_GRID}"
echo "  Runs dir:    ${RUNS_DIR}"

echo ""
echo "════════════════════════════════════════════════════════"
echo " 1. Per-Grid-Point Config Files"
echo "════════════════════════════════════════════════════════"

if [ ! -d "${CONFIG_DIR}" ]; then
    echo -e "  ${RED}Config directory NOT FOUND: ${CONFIG_DIR}${NC}"
    echo "  Run: python scripts/historical_bank_generate_configs.py \\"
    echo "    --grid ${GRID_JSON} --base-config config/historical_bank_selffinancing.yaml \\"
    echo "    --out-dir ${CONFIG_DIR}"
    N_CONFIGS=0
else
    N_CONFIGS=$(ls "${CONFIG_DIR}"/gp_*.yaml 2>/dev/null | wc -l)
    if [ "$N_CONFIGS" -eq "$N_GRID" ]; then
        echo -e "  ${GREEN}${N_CONFIGS}/${N_GRID} config files present${NC}"
    else
        echo -e "  ${RED}${N_CONFIGS}/${N_GRID} config files${NC}"
    fi
fi

# Read H values from grid
H_ARRAY=($(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
for gp in g['grid_points']:
    print(gp['H'])
"))

h_tag() {
    python3 -c "
s = f'{float(\"$1\"):.6f}'.rstrip('0').rstrip('.')
print(s.replace('-','m').replace('.','p'))
"
}

echo ""
echo "════════════════════════════════════════════════════════"
echo " 2. Precompute Status (reuses original features)"
echo "════════════════════════════════════════════════════════"

PRE_OK=0; PRE_MISS=0

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"
    H_TAG=$(h_tag "$H")

    for S in ${SEED_LIST}; do
        FEAT_DIR="results/phase2/features/hist_bank_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact"
        if [ -d "$FEAT_DIR" ] && ls "$FEAT_DIR"/pool_logsig_*.npy >/dev/null 2>&1; then
            PRE_OK=$((PRE_OK+1))
        else
            PRE_MISS=$((PRE_MISS+1))
            if [ "$PRE_MISS" -le 5 ]; then
                echo "  ✗  gp_${IDX} H=${H} seed=${S}"
            fi
        fi
    done
done

N_PRE_TOTAL=$((N_GRID * 3))
if [ "$PRE_OK" -eq "$N_PRE_TOTAL" ]; then
    echo -e "  ${GREEN}${PRE_OK}/${N_PRE_TOTAL} original precompute present${NC}"
else
    echo -e "  ${RED}${PRE_OK}/${N_PRE_TOTAL} original precompute present, ${PRE_MISS} missing${NC}"
    if [ "$PRE_MISS" -gt 5 ]; then
        echo "  (showing first 5 only)"
    fi
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " 3. Training Status (runs_selffinancing)"
echo "════════════════════════════════════════════════════════"

TRN_OK=0; TRN_STALE=0; TRN_EMPTY=0; TRN_NODIR=0
TIMING_SUM=0; TIMING_COUNT=0

printf "\n  %-5s  %-8s  " "gp" "H"
for S in ${SEED_LIST}; do printf "seed_%-4s " "$S"; done
echo ""
printf "  %-5s  %-8s  " "----" "-------"
for S in ${SEED_LIST}; do printf "%-9s " "--------"; done
echo ""

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"
    H_TAG=$(h_tag "$H")

    printf "  %-5s  %-8s  " "${IDX}" "${H}"

    for S in ${SEED_LIST}; do
        RUN_DIR="${RUNS_DIR}/hist_bank_sf_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact/N_4/arch_adnn"
        SUMMARY="${RUN_DIR}/summary.json"

        if [ ! -d "$RUN_DIR" ]; then
            printf "${RED}%-9s${NC} " "NO_DIR"
            TRN_NODIR=$((TRN_NODIR+1))
        elif [ ! -f "$SUMMARY" ]; then
            CONTENTS=$(ls "$RUN_DIR" 2>/dev/null | wc -l)
            printf "${RED}%-9s${NC} " "EMPTY(${CONTENTS})"
            TRN_EMPTY=$((TRN_EMPTY+1))
        else
            EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
            SECS=$(python3 -c "import json; print(int(json.load(open('${SUMMARY}')).get('elapsed_seconds', 0)))" 2>/dev/null || echo "0")
            VIOL=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('sf_violations', '?'))" 2>/dev/null || echo "?")

            if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
                HRS=$(python3 -c "print(f'{${SECS}/3600:.1f}')" 2>/dev/null || echo "?")
                if [ "$VIOL" != "0" ] && [ "$VIOL" != "?" ]; then
                    printf "${YELLOW}%-9s${NC} " "V=${VIOL}"
                else
                    printf "${GREEN}%-9s${NC} " "OK ${HRS}h"
                fi
                TRN_OK=$((TRN_OK+1))
                TIMING_SUM=$((TIMING_SUM+SECS))
                TIMING_COUNT=$((TIMING_COUNT+1))
            else
                printf "${YELLOW}%-9s${NC} " "E=${EPOCHS}"
                TRN_STALE=$((TRN_STALE+1))
            fi
        fi
    done
    echo ""
done

N_TRN_TOTAL=$((N_GRID * 3))
echo ""
echo "  ─────────────────────────────────"
echo "  OK (${EXPECTED_EPOCHS} ep):   ${TRN_OK}/${N_TRN_TOTAL}"
echo "  Stale (wrong ep): ${TRN_STALE}"
echo "  Empty (no summ):  ${TRN_EMPTY}"
echo "  No directory:     ${TRN_NODIR}"

if [ "$TIMING_COUNT" -gt 0 ]; then
    AVG=$((TIMING_SUM / TIMING_COUNT))
    AVG_HRS=$(python3 -c "print(f'{${AVG}/3600:.1f}')" 2>/dev/null || echo "?")
    echo ""
    echo "  Avg elapsed per completed seed: ${AVG_HRS}h (${AVG}s)"
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " SUMMARY"
echo "════════════════════════════════════════════════════════"
echo "  Grid points:        ${N_GRID}"
echo "  Configs:            ${N_CONFIGS:-0}/${N_GRID}"
echo "  Precompute (orig):  ${PRE_OK}/${N_PRE_TOTAL}"
echo "  Training (sf):      ${TRN_OK}/${N_TRN_TOTAL}"
REMAINING=$((N_TRN_TOTAL - TRN_OK))
echo "  Remaining:          ${REMAINING}"
