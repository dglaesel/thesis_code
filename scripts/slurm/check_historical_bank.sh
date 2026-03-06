#!/bin/bash
# Check historical policy bank status: grid parameters, configs, training results.
# Usage: bash scripts/slurm/check_historical_bank.sh

set -euo pipefail

RESULTS_DIR=${RESULTS_DIR:-results/historical}
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_configs}
GRID_JSON="${RESULTS_DIR}/petroleum/param_grid.json"
BANK_DIR="${RESULTS_DIR}/petroleum/bank"
SEED_LIST="0 1 2"
EXPECTED_EPOCHS=2560  # adnn = 2500 + (3-1)*30 warm restarts

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

echo ""
echo "════════════════════════════════════════════════════════"
echo " 1. Grid Parameters (param_grid.json)"
echo "════════════════════════════════════════════════════════"

if [ ! -f "${GRID_JSON}" ]; then
    echo -e "  ${RED}NOT FOUND: ${GRID_JSON}${NC}"
    echo "  Run Phase 3 (historical_grid.py) first."
    exit 1
fi

N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
echo "  Grid file: ${GRID_JSON}"
echo "  Grid points: ${N_GRID}"
echo ""

# Print grid parameters with statistics
python3 -c "
import json, sys

with open('${GRID_JSON}') as f:
    g = json.load(f)

pts = g['grid_points']
n = len(pts)

# Print header
print(f'  {\"idx\":>4s}  {\"kappa0\":>8s}  {\"d_kappa\":>8s}  {\"gamma\":>8s}  {\"alpha\":>8s}  {\"theta\":>8s}  {\"xi\":>8s}  {\"H\":>8s}')
print(f'  {\"----\":>4s}  {\"------\":>8s}  {\"-------\":>8s}  {\"-----\":>8s}  {\"-----\":>8s}  {\"-----\":>8s}  {\"--\":>8s}  {\"-----\":>8s}')

for gp in pts:
    idx = gp['idx']
    print(f'  {idx:4d}  {gp[\"kappa0\"]:8.3f}  {gp[\"delta_kappa\"]:8.3f}  {gp[\"gamma\"]:8.1f}  {gp[\"alpha_cir\"]:8.3f}  {gp[\"theta_cir\"]:8.4f}  {gp[\"xi_cir\"]:8.4f}  {gp[\"H\"]:8.4f}')

# Statistics
print()
print('  Parameter ranges:')
for key in ['kappa0', 'delta_kappa', 'gamma', 'alpha_cir', 'theta_cir', 'xi_cir', 'H']:
    vals = [gp[key] for gp in pts]
    unique = len(set(f'{v:.6f}' for v in vals))
    lo, hi = min(vals), max(vals)
    print(f'    {key:<14s}  min={lo:8.4f}  max={hi:8.4f}  unique={unique}/{n}')

# Warn about degenerate parameters
h_vals = [gp['H'] for gp in pts]
k_vals = [gp['kappa0'] for gp in pts]
h_unique = len(set(f'{v:.4f}' for v in h_vals))
k_unique = len(set(f'{v:.4f}' for v in k_vals))

print()
if h_unique <= 2:
    print(f'  ⚠  WARNING: H has only {h_unique} unique value(s) — grid may be degenerate')
if k_unique <= 2:
    print(f'  ⚠  WARNING: kappa0 has only {k_unique} unique value(s) — grid may be degenerate')
if min(h_vals) > 0.9:
    print(f'  ⚠  WARNING: all H > 0.9 (min={min(h_vals):.4f}) — Whittle MLE likely broken')
if max(k_vals) < 1.0:
    print(f'  ⚠  WARNING: all kappa0 < 1.0 (max={max(k_vals):.4f}) — suspiciously low')
"

echo ""
echo "════════════════════════════════════════════════════════"
echo " 2. Per-Grid-Point Config Files"
echo "════════════════════════════════════════════════════════"

if [ ! -d "${CONFIG_DIR}" ]; then
    echo -e "  ${RED}Config directory NOT FOUND: ${CONFIG_DIR}${NC}"
    echo "  Run: python scripts/historical_bank_generate_configs.py --grid ${GRID_JSON}"
    CONFIGS_OK=0
else
    N_CONFIGS=$(ls "${CONFIG_DIR}"/gp_*.yaml 2>/dev/null | wc -l)
    if [ "$N_CONFIGS" -eq "$N_GRID" ]; then
        echo -e "  ${GREEN}${N_CONFIGS}/${N_GRID} config files present${NC}"
        CONFIGS_OK=1
    else
        echo -e "  ${RED}${N_CONFIGS}/${N_GRID} config files${NC}"
        echo "  Missing configs:"
        for (( i=0; i<N_GRID; i++ )); do
            IDX=$(printf "%03d" $i)
            if [ ! -f "${CONFIG_DIR}/gp_${IDX}.yaml" ]; then
                echo "    ✗  gp_${IDX}.yaml"
            fi
        done
        CONFIGS_OK=0
    fi
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " 3. Precompute Status"
echo "════════════════════════════════════════════════════════"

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
            if [ "$PRE_MISS" -le 10 ]; then
                echo "  ✗  gp_${IDX} H=${H} seed=${S}"
            fi
        fi
    done
done

N_PRE_TOTAL=$((N_GRID * 3))
if [ "$PRE_OK" -eq "$N_PRE_TOTAL" ]; then
    echo -e "  ${GREEN}${PRE_OK}/${N_PRE_TOTAL} precompute complete${NC}"
else
    echo -e "  ${RED}${PRE_OK}/${N_PRE_TOTAL} precompute complete, ${PRE_MISS} missing${NC}"
    if [ "$PRE_MISS" -gt 10 ]; then
        echo "  (showing first 10 only)"
    fi
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " 4. Training Status"
echo "════════════════════════════════════════════════════════"

TRN_OK=0; TRN_STALE=0; TRN_EMPTY=0; TRN_NODIR=0
STALE_LIST=()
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
        RUN_DIR="results/phase2/runs/hist_bank_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact/N_4/arch_adnn"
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

            if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
                HRS=$(python3 -c "print(f'{${SECS}/3600:.1f}')" 2>/dev/null || echo "?")
                printf "${GREEN}%-9s${NC} " "OK ${HRS}h"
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
echo " 5. Bank Collection"
echo "════════════════════════════════════════════════════════"

if [ ! -d "${BANK_DIR}" ]; then
    echo "  Bank directory not created yet"
else
    BANK_POLICIES=$(find "${BANK_DIR}" -name "policy.pt" 2>/dev/null | wc -l)
    echo "  Policies in bank: ${BANK_POLICIES}/${N_TRN_TOTAL}"
    if [ -f "${BANK_DIR}/grid_meta.json" ]; then
        echo -e "  grid_meta.json: ${GREEN}present${NC}"
    else
        echo -e "  grid_meta.json: ${RED}missing${NC}"
    fi
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " SUMMARY"
echo "════════════════════════════════════════════════════════"
echo "  Grid points:        ${N_GRID}"
echo "  Configs:            ${N_CONFIGS:-0}/${N_GRID}"
echo "  Precompute:         ${PRE_OK}/${N_PRE_TOTAL}"
echo "  Training:           ${TRN_OK}/${N_TRN_TOTAL}"
REMAINING=$((N_TRN_TOTAL - TRN_OK))
echo "  Remaining:          ${REMAINING}"
