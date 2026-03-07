#!/bin/bash
#SBATCH --job-name=hb-gate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm/hb_gate_%j.out
#SBATCH --error=results/slurm/hb_gate_%j.err

# Gate script: checks if all 150 training tasks are complete.
# If yes  → submits the evaluation job.
# If no   → re-submits itself to check again in 30 minutes.
#
# Usage:
#   sbatch scripts/slurm/gate_and_evaluate.sbatch
#
# Or with dependency on training array job:
#   sbatch --dependency=afterany:JOBID scripts/slurm/gate_and_evaluate.sbatch

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"

# --- Configuration ---
GRID_JSON="results/historical/petroleum/param_grid.json"
EXPECTED_EPOCHS=2560
SEED_LIST="0 1 2"
RETRY_DELAY="30"  # minutes

echo "============================================"
echo " Policy bank gate check"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

# --- Count completed tasks ---
N_GRID=$(python3 -c "import json; g=json.load(open('${GRID_JSON}')); print(len(g['grid_points']))")
N_TOTAL=$((N_GRID * 3))

# Read H values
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

N_OK=0
N_MISSING=0
MISSING_LIST=""

for (( i=0; i<N_GRID; i++ )); do
    IDX=$(printf "%03d" $i)
    H="${H_ARRAY[$i]}"
    H_TAG=$(h_tag "$H")

    for S in ${SEED_LIST}; do
        RUN_DIR="results/phase2/runs/hist_bank_gp${IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${S}/integrator_exact/N_4/arch_adnn"
        SUMMARY="${RUN_DIR}/summary.json"

        if [ -f "$SUMMARY" ]; then
            EPOCHS=$(python3 -c "import json; print(json.load(open('${SUMMARY}')).get('total_epochs','?'))" 2>/dev/null || echo "?")
            if [ "$EPOCHS" = "$EXPECTED_EPOCHS" ]; then
                N_OK=$((N_OK+1))
            else
                N_MISSING=$((N_MISSING+1))
                MISSING_LIST="${MISSING_LIST}  gp${IDX}/seed${S} (epochs=${EPOCHS})\n"
            fi
        else
            N_MISSING=$((N_MISSING+1))
            MISSING_LIST="${MISSING_LIST}  gp${IDX}/seed${S} (no summary)\n"
        fi
    done
done

echo ""
echo "  Complete: ${N_OK}/${N_TOTAL}"
echo "  Missing:  ${N_MISSING}"

if [ "$N_OK" -eq "$N_TOTAL" ]; then
    echo ""
    echo "  ALL TASKS COMPLETE — submitting evaluation job"
    echo ""

    # Submit the evaluation
    EVAL_JOBID=$(sbatch --parsable scripts/slurm/historical_bank_evaluate.sbatch)
    echo "  Evaluation job submitted: ${EVAL_JOBID}"
    echo "  Monitor with: squeue -j ${EVAL_JOBID}"
    echo ""
    echo "[gate] Done. Evaluation running."
else
    echo ""
    echo "  Missing tasks:"
    echo -e "${MISSING_LIST}"

    # Re-submit self to check again later
    GATE_JOBID=$(sbatch --parsable --begin=now+${RETRY_DELAY}minutes scripts/slurm/gate_and_evaluate.sbatch)
    echo "  Re-scheduled gate check in ${RETRY_DELAY} min: job ${GATE_JOBID}"
    echo ""
    echo "[gate] Waiting. Will check again at $(date -d "+${RETRY_DELAY} minutes" 2>/dev/null || echo "~${RETRY_DELAY}min from now")."
fi
