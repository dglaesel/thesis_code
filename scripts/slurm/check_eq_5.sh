#!/bin/bash
# Check the 5 equities training tasks. Login node.
# Usage: bash scripts/slurm/check_eq_5.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

for TASK in 30 66 90 114 129; do
    echo "--- task ${TASK} ---"
    sacct -j 3932650_${TASK} --format=JobID%-20,State%-15,Elapsed,MaxRSS,ExitCode -n 2>/dev/null | head -3
    ERR="results/slurm/eq_qm_3932650_${TASK}.err"
    [ -f "$ERR" ] && [ -s "$ERR" ] && { echo "  .err:"; tail -3 "$ERR" | sed 's/^/    /'; }
    echo ""
done

# Ground truth
EQ_DONE=$(find results/equities/V_MA/runs_qmax/eq_vma_qm_gp* -name "summary.json" 2>/dev/null | wc -l)
echo "Equities total: ${EQ_DONE}/150"
