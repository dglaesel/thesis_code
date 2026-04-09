#!/bin/bash
# Launch equities (V/MA) Q-MAX pipeline: precompute → train (chained).
# Usage: bash scripts/slurm/launch_equities_qmax.sh
set -euo pipefail
cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"

JOB_PRE=$(sbatch --parsable scripts/slurm/equities_qmax_precompute.sbatch)
echo "Precompute submitted: ${JOB_PRE}"

JOB_TRAIN=$(sbatch --parsable --dependency=afterok:${JOB_PRE} scripts/slurm/equities_qmax_train.sbatch)
echo "Training submitted: ${JOB_TRAIN} (starts after ${JOB_PRE})"
echo "Monitor: squeue -u \$USER"
