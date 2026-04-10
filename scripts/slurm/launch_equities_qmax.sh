#!/bin/bash
# Launch equities (V/MA) Q-MAX pipeline:
# setup (configs + tasklist) → array precompute (75 concurrent) → array training (75 concurrent).
# Usage: bash scripts/slurm/launch_equities_qmax.sh
set -euo pipefail
cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"

JOB_SETUP=$(sbatch --parsable scripts/slurm/equities_qmax_setup.sbatch)
echo "Setup submitted:     ${JOB_SETUP}"

JOB_PRE=$(sbatch --parsable --dependency=afterok:${JOB_SETUP} scripts/slurm/equities_qmax_precompute.sbatch)
echo "Precompute submitted: ${JOB_PRE} (starts after ${JOB_SETUP})"

JOB_TRAIN=$(sbatch --parsable --dependency=afterok:${JOB_PRE} scripts/slurm/equities_qmax_train.sbatch)
echo "Training submitted:   ${JOB_TRAIN} (starts after ${JOB_PRE})"
echo "Monitor: squeue -u \$USER"
