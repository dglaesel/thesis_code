#!/bin/bash
# Submit historical bank pipeline: precompute → train (with dependency)
set -euo pipefail
JOB_PRE=$(sbatch --parsable scripts/slurm/historical_bank_precompute.sbatch)
echo "Precompute: ${JOB_PRE}"
JOB_TRAIN=$(sbatch --parsable --dependency=afterok:${JOB_PRE} scripts/slurm/historical_bank_train.sbatch)
echo "Train:      ${JOB_TRAIN} (after ${JOB_PRE})"
