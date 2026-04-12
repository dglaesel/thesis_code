#!/bin/bash
# Grid rebuild + precompute, chained. One command.
#
# Usage (from project root on HPC):
#   bash scripts/slurm/petroleum_grid_and_precompute.sh

set -euo pipefail

echo "Submitting grid rebuild..."
JOB_GRID=$(sbatch --parsable scripts/slurm/petroleum_grid_rebuild.sbatch)
echo "  grid job: ${JOB_GRID}"

echo "Submitting precompute (depends on grid)..."
JOB_PRE=$(sbatch --parsable --dependency=afterok:${JOB_GRID} scripts/slurm/historical_bank_precompute.sbatch)
echo "  precompute job: ${JOB_PRE}"

echo ""
echo "Done. Monitor with: squeue -u \$USER"
echo "After precompute completes, submit training:"
echo "  sbatch scripts/slurm/petroleum_qmax_train.sbatch"
