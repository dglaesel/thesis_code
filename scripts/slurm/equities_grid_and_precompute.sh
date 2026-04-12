#!/bin/bash
# Equities V/MA: grid rebuild → array precompute. One command.
#
# Usage (from project root on HPC):
#   bash scripts/slurm/equities_grid_and_precompute.sh

set -euo pipefail

echo "Submitting equities grid rebuild..."
JOB_GRID=$(sbatch --parsable scripts/slurm/equities_grid_rebuild.sbatch)
echo "  grid job: ${JOB_GRID}"

echo "Submitting equities precompute array (depends on grid)..."
JOB_PRE=$(sbatch --parsable --dependency=afterok:${JOB_GRID} scripts/slurm/equities_qmax_precompute_array.sbatch)
echo "  precompute job: ${JOB_PRE}"

echo ""
echo "Done. Monitor with: squeue -u \$USER"
echo "After precompute completes, submit training:"
echo "  sbatch scripts/slurm/equities_qmax_train.sbatch"
