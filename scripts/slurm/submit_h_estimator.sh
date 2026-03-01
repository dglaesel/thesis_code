#!/bin/bash
# Submit H-estimator experiment: workers + aggregation.
#
# Run from the project root inside your workspace:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/submit_h_estimator.sh
#
# Optional env vars:
#   M              (default: 50000, paths per H)
#   MAX_PARALLEL   (default: 20, concurrent workers)
#   SKIP_AGGREGATE (default: 0, set to 1 to skip aggregation)

set -euo pipefail

SKIP_AGGREGATE=${SKIP_AGGREGATE:-0}

echo "============================================"
echo " H-Estimator submission"
echo "============================================"
echo "  M:              ${M:-50000}"
echo "  MAX_PARALLEL:   ${MAX_PARALLEL:-20}"
echo "  SKIP_AGGREGATE: ${SKIP_AGGREGATE}"
echo ""

mkdir -p results/slurm

# Step 1: Workers (97 H values)
WORKER_JOB=$(
  sbatch --parsable \
    --export=ALL \
    scripts/slurm/h_estimator_workers.sbatch
)
echo "[submit] workers job: ${WORKER_JOB}"

# Step 2: Aggregate (depends on workers)
if [[ "${SKIP_AGGREGATE}" != "1" ]]; then
  AGG_JOB=$(
    sbatch --parsable \
      --dependency=afterok:${WORKER_JOB} \
      --export=ALL \
      scripts/slurm/h_estimator_aggregate.sbatch
  )
  echo "[submit] aggregate job: ${AGG_JOB} (depends on ${WORKER_JOB})"
else
  echo "[submit] aggregate: SKIPPED"
fi

echo ""
echo "[submit] done. Monitor with: squeue -u \$USER"
