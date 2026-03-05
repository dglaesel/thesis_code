#!/bin/bash
# Submit 4 adnn memory-profiling jobs (one per N) with 30G each.
# Each job trains one real seed — not wasted compute.
#
# Usage: bash scripts/slurm/submit_profile_adnn.sh RUN_ID
# After completion: bash scripts/slurm/read_profile_adnn_results.sh

set -euo pipefail

RUN_ID=${1:?Usage: submit_profile_adnn.sh RUN_ID}

if [ ! -d "results/phase2" ]; then
  echo "ERROR: run from project root (results/phase2 not found)"
  exit 1
fi

mkdir -p results/slurm
JOBID_FILE="results/slurm/profile_adnn_jobids.txt"
> "$JOBID_FILE"

echo "============================================"
echo " Submitting adnn memory profiling jobs"
echo " RUN_ID: ${RUN_ID}"
echo "============================================"
echo ""

for N in 1 2 3 4; do
  JOB=$(sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",N="${N}" \
    scripts/slurm/profile_adnn_memory.sbatch)

  echo "${N} ${JOB}" >> "$JOBID_FILE"
  echo "  N=${N}: job ${JOB}"
done

echo ""
echo "  Job IDs saved to: ${JOBID_FILE}"
echo ""
echo "  Monitor:  squeue -u \$USER --name=adnn-prof"
echo "  Results:  bash scripts/slurm/read_profile_adnn_results.sh"
