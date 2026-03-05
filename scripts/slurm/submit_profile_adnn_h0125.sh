#!/bin/bash
# Submit 4 adnn memory-profiling jobs at H=0.125 (one per N) with 30G, 36h.
# H=0.125 is worst-case anti-persistent — gives true runtime upper bound.
# Each job trains one real seed.
#
# Usage: bash scripts/slurm/submit_profile_adnn_h0125.sh RUN_ID
# After completion: bash scripts/slurm/read_profile_adnn_h0125_results.sh

set -euo pipefail

RUN_ID=${1:?Usage: submit_profile_adnn_h0125.sh RUN_ID}

if [ ! -d "results/phase2" ]; then
  echo "ERROR: run from project root (results/phase2 not found)"
  exit 1
fi

mkdir -p results/slurm
JOBID_FILE="results/slurm/profile_adnn_h0125_jobids.txt"
> "$JOBID_FILE"

echo "============================================"
echo " Submitting adnn H=0.125 profiling jobs"
echo " RUN_ID: ${RUN_ID}"
echo " 30G, 36h walltime per job"
echo "============================================"
echo ""

for N in 1 2 3 4; do
  JOB=$(sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",N="${N}" \
    scripts/slurm/profile_adnn_memory_h0125.sbatch)

  echo "${N} ${JOB}" >> "$JOBID_FILE"
  echo "  N=${N}: job ${JOB}"
done

echo ""
echo "  Job IDs saved to: ${JOBID_FILE}"
echo ""
echo "  Monitor:  squeue -u \$USER --name=adnn-pr2"
echo "  Results:  bash scripts/slurm/read_profile_adnn_h0125_results.sh"
