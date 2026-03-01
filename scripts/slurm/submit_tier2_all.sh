#!/bin/bash
# Submit all Tier 2 experiments: precompute -> 4 train jobs + 3 filtration.
#
# All train jobs share the same RUN_ID — results land in the same directory
# tree regardless of which SLURM job produced them. The split is purely
# for scheduling efficiency (light tasks finish fast, heavy tasks get
# dedicated resources and longer walltime).
#
# Run from the project root inside your workspace:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/submit_tier2_all.sh
#
# Optional env vars:
#   RUN_ID    (default: auto-generated timestamp)
#   WS_NAME   (default: thesis)

set -euo pipefail

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}

echo "============================================"
echo " Tier 2 submission — RUN_ID: ${RUN_ID}"
echo "============================================"
echo ""
echo " Train jobs (all depend on precompute, share RUN_ID):"
echo "   1. alin all N        — 100 tasks,  4h walltime"
echo "   2. adnn N=1,2        —  50 tasks,  8h walltime"
echo "   3. adnn N=3          —  25 tasks, 16h walltime"
echo "   4. adnn N=4          —  25 tasks, 30h walltime"
echo ""
echo " Filtration (independent, 1500 epochs):"
echo "   K=500, K=1000, K=2000"
echo ""

mkdir -p results/slurm

# ---------------------------------------------------------------
# Stage 1: Precompute (25 tasks, ~2h)
# ---------------------------------------------------------------
PRE_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_precompute.sbatch
)
echo "[submit] Precompute:    job ${PRE_JOB}"

# ---------------------------------------------------------------
# Stage 2: Train — 4 jobs, all depend on precompute
# ---------------------------------------------------------------
ALIN_JOB=$(
  sbatch --parsable \
    --dependency=afterok:${PRE_JOB} \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_alin.sbatch
)
echo "[submit] Train alin:    job ${ALIN_JOB} (depends on ${PRE_JOB})"

DNN12_JOB=$(
  sbatch --parsable \
    --dependency=afterok:${PRE_JOB} \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n12.sbatch
)
echo "[submit] Train dnn N≤2: job ${DNN12_JOB} (depends on ${PRE_JOB})"

DNN3_JOB=$(
  sbatch --parsable \
    --dependency=afterok:${PRE_JOB} \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n3.sbatch
)
echo "[submit] Train dnn N=3: job ${DNN3_JOB} (depends on ${PRE_JOB})"

DNN4_JOB=$(
  sbatch --parsable \
    --dependency=afterok:${PRE_JOB} \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n4.sbatch
)
echo "[submit] Train dnn N=4: job ${DNN4_JOB} (depends on ${PRE_JOB})"

# ---------------------------------------------------------------
# Stage 3: Filtration (independent, one per K value)
# ---------------------------------------------------------------
for FILT_K in 500 1000 2000; do
  FILT_JOB=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K="${FILT_K}" \
      scripts/slurm/phase2_filtration.sbatch
  )
  echo "[submit] Filtration K=${FILT_K}: job ${FILT_JOB} (independent)"
done

echo ""
echo "[submit] 8 jobs submitted. Monitor with: squeue -u \$USER"
