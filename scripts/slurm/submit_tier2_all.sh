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
echo "   3. adnn N=3 × 5H     —   5 tasks, 10h walltime each"
echo "   4. adnn N=4 × 5H     —   5 tasks, 18h walltime each"
echo ""
echo " Filtration (precompute 4h + train 16h, per K):"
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

H_VALUES=(0.125 0.25 0.375 0.5 0.75)

for H in "${H_VALUES[@]}"; do
  DNN3_JOB=$(
    sbatch --parsable \
      --dependency=afterok:${PRE_JOB} \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n3_perH.sbatch
  )
  echo "[submit] Train dnn N=3 H=${H}: job ${DNN3_JOB} (depends on ${PRE_JOB})"
done

for H in "${H_VALUES[@]}"; do
  DNN4_JOB=$(
    sbatch --parsable \
      --dependency=afterok:${PRE_JOB} \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n4_perH.sbatch
  )
  echo "[submit] Train dnn N=4 H=${H}: job ${DNN4_JOB} (depends on ${PRE_JOB})"
done

# ---------------------------------------------------------------
# Stage 3: Filtration (precompute → train, per K value)
# ---------------------------------------------------------------
for FILT_K in 500 1000 2000; do
  FPRE_JOB=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K="${FILT_K}" \
      scripts/slurm/phase2_filtration_precompute.sbatch
  )
  echo "[submit] Filt K=${FILT_K} pre:   job ${FPRE_JOB} (independent)"

  FTRN_JOB=$(
    sbatch --parsable \
      --dependency=afterok:${FPRE_JOB} \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K="${FILT_K}" \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] Filt K=${FILT_K} train: job ${FTRN_JOB} (depends on ${FPRE_JOB})"
done

echo ""
echo "[submit] 19 jobs submitted. Monitor with: squeue -u \$USER"
