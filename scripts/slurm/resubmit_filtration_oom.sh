#!/bin/bash
# Resubmit all filtration precompute+train (K=500, 1000, 1500).
#
# K=500:  default resources (96G, 10 parallel)
# K=1000: reduced parallelism (160G, 4 parallel) — OOM at 96G/10
# K=1500: reduced parallelism (160G, 3 parallel) — OOM at 96G/10
#
# Usage (from project root):
#   scancel 3346600 3346602 3346604   # cancel old DependencyNeverSatisfied
#   bash scripts/slurm/resubmit_filtration_oom.sh [RUN_ID]

set -euo pipefail

# --- Accept RUN_ID from argument, env var, or auto-detect ---
if [ -n "${1:-}" ]; then
  RUN_ID="$1"
elif [ -z "${RUN_ID:-}" ]; then
  RUN_ID=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep -v '_filtK' \
    | sort -u -r | head -1)
  if [ -z "$RUN_ID" ]; then
    echo "ERROR: No Tier 2 features found. Pass RUN_ID as argument."
    exit 1
  fi
  echo "[auto-detect] Found RUN_ID: ${RUN_ID}"
fi

echo "============================================"
echo " Filtration resubmit — RUN_ID: ${RUN_ID}"
echo "============================================"

mkdir -p results/slurm

# --- K=500: default resources (96G, 10 parallel, 4h) ---
PRE500=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=500  pre:   job ${PRE500} (10 parallel, 96G)"

TRN500=$(
  sbatch --parsable \
    --dependency=afterok:${PRE500} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=500  train: job ${TRN500} (depends on ${PRE500})"

# --- K=1000: MAX_PARALLEL=4, 160G, 6h ---
PRE1000=$(
  sbatch --parsable \
    --mem=160G --time=06:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000,MAX_PARALLEL=4 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=1000 pre:   job ${PRE1000} (4 parallel, 160G)"

TRN1000=$(
  sbatch --parsable \
    --dependency=afterok:${PRE1000} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=1000 train: job ${TRN1000} (depends on ${PRE1000})"

# --- K=1500: MAX_PARALLEL=3, 160G, 6h ---
PRE1500=$(
  sbatch --parsable \
    --mem=160G --time=06:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1500,MAX_PARALLEL=3 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=1500 pre:   job ${PRE1500} (3 parallel, 160G)"

TRN1500=$(
  sbatch --parsable \
    --dependency=afterok:${PRE1500} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1500 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=1500 train: job ${TRN1500} (depends on ${PRE1500})"

echo ""
echo "[submit] 6 jobs submitted. Monitor with: squeue -u \$USER"
