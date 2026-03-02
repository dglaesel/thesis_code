#!/bin/bash
# Resubmit all filtration precompute+train (K=500, 1000, 1500).
#
# The precompute sbatch now runs in two phases:
#   Phase 1: standard (d=2) — small memory, high parallelism
#   Phase 2: oracle (d=3) — large memory, low parallelism
#
# Oracle memory per task (N=4, M=131072):
#   K=500:  ~15-20 GB → 4 parallel @ 96G
#   K=1000: ~25-35 GB → 2 parallel @ 96G
#   K=1500: ~40-55 GB → 1 parallel @ 96G (or 2 @ 160G)
#
# Usage (from project root):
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

# --- K=500: std=5 parallel, oracle=2 parallel, 120G ---
# Measured: oracle K=500 uses ~23 GB/task. 4@96G OOM'd (92.63/96).
# Safe: 2 parallel @ 120G → ~46 GB + 74 GB headroom.
PRE500=$(
  sbatch --parsable \
    --mem=120G \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500,MAX_PARALLEL_STD=5,MAX_PARALLEL_ORA=2 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=500  pre:   job ${PRE500} (std=5, ora=2, 120G)"

TRN500=$(
  sbatch --parsable \
    --dependency=afterok:${PRE500} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=500  train: job ${TRN500} (depends on ${PRE500})"

# --- K=1000: std=5 parallel, oracle=1 sequential, 120G ---
# Oracle K=1000 ~35-40 GB/task. 2@96G likely OOM.
# Safe: 1 sequential @ 120G.
PRE1000=$(
  sbatch --parsable \
    --mem=120G \
    --time=06:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000,MAX_PARALLEL_STD=5,MAX_PARALLEL_ORA=1 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=1000 pre:   job ${PRE1000} (std=5, ora=1, 120G)"

TRN1000=$(
  sbatch --parsable \
    --dependency=afterok:${PRE1000} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=1000 train: job ${TRN1000} (depends on ${PRE1000})"

# --- K=1500: std=5 parallel, oracle=1 sequential, 120G ---
# Oracle K=1500 ~50-55 GB/task. Must be sequential.
PRE1500=$(
  sbatch --parsable \
    --mem=120G \
    --time=08:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1500,MAX_PARALLEL_STD=5,MAX_PARALLEL_ORA=1 \
    scripts/slurm/phase2_filtration_precompute.sbatch
)
echo "[submit] Filt K=1500 pre:   job ${PRE1500} (std=5, ora=1 sequential, 120G)"

TRN1500=$(
  sbatch --parsable \
    --dependency=afterok:${PRE1500} \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1500 \
    scripts/slurm/phase2_filtration_train.sbatch
)
echo "[submit] Filt K=1500 train: job ${TRN1500} (depends on ${PRE1500})"

echo ""
echo "[submit] 6 jobs submitted. Monitor with: squeue -u \$USER"
