#!/bin/bash
# Resubmit pending Tier 2 jobs as smaller per-H / per-K splits.
#
# Cancels the old monolithic pending jobs and resubmits as:
#   - 5 × dnn N=3 per-H  (10h each, 5 seeds parallel)
#   - 5 × dnn N=4 per-H  (18h each, 5 seeds parallel)
#   - 3 × filtration precompute per-K  (4h each)
#   - 3 × filtration train per-K  (16h each, depends on its precompute)
#   = 16 jobs total
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/resubmit_tier2_pending.sh [RUN_ID] [JOB_IDS_TO_CANCEL]
#
# Examples:
#   bash scripts/slurm/resubmit_tier2_pending.sh 20260301_141024
#   bash scripts/slurm/resubmit_tier2_pending.sh 20260301_141024 3346502,3346503,3346504,3346505,3346506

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

# --- Optionally cancel old pending jobs ---
CANCEL_IDS="${2:-}"
if [ -n "$CANCEL_IDS" ]; then
  echo "[cancel] Cancelling old jobs: ${CANCEL_IDS}"
  scancel ${CANCEL_IDS//,/ }
fi

# --- Verify precompute features exist ---
FEAT_DIR="results/phase2/features/${RUN_ID}/tier_T2"
if [ ! -d "$FEAT_DIR" ]; then
  echo "ERROR: Feature directory not found: ${FEAT_DIR}"
  echo "Run precompute first, or check RUN_ID."
  exit 1
fi

N_FEATURES=$(find "$FEAT_DIR" -name windows_meta.json 2>/dev/null | wc -l)
echo "============================================"
echo " Tier 2 resubmit (split) — RUN_ID: ${RUN_ID}"
echo " Precompute features: ${N_FEATURES}/25"
echo "============================================"

if [ "$N_FEATURES" -lt 25 ]; then
  echo "WARNING: Only ${N_FEATURES}/25 precompute features found!"
  echo ""
fi

mkdir -p results/slurm

H_VALUES=(0.125 0.25 0.375 0.5 0.75)

# --- Submit 5 × dnn N=3 per-H ---
echo ""
echo "--- dnn N=3 (5 jobs × 5 seeds each) ---"
for H in "${H_VALUES[@]}"; do
  JOB=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n3_perH.sbatch
  )
  echo "[submit] dnn N=3 H=${H}: job ${JOB}"
done

# --- Submit 5 × dnn N=4 per-H ---
echo ""
echo "--- dnn N=4 (5 jobs × 5 seeds each) ---"
for H in "${H_VALUES[@]}"; do
  JOB=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n4_perH.sbatch
  )
  echo "[submit] dnn N=4 H=${H}: job ${JOB}"
done

# --- Submit 3 × filtration (precompute → train per K) ---
echo ""
echo "--- Filtration (3 × precompute + 3 × train) ---"
for FILT_K in 500 1000 1500; do
  FPRE_JOB=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K="${FILT_K}" \
      scripts/slurm/phase2_filtration_precompute.sbatch
  )
  echo "[submit] Filt K=${FILT_K} pre:   job ${FPRE_JOB}"

  FTRN_JOB=$(
    sbatch --parsable \
      --dependency=afterok:${FPRE_JOB} \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K="${FILT_K}" \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] Filt K=${FILT_K} train: job ${FTRN_JOB} (depends on ${FPRE_JOB})"
done

echo ""
echo "[submit] 16 jobs submitted. Monitor with: squeue -u \$USER"
echo "[submit] Check status:  bash scripts/slurm/check_tier2.sh ${RUN_ID}"
