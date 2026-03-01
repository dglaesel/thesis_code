#!/bin/bash
# Resubmit Tier 2 training + filtration jobs (precompute already done).
#
# Use this when precompute features already exist and you only need to
# (re)submit the 4 train jobs + 3 filtration jobs.
#
# Run from the project root inside your workspace:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/resubmit_tier2_train.sh
#
# Required: RUN_ID env var or pass as argument:
#   bash scripts/slurm/resubmit_tier2_train.sh 20260301_141024

set -euo pipefail

# --- Accept RUN_ID from argument, env var, or auto-detect ---
if [ -n "${1:-}" ]; then
  RUN_ID="$1"
elif [ -z "${RUN_ID:-}" ]; then
  # Auto-detect from existing features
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

# --- Verify precompute features exist ---
FEAT_DIR="results/phase2/features/${RUN_ID}/tier_T2"
if [ ! -d "$FEAT_DIR" ]; then
  echo "ERROR: Feature directory not found: ${FEAT_DIR}"
  echo "Run precompute first, or check RUN_ID."
  exit 1
fi

N_FEATURES=$(find "$FEAT_DIR" -name windows_meta.json 2>/dev/null | wc -l)
echo "============================================"
echo " Tier 2 resubmit — RUN_ID: ${RUN_ID}"
echo " Precompute features: ${N_FEATURES}/25"
echo "============================================"

if [ "$N_FEATURES" -lt 25 ]; then
  echo "WARNING: Only ${N_FEATURES}/25 precompute features found!"
  echo "Some training tasks may fail. Consider re-running precompute first."
  echo ""
fi

mkdir -p results/slurm

# --- Submit 4 train jobs (no dependency, precompute already done) ---
ALIN_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_alin.sbatch
)
echo "[submit] Train alin:    job ${ALIN_JOB}"

DNN12_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n12.sbatch
)
echo "[submit] Train dnn N≤2: job ${DNN12_JOB}"

DNN3_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n3.sbatch
)
echo "[submit] Train dnn N=3: job ${DNN3_JOB}"

DNN4_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n4.sbatch
)
echo "[submit] Train dnn N=4: job ${DNN4_JOB}"

# --- Submit 3 filtration jobs (independent) ---
FILT500_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
    scripts/slurm/phase2_filtration.sbatch
)
echo "[submit] Filtration K=500:  job ${FILT500_JOB}"

FILT1000_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000 \
    scripts/slurm/phase2_filtration.sbatch
)
echo "[submit] Filtration K=1000: job ${FILT1000_JOB}"

FILT2000_JOB=$(
  sbatch --parsable \
    --export=ALL,RUN_ID="${RUN_ID}",FILT_K=2000 \
    scripts/slurm/phase2_filtration.sbatch
)
echo "[submit] Filtration K=2000: job ${FILT2000_JOB}"

echo ""
echo "[submit] 7 jobs submitted. Monitor with: squeue -u \$USER"
echo "[submit] Check status:  bash scripts/slurm/check_tier2.sh ${RUN_ID}"
