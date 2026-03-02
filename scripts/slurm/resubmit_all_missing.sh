#!/bin/bash
# Resubmit ALL missing Tier 2 jobs (training + filtration K=500,1000).
#
# Precompute (main 25/25) already done — skipped.
# K=1500 filtration dropped.
#
# What gets submitted:
#   Main training (precompute already on disk, no dependency):
#     1. alin all N             — 100 tasks, 20 parallel,  6h   (1 job)
#     2. adnn N=1,2             —  50 tasks, 25 parallel, 12h   (1 job)
#     3. adnn N=3 × 5H          —   5 tasks each, 14h           (5 jobs)
#     4. adnn N=4 × 5H          —   5 tasks each, 24h           (5 jobs)
#   Filtration (K=500,1000 only — no K=1500):
#     5. K=500  precompute fix  — oracle 2 parallel, 120G        (1 job)
#     6. K=500  training        — 10 tasks, depends on 5         (1 job)
#     7. K=1000 precompute fix  — oracle sequential, 160G        (1 job)
#     8. K=1000 training        — 10 tasks, depends on 7         (1 job)
#   Historical study (upgraded calibration pipeline):
#     9. historical pipeline    — sequential, 32G, 2h            (1 job)
#
#   = 12 main training + 4 filtration + 1 historical = 17 jobs total.
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   bash scripts/slurm/resubmit_all_missing.sh [RUN_ID]

set -euo pipefail

# --- Accept RUN_ID ---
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

FEAT_DIR="results/phase2/features/${RUN_ID}/tier_T2"
if [ ! -d "$FEAT_DIR" ]; then
  echo "ERROR: Feature directory not found: ${FEAT_DIR}"
  exit 1
fi

N_FEATURES=$(find "$FEAT_DIR" -name windows_meta.json 2>/dev/null | wc -l)

echo "============================================================"
echo " Resubmit ALL missing — RUN_ID: ${RUN_ID}"
echo " Precompute features: ${N_FEATURES}/25"
echo " Config num_epochs: $(grep 'num_epochs' config/default.yaml | tail -1 | awk '{print $2}')"
echo "============================================================"
echo ""

if [ "$N_FEATURES" -lt 25 ]; then
  echo "WARNING: Only ${N_FEATURES}/25 precompute features found!"
  echo ""
fi

# --- Cancel zombie jobs ---
echo "[cleanup] Cancelling DependencyNeverSatisfied jobs..."
CANCELLED=0
for JOB in $(squeue -u "$USER" -h -t PD -o "%i %r" 2>/dev/null | grep DependencyNeverSatisfied | awk '{print $1}'); do
  scancel "${JOB}" 2>/dev/null && CANCELLED=$((CANCELLED + 1))
done
echo "  Cancelled ${CANCELLED} zombie jobs"
echo ""

mkdir -p results/slurm

# ==============================================================
# PART 1: Main training (12 jobs, no dependencies)
# ==============================================================
echo "============================================================"
echo " Part 1: Main training (12 jobs)"
echo "============================================================"

ALIN_JOB=$(
  sbatch --parsable \
    --time=06:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_alin.sbatch
)
echo "[submit] alin all N:    job ${ALIN_JOB}  (100 tasks, 6h)"

DNN12_JOB=$(
  sbatch --parsable \
    --time=12:00:00 \
    --export=ALL,RUN_ID="${RUN_ID}" \
    scripts/slurm/phase2_tier2_train_dnn_n12.sbatch
)
echo "[submit] dnn N=1,2:     job ${DNN12_JOB}  (50 tasks, 12h)"

H_VALUES=(0.125 0.25 0.375 0.5 0.75)

for H in "${H_VALUES[@]}"; do
  JOB=$(
    sbatch --parsable \
      --time=14:00:00 \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n3_perH.sbatch
  )
  echo "[submit] dnn N=3 H=${H}: job ${JOB}  (5 tasks, 14h)"
done

for H in "${H_VALUES[@]}"; do
  JOB=$(
    sbatch --parsable \
      --time=24:00:00 \
      --export=ALL,RUN_ID="${RUN_ID}",H="${H}" \
      scripts/slurm/phase2_tier2_train_dnn_n4_perH.sbatch
  )
  echo "[submit] dnn N=4 H=${H}: job ${JOB}  (5 tasks, 24h)"
done

# ==============================================================
# PART 2: Filtration (K=500, K=1000 only — NO K=1500)
# ==============================================================
echo ""
echo "============================================================"
echo " Part 2: Filtration (K=500, K=1000 only)"
echo "============================================================"

# --- K=500: precompute all done (10/10), just need training ---
FILT_RUN_500="${RUN_ID}_filtK500"
FEAT_500="results/phase2/features/${FILT_RUN_500}/tier_T2"
N_500=$(find "$FEAT_500" -name windows_meta.json 2>/dev/null | wc -l)
echo ""
echo "  K=500 features: ${N_500}/10"

if [ "$N_500" -ge 10 ]; then
  # All features exist — submit training directly
  TRN500=$(
    sbatch --parsable \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] K=500 train:   job ${TRN500}  (10 tasks, immediate)"
else
  # Need to fix precompute first, then train
  PRE500=$(
    sbatch --parsable \
      --mem=120G \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500,MAX_PARALLEL_STD=5,MAX_PARALLEL_ORA=2 \
      scripts/slurm/phase2_filtration_precompute.sbatch
  )
  echo "[submit] K=500 pre:     job ${PRE500}  (oracle sequential, 120G)"

  TRN500=$(
    sbatch --parsable \
      --dependency=afterok:${PRE500} \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=500 \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] K=500 train:   job ${TRN500}  (depends on ${PRE500})"
fi

# --- K=1000: 3 oracle precompute missing, need fix ---
FILT_RUN_1000="${RUN_ID}_filtK1000"
FEAT_1000="results/phase2/features/${FILT_RUN_1000}/tier_T2"
N_1000=$(find "$FEAT_1000" -name windows_meta.json 2>/dev/null | wc -l)
echo ""
echo "  K=1000 features: ${N_1000}/10"

if [ "$N_1000" -ge 10 ]; then
  TRN1000=$(
    sbatch --parsable \
      --mem=192G \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000 \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] K=1000 train:  job ${TRN1000}  (10 tasks, 192G, immediate)"
else
  # OOM-safe: oracle sequential (1 at a time), 160G memory
  PRE1000=$(
    sbatch --parsable \
      --mem=160G \
      --time=08:00:00 \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000,MAX_PARALLEL_STD=5,MAX_PARALLEL_ORA=1 \
      scripts/slurm/phase2_filtration_precompute.sbatch
  )
  echo "[submit] K=1000 pre:    job ${PRE1000}  (oracle sequential, 160G, 8h)"

  TRN1000=$(
    sbatch --parsable \
      --mem=192G \
      --dependency=afterok:${PRE1000} \
      --export=ALL,RUN_ID="${RUN_ID}",FILT_K=1000 \
      scripts/slurm/phase2_filtration_train.sbatch
  )
  echo "[submit] K=1000 train:  job ${TRN1000}  (192G, depends on ${PRE1000})"
fi

# ==============================================================
# PART 3: Historical study (upgraded calibration pipeline)
# ==============================================================
echo ""
echo "============================================================"
echo " Part 3: Historical study (bias-corrected calibration)"
echo "============================================================"

HIST_JOB=$(
  sbatch --parsable \
    scripts/slurm/historical_pipeline.sbatch
)
echo "[submit] historical:    job ${HIST_JOB}  (sequential, 32G, 2h)"

echo ""
echo "============================================================"
echo " Summary"
echo "============================================================"
echo "  Main training:  12 jobs (no dependencies, precompute on disk)"
echo "  Filtration:     K=500 + K=1000 (K=1500 dropped)"
echo "  Historical:     1 job (upgraded calibration w/ bias corrections)"
echo "  OOM protection: K=1000 pre 160G oracle-seq, K=1000 train 192G, K=500 pre 120G"
echo "  Epoch config:   1500 (from config + CLI override)"
echo ""
echo "  Monitor:  squeue -u \$USER"
echo "  Status:   bash scripts/slurm/check_tier2_all.sh ${RUN_ID}"
echo "============================================================"
