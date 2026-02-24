#!/bin/bash
# Submit ALL Phase 2 multi-scale jobs in ONE command:
#   1) Precompute ms features (75 tasks: 3 levels x 5 H x 5 seeds, with --windows)
#   2) Training L1/L2/L3 ms (200 tasks each, depend on precompute)
#   3) Riccati ms HJB benchmark (own precompute + 40 training tasks, independent)
#   4) Robustness ms checks (own precompute + 24 training tasks, independent)
#
# Usage:
#   bash scripts/slurm/submit_phase2_multiscale_all.sh
#
# Prerequisites:
#   - Code pushed to HPC workspace
#   - setup_hpc.sh already run (venv, .python_module, .compiler_module exist)
#   - logsigjoin available (Python 3.11)

set -euo pipefail

# --- Configuration ---
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
export RUN_ID
export FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}
export SPLIT_MODE=${SPLIT_MODE:-index}
export WINDOWS=${WINDOWS:-5,20,50}
export HIDDEN=${HIDDEN:-64}

echo "=== Phase 2 multi-scale full submission ==="
echo "RUN_ID:         ${RUN_ID}"
echo "FEATURE_RUN_ID: ${FEATURE_RUN_ID}"
echo "WINDOWS:        ${WINDOWS}"
echo "HIDDEN:         ${HIDDEN}"
echo ""

# --- Step 1: Precompute ms (75 tasks: 3 levels x 5 H x 5 seeds) ---
echo "[1/6] Submitting multi-scale precompute..."
PRECOMPUTE_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS} \
  scripts/slurm/phase2_precompute_ms.sbatch)
echo "  Precompute ms job: ${PRECOMPUTE_JOB}"

# --- Step 2: Training L1 ms (200 tasks, depends on precompute) ---
echo "[2/6] Submitting multi-scale training L1..."
L1_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L1,SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS},HIDDEN=${HIDDEN},FEATURE_RUN_ID=${FEATURE_RUN_ID} \
  scripts/slurm/phase2_train_ms.sbatch)
echo "  L1 training ms job: ${L1_JOB}"

# --- Step 3: Training L2 ms (200 tasks, depends on precompute) ---
echo "[3/6] Submitting multi-scale training L2..."
L2_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L2,SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS},HIDDEN=${HIDDEN},FEATURE_RUN_ID=${FEATURE_RUN_ID} \
  scripts/slurm/phase2_train_ms.sbatch)
echo "  L2 training ms job: ${L2_JOB}"

# --- Step 4: Training L3 ms (200 tasks, depends on precompute) ---
echo "[4/6] Submitting multi-scale training L3..."
L3_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L3,SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS},HIDDEN=${HIDDEN},FEATURE_RUN_ID=${FEATURE_RUN_ID} \
  scripts/slurm/phase2_train_ms.sbatch)
echo "  L3 training ms job: ${L3_JOB}"

# --- Step 5: Riccati ms HJB benchmark (self-contained: own precompute + training) ---
# H=0.5, L1, eta=0.1, c=0, --hjb-benchmark, 5000 epochs. Uses separate run_id.
echo "[5/6] Submitting multi-scale Riccati HJB benchmark..."
RICCATI_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS},HIDDEN=${HIDDEN} \
  scripts/slurm/phase2_riccati_ms.sbatch)
echo "  Riccati ms benchmark job: ${RICCATI_JOB}"

# --- Step 6: Robustness ms checks (self-contained: own precompute + training) ---
# low_kappa (kappa0=2.5) and high_sigma (sigma_min=0.40), L1 only.
echo "[6/6] Submitting multi-scale robustness checks..."
ROBUST_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},FEATURE_RUN_ID=${FEATURE_RUN_ID},SPLIT_MODE=${SPLIT_MODE},WINDOWS=${WINDOWS},HIDDEN=${HIDDEN} \
  scripts/slurm/phase2_robustness_ms.sbatch)
echo "  Robustness ms job: ${ROBUST_JOB}"

echo ""
echo "=== All multi-scale jobs submitted ==="
echo "Precompute ms:  ${PRECOMPUTE_JOB}  (~5h)"
echo "L1 training ms: ${L1_JOB}  (~18h, starts after precompute)"
echo "L2 training ms: ${L2_JOB}  (~18h, starts after precompute)"
echo "L3 training ms: ${L3_JOB}  (~18h, starts after precompute)"
echo "Riccati ms:     ${RICCATI_JOB}  (~20h, independent)"
echo "Robustness ms:  ${ROBUST_JOB}  (~10h, independent)"
echo ""
echo "Monitor: squeue -u \$USER"
echo "Cancel all: scancel ${PRECOMPUTE_JOB} ${L1_JOB} ${L2_JOB} ${L3_JOB} ${RICCATI_JOB} ${ROBUST_JOB}"
