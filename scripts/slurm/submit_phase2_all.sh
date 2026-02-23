#!/bin/bash
# Submit ALL Phase 2 jobs:
#   1) Precompute features (75 tasks: 3 levels x 5 H x 5 seeds)
#   2) Training L1, L2, L3 (200 tasks each, depend on precompute)
#   3) Riccati HJB benchmark (own precompute + 40 training tasks, independent)
#   4) Robustness checks (own precompute + 24 training tasks, independent)
#
# Usage:
#   bash scripts/slurm/submit_phase2_all.sh
#
# Prerequisites:
#   - Code pushed to HPC workspace
#   - setup_hpc.sh already run (venv, .python_module, .compiler_module exist)
#   - logsigjoin available (Python 3.11)

set -euo pipefail

# --- Configuration ---
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
export RUN_ID
export SPLIT_MODE=${SPLIT_MODE:-index}

echo "=== Phase 2 full submission ==="
echo "RUN_ID: ${RUN_ID}"
echo ""

# --- Step 1: Precompute (75 tasks: 3 levels x 5 H x 5 seeds) ---
echo "[1/6] Submitting precompute..."
PRECOMPUTE_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_precompute_production.sbatch)
echo "  Precompute job: ${PRECOMPUTE_JOB}"

# --- Step 2: Training L1 (200 tasks, depends on precompute) ---
echo "[2/6] Submitting training L1..."
L1_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L1,SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_train_production.sbatch)
echo "  L1 training job: ${L1_JOB}"

# --- Step 3: Training L2 (200 tasks, depends on precompute) ---
echo "[3/6] Submitting training L2..."
L2_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L2,SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_train_production.sbatch)
echo "  L2 training job: ${L2_JOB}"

# --- Step 4: Training L3 (200 tasks, depends on precompute) ---
echo "[4/6] Submitting training L3..."
L3_JOB=$(sbatch --parsable \
  --dependency=afterok:${PRECOMPUTE_JOB} \
  --export=ALL,RUN_ID=${RUN_ID},LEVEL=L3,SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_train_production.sbatch)
echo "  L3 training job: ${L3_JOB}"

# --- Step 5: Riccati HJB benchmark (self-contained: own precompute + training) ---
# H=0.5, L1, eta=0.001, c=0, --hjb-benchmark. Uses separate run_id to avoid conflicts.
echo "[5/6] Submitting Riccati HJB benchmark..."
RICCATI_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_riccati_production.sbatch)
echo "  Riccati benchmark job: ${RICCATI_JOB}"

# --- Step 6: Robustness checks (self-contained: own precompute + training) ---
# low_kappa (kappa0=2.5) and high_sigma (sigma_min=0.40), L1 only.
echo "[6/6] Submitting robustness checks..."
ROBUST_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID=${RUN_ID},SPLIT_MODE=${SPLIT_MODE} \
  scripts/slurm/phase2_robustness_production.sbatch)
echo "  Robustness job: ${ROBUST_JOB}"

echo ""
echo "=== All submitted ==="
echo "Precompute:  ${PRECOMPUTE_JOB}  (~2h)"
echo "L1 training: ${L1_JOB}  (~6h, starts after precompute)"
echo "L2 training: ${L2_JOB}  (~6h, starts after precompute)"
echo "L3 training: ${L3_JOB}  (~6h, starts after precompute)"
echo "Riccati:     ${RICCATI_JOB}  (~4h, independent)"
echo "Robustness:  ${ROBUST_JOB}  (~3h, independent)"
echo ""
echo "Monitor: squeue -u \$USER"
echo "Cancel all: scancel ${PRECOMPUTE_JOB} ${L1_JOB} ${L2_JOB} ${L3_JOB} ${RICCATI_JOB} ${ROBUST_JOB}"
