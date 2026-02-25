#!/bin/bash
# Submit fix jobs for the 20260224_123331 multi-scale run.
# NOTE: Robustness fix already running (job 3285637, 11 tasks).
#       Only 2 robust tasks may remain after that (lk H=0.5 s=1 N=4, hs H=0.5 s=1 N=4).
#       Factorial A/B already submitted (jobs 3286625, 3286626).
#
# Run from thesis-empirical directory:
#   bash scripts/slurm/submit_fix_ms.sh

set -euo pipefail

export RUN_ID=20260224_123331
export FEATURE_RUN_ID=20260224_123331
export WINDOWS=5,20,50
export HIDDEN=64

echo "=== Submitting fix jobs for RUN_ID=${RUN_ID} ==="
echo ""
echo "Resource rationale (from SLURM feedback of timed-out jobs):"
echo "  L3 used 81.86/96 GB (85%) -> bumped to 128 GB"
echo "  Slowest 1500-epoch DNN task: 15855s (4.4h)"
echo "  Slowest 5000-epoch riccati task: 38730s (10.8h)"
echo "  All original 24h jobs TIMEOUT -> using 48h/60h"
echo ""
echo "NOT submitting: robustness (already running as job 3285637)"
echo "NOT submitting: factorial A/B (COMPLETED as 3286625/3286626, 40/40 each)"
echo ""

# Main training (3 levels)
export LEVEL=L1
JOB_L1=$(sbatch --parsable scripts/slurm/fix_train_ms.sbatch)
echo "L1 fix: ${JOB_L1}  (89 missing, 128GB, 48h)"

export LEVEL=L2
JOB_L2=$(sbatch --parsable scripts/slurm/fix_train_ms.sbatch)
echo "L2 fix: ${JOB_L2}  (49 missing, 128GB, 48h)"

export LEVEL=L3
JOB_L3=$(sbatch --parsable scripts/slurm/fix_train_ms.sbatch)
echo "L3 fix: ${JOB_L3}  (75 missing, 128GB, 48h)"

# Riccati (5000-epoch tasks are very slow)
JOB_RIC=$(sbatch --parsable scripts/slurm/fix_riccati_ms.sbatch)
echo "Riccati fix: ${JOB_RIC}  (15 missing, 128GB, 60h)"

echo ""
echo "=== 4 fix jobs submitted ==="
echo "Monitor: squeue -u \$USER"
echo "Cancel all: scancel ${JOB_L1} ${JOB_L2} ${JOB_L3} ${JOB_RIC}"
echo ""
echo "After ALL jobs complete (including robust 3285637):"
echo "  bash scripts/slurm/check_missing_ms.sh"
echo "  # If 2 robust tasks still missing:"
echo "  RUN_ID=20260224_123331 sbatch scripts/slurm/fix_robust_ms.sbatch"
echo "  # Then tar:"
echo "  bash scripts/slurm/tar_ms_results.sh"
