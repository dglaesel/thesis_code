#!/bin/bash
# Submit split fix jobs for L1 + Riccati multi-scale (run 20260224_123331).
#
# Splits L1 (86 missing) into 5 jobs and Riccati (11 missing) into 3 jobs,
# running on separate nodes in parallel.  Each job uses low parallelism
# (4-5 tasks) to avoid the memory thrashing that killed the original fix.
#
# IMPORTANT: cancel existing L1/Riccati fix jobs first to avoid races:
#   scancel <L1_fix_jobid> <riccati_fix_jobid>
#
# Usage (from thesis-empirical on HPC):
#   bash scripts/slurm/submit_fix_split.sh
#
# All sbatch scripts skip tasks where summary.json already exists,
# so partial progress from earlier runs is preserved.

set -euo pipefail

export RUN_ID=20260224_123331
export FEATURE_RUN_ID=20260224_123331
export WINDOWS=5,20,50
export HIDDEN=64

echo "=== Split fix submission for RUN_ID=${RUN_ID} ==="
echo ""

# ================================================================
# L1:  86 missing tasks  →  5 jobs on 5 separate nodes
# ================================================================

# Job 1: H=0.125,0.25,0.375 — ~12 tasks (small N=3/4 adnn only)
export H_VALUES=0.125,0.25,0.375
export SEED_VALUES=0,1,2,3,4
export MAX_PARALLEL=4
L1_A=$(sbatch --parsable --export=ALL scripts/slurm/fix_L1_split.sbatch)
echo "L1-a (H≤0.375, all seeds):  ${L1_A}  ~12 tasks"

# Job 2: H=0.5, seeds 0-1 — ~10 tasks
export H_VALUES=0.5
export SEED_VALUES=0,1
export MAX_PARALLEL=5
L1_B=$(sbatch --parsable --export=ALL scripts/slurm/fix_L1_split.sbatch)
echo "L1-b (H=0.5,  s=0,1):       ${L1_B}  ~10 tasks"

# Job 3: H=0.5, seeds 2-4 — ~24 tasks
export H_VALUES=0.5
export SEED_VALUES=2,3,4
export MAX_PARALLEL=5
L1_C=$(sbatch --parsable --export=ALL scripts/slurm/fix_L1_split.sbatch)
echo "L1-c (H=0.5,  s=2,3,4):     ${L1_C}  ~24 tasks"

# Job 4: H=0.75, seeds 0-2 — ~24 tasks
export H_VALUES=0.75
export SEED_VALUES=0,1,2
export MAX_PARALLEL=5
L1_D=$(sbatch --parsable --export=ALL scripts/slurm/fix_L1_split.sbatch)
echo "L1-d (H=0.75, s=0,1,2):     ${L1_D}  ~24 tasks"

# Job 5: H=0.75, seeds 3-4 — ~16 tasks
export H_VALUES=0.75
export SEED_VALUES=3,4
export MAX_PARALLEL=5
L1_E=$(sbatch --parsable --export=ALL scripts/slurm/fix_L1_split.sbatch)
echo "L1-e (H=0.75, s=3,4):       ${L1_E}  ~16 tasks"

echo ""

# ================================================================
# Riccati:  11 missing tasks  →  3 jobs on 3 separate nodes
# ================================================================

# Job 6: seeds 0-1 — ~4 tasks (s=0: N=3,4 adnn; s=1: N=4 adnn)
export SEED_VALUES=0,1
export MAX_PARALLEL=4
RIC_A=$(sbatch --parsable --export=ALL scripts/slurm/fix_riccati_split.sbatch)
echo "Ric-a (s=0,1):              ${RIC_A}  ~4 tasks"

# Job 7: seed 2 — ~2 tasks (N=3,4 adnn)
export SEED_VALUES=2
export MAX_PARALLEL=2
RIC_B=$(sbatch --parsable --export=ALL scripts/slurm/fix_riccati_split.sbatch)
echo "Ric-b (s=2):                ${RIC_B}  ~2 tasks"

# Job 8: seed 4 — ~6 tasks (N=1..4 adnn + N=3,4 alin)
export SEED_VALUES=4
export MAX_PARALLEL=4
RIC_C=$(sbatch --parsable --export=ALL scripts/slurm/fix_riccati_split.sbatch)
echo "Ric-c (s=4):                ${RIC_C}  ~6 tasks"

echo ""
echo "=== 8 jobs submitted (5 L1 + 3 Riccati) ==="
echo ""
echo "Expected wall-clock: ~12-20h (longest single job)"
echo "  L1 tasks:  ~4-6h each at 1500 epochs"
echo "  Riccati:   ~8-12h each at 5000 epochs"
echo ""
echo "Monitor:    squeue -u \$USER"
echo "Cancel L1:  scancel ${L1_A} ${L1_B} ${L1_C} ${L1_D} ${L1_E}"
echo "Cancel Ric: scancel ${RIC_A} ${RIC_B} ${RIC_C}"
echo "Cancel all: scancel ${L1_A} ${L1_B} ${L1_C} ${L1_D} ${L1_E} ${RIC_A} ${RIC_B} ${RIC_C}"
echo ""
echo "After completion:"
echo "  bash scripts/slurm/check_missing_ms.sh"
echo "  bash scripts/slurm/tar_ms_results.sh"
