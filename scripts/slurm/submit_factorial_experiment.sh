#!/bin/bash
# Submit the 2x2 factorial experiment to disentangle window vs hidden-size effects.
#
# Experimental design:
#   Existing runs (endpoints of the improvement):
#     23022026 (baseline):    prefix-only, hidden=32
#     24022026 (multi-scale): windows=[5,20,50], hidden=64
#
#   This experiment fills in the two intermediate cells:
#     Config A: windows=[5,20,50], hidden=32  => isolates WINDOW effect
#     Config B: no windows,        hidden=64  => isolates HIDDEN SIZE effect
#
#   Grid per config: 2 levels x 2 H x 1 N x 2 arch x 5 seeds = 40 tasks
#   Total: 80 training tasks (no precompute needed)
#
# NO precompute step: both configs reuse the existing multi-scale
# features from the 24022026 run (FEATURE_RUN_ID=20260224_123331).
#   - Config A loads prefix + windowed pools (--windows 5,20,50)
#   - Config B loads only the prefix pool (no --windows flag)
#
# Usage:
#   bash scripts/slurm/submit_factorial_experiment.sh
#
# Optional overrides:
#   FEATURE_RUN_ID  feature source (default: 20260224_123331)
#   RUN_ID_PREFIX   prefix for output run IDs (default: timestamp)
#   SPLIT_MODE      train/test split mode (default: index)
#
# Prerequisites:
#   - Code pushed to HPC workspace
#   - setup_hpc.sh already run (venv, .python_module, .compiler_module exist)
#   - Multi-scale features exist at results/phase2/features/20260224_123331/

set -euo pipefail

# --- Configuration ---
FEATURE_RUN_ID=${FEATURE_RUN_ID:-20260224_123331}
RUN_ID_PREFIX=${RUN_ID_PREFIX:-$(date +%Y%m%d_%H%M%S)}
SPLIT_MODE=${SPLIT_MODE:-index}

# Output run IDs with descriptive suffixes
RUN_ID_A="${RUN_ID_PREFIX}_factorial_A"
RUN_ID_B="${RUN_ID_PREFIX}_factorial_B"

echo "=== 2x2 Factorial Experiment: Window vs Hidden Size ==="
echo ""
echo "Feature source:   ${FEATURE_RUN_ID}"
echo "Config A run ID:  ${RUN_ID_A}  (windows=[5,20,50], hidden=32)"
echo "Config B run ID:  ${RUN_ID_B}  (no windows, hidden=64)"
echo "Split mode:       ${SPLIT_MODE}"
echo ""
echo "Design matrix:"
echo "  +-------------------+------------+------------+"
echo "  |                   | hidden=32  | hidden=64  |"
echo "  +-------------------+------------+------------+"
echo "  | prefix-only       | 23022026   | Config B   |"
echo "  | windows=[5,20,50] | Config A   | 24022026   |"
echo "  +-------------------+------------+------------+"
echo ""
echo "Grid: 2 levels (L1,L2) x 2 H (0.125,0.25) x N=2 x 2 arch x 5 seeds = 40 tasks/config"
echo ""

mkdir -p results/slurm

# --- Config A: windows + hidden=32 (isolates window effect) ---
echo "[1/2] Submitting Config A (windows=[5,20,50], hidden=32)..."
# FIX: Set WINDOWS via env prefix, not --export.  sbatch's --export uses commas
# as the key=value delimiter, so WINDOWS="5,20,50" was silently truncated to
# WINDOWS="5" (the ",20,50" part was parsed as separate malformed exports).
FACT_A_JOB=$(WINDOWS="5,20,50" sbatch --parsable \
  --export=ALL,RUN_ID="${RUN_ID_A}",FEATURE_RUN_ID="${FEATURE_RUN_ID}",SPLIT_MODE="${SPLIT_MODE}",HIDDEN="32",MAX_PARALLEL="8" \
  scripts/slurm/factorial_config_a.sbatch)
echo "  Config A job: ${FACT_A_JOB}"

# --- Config B: no windows + hidden=64 (isolates hidden size effect) ---
echo "[2/2] Submitting Config B (no windows, hidden=64)..."
FACT_B_JOB=$(sbatch --parsable \
  --export=ALL,RUN_ID="${RUN_ID_B}",FEATURE_RUN_ID="${FEATURE_RUN_ID}",SPLIT_MODE="${SPLIT_MODE}",HIDDEN="64",MAX_PARALLEL="8" \
  scripts/slurm/factorial_config_b.sbatch)
echo "  Config B job: ${FACT_B_JOB}"

echo ""
echo "=== Both factorial jobs submitted (independent, no dependency) ==="
echo "Config A: ${FACT_A_JOB}  (~10h, 40 tasks @ 8 concurrent)"
echo "Config B: ${FACT_B_JOB}  (~8h, 40 tasks @ 8 concurrent)"
echo ""
echo "After completion, compare all four cells:"
echo "  23022026 baseline:      results/phase2/runs/20260223_185848/"
echo "  Config A (this run):    results/phase2/runs/${RUN_ID_A}/"
echo "  Config B (this run):    results/phase2/runs/${RUN_ID_B}/"
echo "  24022026 multi-scale:   results/phase2/runs/20260224_123331/"
echo ""
echo "Monitor: squeue -u \$USER"
echo "Cancel:  scancel ${FACT_A_JOB} ${FACT_B_JOB}"
