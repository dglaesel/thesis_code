#!/bin/bash
# Benchmark CPU vs GPU training for the historical policy bank.
#
# Submits 2 jobs for the same (grid_point, seed) configuration:
#   1. CPU job on partition=cpu  (4 CPUs, 24G, 36h)
#   2. GPU job on partition=gpu_h100  (1 GPU, 16 CPUs, 32G, 4h)
#
# Both run adnn N=4 with 2500 epochs (testing longer training).
# Compare results via summary.json elapsed_seconds and test_J.
#
# Usage:
#   bash scripts/slurm/benchmark_cpu_vs_gpu.sh
#   DRY=1 bash scripts/slurm/benchmark_cpu_vs_gpu.sh   # preview only
#
# After both complete:
#   bash scripts/slurm/benchmark_cpu_vs_gpu_check.sh
set -euo pipefail

DRY=${DRY:-0}

# --- Pick test configuration ---
GP_IDX="000"          # grid point index (H=0.58145, medium difficulty)
SEED="0"
GRID_JSON="results/historical/petroleum/param_grid.json"

if [ ! -f "$GRID_JSON" ]; then
  echo "ERROR: $GRID_JSON not found"
  exit 1
fi

H=$(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
print(g['grid_points'][${GP_IDX#0}]['H'])  # strip leading zeros
")

echo "============================================"
echo " CPU vs GPU Benchmark"
echo "============================================"
echo "  Grid point: gp_${GP_IDX}"
echo "  H:          ${H}"
echo "  Seed:       ${SEED}"
echo "  Epochs:     2500  (+ warm restarts → 2560)"
echo "  Arch:       adnn N=4"
echo ""

mkdir -p results/slurm

# --- Write task lists (1 entry each) ---
CPU_TASKLIST="results/slurm/benchmark_cpu_tasklist.txt"
GPU_TASKLIST="results/slurm/benchmark_gpu_tasklist.txt"
echo "${GP_IDX} ${H} ${SEED}" > "$CPU_TASKLIST"
echo "${GP_IDX} ${H} ${SEED}" > "$GPU_TASKLIST"

if [ "$DRY" = "1" ]; then
  echo "[dry-run] Would submit:"
  echo "  CPU: sbatch scripts/slurm/benchmark_cpu.sbatch"
  echo "       TASKLIST=${CPU_TASKLIST}"
  echo "       RUN_ID=benchmark_cpu_gp${GP_IDX}"
  echo ""
  echo "  GPU: sbatch scripts/slurm/benchmark_gpu.sbatch"
  echo "       TASKLIST=${GPU_TASKLIST}"
  echo "       RUN_ID=benchmark_gpu_gp${GP_IDX}"
  echo ""
  echo "  Task: ${GP_IDX} ${H} ${SEED}"
  exit 0
fi

# --- Submit CPU job ---
CPU_JOB=$(sbatch --parsable \
  --export=ALL,TASKLIST="${CPU_TASKLIST}",NUM_EPOCHS=2500,RUN_TAG=benchmark_cpu \
  scripts/slurm/benchmark_cpu.sbatch)
echo "[submit] CPU job: ${CPU_JOB}"

# --- Submit GPU job ---
GPU_JOB=$(sbatch --parsable \
  --export=ALL,TASKLIST="${GPU_TASKLIST}",NUM_EPOCHS=2500,RUN_TAG=benchmark_gpu \
  scripts/slurm/benchmark_gpu.sbatch)
echo "[submit] GPU job: ${GPU_JOB}"

echo ""
echo "  Monitor:"
echo "    squeue -u \$USER | grep -E '${CPU_JOB}|${GPU_JOB}'"
echo ""
echo "  CPU logs: results/slurm/bench_cpu_${CPU_JOB}_0.out"
echo "  GPU logs: results/slurm/bench_gpu_${GPU_JOB}_0.out"
echo ""
echo "  After completion, compare:"
echo "    bash scripts/slurm/benchmark_cpu_vs_gpu_check.sh"
