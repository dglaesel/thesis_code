#!/bin/bash
#SBATCH --job-name=p2-fact-A
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=results/slurm/factorial_A_%j.out
#SBATCH --error=results/slurm/factorial_A_%j.err

# Factorial experiment Config A: windows=[5,20,50], hidden=32
# Isolates the WINDOW effect (multi-scale input, small network).
#
# Design:
#   Levels:  L1, L2   (skip L3 since L2 ~ L3 established)
#   H:       0.125, 0.25
#   N:       2         (biggest jump from N=1; N=3/4 saturate)
#   Arch:    alin, adnn (A_lin is control — no hidden layer)
#   Seeds:   0-4       (matches existing runs for direct comparison)
#
# Total tasks: 2 levels x 2 H x 1 N x 2 arch x 5 seeds = 40
#
# Resource sizing:
#   h=32 + multi-scale input ~ 1-1.5 hours per task, ~4-6 GB each
#   8 concurrent => 5 batches x 1.5h = ~7.5h => 10h walltime
#
# NO precompute needed: reuses existing multi-scale features from 24022026
# (FEATURE_RUN_ID=20260224_123331) which already contains prefix + windowed pools.

set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID before submitting}
SPLIT_MODE=${SPLIT_MODE:-index}
MAX_PARALLEL=${MAX_PARALLEL:-8}

# Config A specifics: multi-scale windows, small hidden
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-32}
FEATURE_RUN_ID=${FEATURE_RUN_ID:?ERROR: set FEATURE_RUN_ID (e.g. 20260224_123331)}

# Factorial design: restricted grid
H_LIST=(0.125 0.25)
N_LIST=(2)
SEED_LIST=(0 1 2 3 4)
ARCH_LIST=(alin adnn)
LEVEL_LIST=(L1 L2)

declare -A INTEGRATOR_MAP=( [L1]=exact [L2]=milstein )

mkdir -p results/slurm

RUNNING=0
FAIL=0
TOTAL=0

echo "=== Factorial Config A: windows=${WINDOWS}, hidden=${HIDDEN} ==="
echo "RUN_ID:         ${RUN_ID}"
echo "FEATURE_RUN_ID: ${FEATURE_RUN_ID}"
echo "Levels:         ${LEVEL_LIST[*]}"
echo "H values:       ${H_LIST[*]}"
echo "N values:       ${N_LIST[*]}"
echo "Architectures:  ${ARCH_LIST[*]}"
echo "Seeds:          ${SEED_LIST[*]}"
echo "MAX_PARALLEL:   ${MAX_PARALLEL}"
echo ""

for LEVEL in "${LEVEL_LIST[@]}"; do
  INTEGRATOR=${INTEGRATOR_MAP[$LEVEL]}
  for H in "${H_LIST[@]}"; do
    for SEED in "${SEED_LIST[@]}"; do
      for N in "${N_LIST[@]}"; do
        for ARCH in "${ARCH_LIST[@]}"; do
          (
            echo "[fact-A] level=${LEVEL} H=${H} seed=${SEED} N=${N} arch=${ARCH} windows=${WINDOWS} hidden=${HIDDEN}"
            python scripts/phase2_train.py \
              --config "${CONFIG_PATH}" \
              --level "${LEVEL}" \
              --H "${H}" \
              --seed "${SEED}" \
              --N "${N}" \
              --arch "${ARCH}" \
              --integrator "${INTEGRATOR}" \
              --split-mode "${SPLIT_MODE}" \
              --run-id "${RUN_ID}" \
              --windows "${WINDOWS}" \
              --hidden "${HIDDEN}" \
              --feature-run-id "${FEATURE_RUN_ID}" \
              --device "cpu" \
              --force
          ) &

          RUNNING=$(( RUNNING + 1 ))
          TOTAL=$(( TOTAL + 1 ))
          if (( RUNNING >= MAX_PARALLEL )); then
            wait -n || FAIL=$(( FAIL + 1 ))
            RUNNING=$(( RUNNING - 1 ))
          fi
        done
      done
    done
  done
done

wait || FAIL=$(( FAIL + 1 ))

echo ""
echo "[fact-A] completed ${TOTAL} tasks, ${FAIL} failed"
if (( FAIL > 0 )); then
  exit 1
fi
