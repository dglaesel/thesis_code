#!/bin/bash
#SBATCH --job-name=t2-trn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=18:00:00
#SBATCH --output=results/slurm/tier2_train_%j.out
#SBATCH --error=results/slurm/tier2_train_%j.err

# Generic Tier 2 training — single (ARCH, N, H), 5 seeds, all concurrent.
#
# Resource defaults above are conservative — override via sbatch:
#   sbatch --time=06:00:00 --mem=16G --job-name=t2-a1 \
#     --export=ALL,RUN_ID=...,ARCH=alin,N=1,H=0.5 \
#     scripts/slurm/phase2_tier2_train_perH.sbatch
#
# Resource guide (5 concurrent tasks):
#   alin  N=*:  6 CPUs,  16G,  6h
#   adnn  N=1:  6 CPUs,  24G, 16h
#   adnn  N=2:  6 CPUs,  32G, 16h
#   adnn  N=3:  6 CPUs,  40G, 24h
#   adnn  N=4:  6 CPUs,  50G, 24h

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

# --- Parameters (all from environment) ---
CONFIG_PATH=${CONFIG_PATH:-config/default.yaml}
RUN_ID=${RUN_ID:?ERROR: set RUN_ID}
ARCH=${ARCH:?ERROR: set ARCH (alin or adnn)}
N=${N:?ERROR: set N (1, 2, 3, or 4)}
H=${H:?ERROR: set H}
SPLIT_MODE=${SPLIT_MODE:-index}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}
FEATURE_RUN_ID=${FEATURE_RUN_ID:-${RUN_ID}}

mkdir -p results/slurm

SEED_LIST=(0 1 2 3 4)
FAIL=0

echo "============================================"
echo " t2-${ARCH}-n${N} H=${H}"
echo "============================================"
echo "  RUN_ID:  ${RUN_ID}"
echo "  CPUs:    ${SLURM_CPUS_PER_TASK:-?}"
echo "  Memory:  ${SLURM_MEM_PER_NODE:-?}M"
echo "  Seeds:   ${SEED_LIST[*]}"
echo "  Started: $(date)"
echo ""

for SEED in "${SEED_LIST[@]}"; do
  (
    echo "[t2-${ARCH}-n${N}] H=${H} seed=${SEED} start $(date +%H:%M:%S)"
    python scripts/phase2_train.py \
      --config "${CONFIG_PATH}" \
      --level L1 \
      --H "${H}" \
      --seed "${SEED}" \
      --N "${N}" \
      --arch "${ARCH}" \
      --integrator exact \
      --split-mode "${SPLIT_MODE}" \
      --run-id "${RUN_ID}" \
      --tier T2 \
      --windows "${WINDOWS}" \
      --hidden "${HIDDEN}" \
      --feature-run-id "${FEATURE_RUN_ID}" \
      --device "cpu" \
      --force \
      --num-epochs 1500
    echo "[t2-${ARCH}-n${N}] H=${H} seed=${SEED} done $(date +%H:%M:%S)"
  ) &
done

wait || FAIL=$((FAIL + 1))

echo ""
echo "[t2-${ARCH}-n${N}] H=${H} finished $(date), failures=${FAIL}"
if (( FAIL > 0 )); then
  exit 1
fi
