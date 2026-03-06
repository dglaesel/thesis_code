#!/bin/bash
#SBATCH --job-name=bench-gpu
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-0
#SBATCH --output=results/slurm/bench_gpu_%A_%a.out
#SBATCH --error=results/slurm/bench_gpu_%A_%a.err

# GPU benchmark for policy bank training.
# Uses H100 GPU with CUDA-enabled PyTorch.
#
# NOTE: The existing venv has CPU-only PyTorch.
# This script installs CUDA-enabled torch into the venv on first run.
# The cu124 wheel is compatible with CUDA 12.8 on bwUniCluster 3.0.
set -euo pipefail

# --- HPC environment ---
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
module load devel/cuda/12.8
source venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- Ensure CUDA-enabled PyTorch ---
CUDA_OK=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")
if [ "$CUDA_OK" != "True" ]; then
  echo "[benchmark_gpu] torch.cuda not available, installing CUDA-enabled PyTorch..."
  echo "[benchmark_gpu] This is a one-time operation (~2 min)."
  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124
  CUDA_OK=$(python -c "import torch; print(torch.cuda.is_available())")
  if [ "$CUDA_OK" != "True" ]; then
    echo "ERROR: CUDA still not available after reinstall"
    nvidia-smi || echo "nvidia-smi not found"
    exit 1
  fi
  echo "[benchmark_gpu] CUDA-enabled PyTorch installed successfully."
fi

# --- Configuration ---
CONFIG_DIR=${CONFIG_DIR:-config/historical_bank_configs}
TASKLIST=${TASKLIST:?ERROR: set TASKLIST}
NUM_EPOCHS=${NUM_EPOCHS:-2500}
RUN_TAG=${RUN_TAG:-benchmark_gpu}
WINDOWS=${WINDOWS:-5,20,50}
HIDDEN=${HIDDEN:-64}

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKLIST}")
IDX=$(echo "$LINE" | awk '{print $1}')
H=$(echo "$LINE" | awk '{print $2}')
SEED=$(echo "$LINE" | awk '{print $3}')

CONFIG_PATH="${CONFIG_DIR}/gp_${IDX}.yaml"

echo "============================================"
echo " BENCHMARK GPU"
echo " gp_${IDX}  H=${H}  seed=${SEED}"
echo " epochs=${NUM_EPOCHS}  device=cuda"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

python -c "
import torch
print(f'torch {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

START_TS=$(date +%s)

python scripts/phase2_train.py \
  --config "${CONFIG_PATH}" \
  --tier T2 \
  --level L1 \
  --integrator exact \
  --H "${H}" \
  --seed "${SEED}" \
  --N 4 \
  --arch adnn \
  --windows "${WINDOWS}" \
  --hidden "${HIDDEN}" \
  --num-epochs "${NUM_EPOCHS}" \
  --run-id "${RUN_TAG}_gp${IDX}" \
  --device cuda \
  --preload \
  --force

END_TS=$(date +%s)
WALL=$((END_TS - START_TS))
echo ""
echo "============================================"
echo " BENCHMARK GPU RESULT"
echo " gp_${IDX}  H=${H}  seed=${SEED}"
echo " wall_seconds=${WALL}"
echo " wall_hours=$(python3 -c "print(f'{${WALL}/3600:.2f}')")"
echo " finished=$(date)"
echo "============================================"
