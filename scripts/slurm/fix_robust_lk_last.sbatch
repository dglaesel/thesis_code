#!/bin/bash
#SBATCH --job-name=p2-fix-lk
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/fix_robust_lk_last_%j.out
#SBATCH --error=results/slurm/fix_robust_lk_last_%j.err

# Single missing task: low_kappa H=0.5 seed=1 N=4 arch=adnn
# Unlike the multi-task scripts that pin OMP_NUM_THREADS=1,
# here we let PyTorch use all 20 cores for a single process.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

export OMP_NUM_THREADS=20
export MKL_NUM_THREADS=20
export OPENBLAS_NUM_THREADS=20
export NUMEXPR_NUM_THREADS=20

echo "[fix-lk-last] single task: low_kappa H=0.5 seed=1 N=4 arch=adnn"
echo "[fix-lk-last] using ${OMP_NUM_THREADS} threads"

python scripts/phase2_train.py \
  --config "config/robustness_low_kappa.yaml" \
  --level L1 \
  --H 0.5 \
  --seed 1 \
  --N 4 \
  --arch adnn \
  --integrator exact \
  --split-mode index \
  --run-id "20260224_123331_robust_low_kappa" \
  --windows "5,20,50" \
  --hidden 64 \
  --feature-run-id "20260224_123331_robust_low_kappa" \
  --device cpu \
  --force

echo "[fix-lk-last] done"
