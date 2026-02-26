#!/bin/bash
#SBATCH --job-name=p2-fix-lk
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/fix_robust_lk_last_2402_%j.out
#SBATCH --error=results/slurm/fix_robust_lk_last_2402_%j.err

# Single missing task: low_kappa H=0.5 seed=1 N=4 arch=adnn
# v2: first attempt (20 threads, 2h) TIMEOUT with 0% CPU — likely thread
# overhead on small model.  Reverted to OMP=1 (matching all other runs)
# with 12h walltime.  Similar N=4 DNN tasks took up to ~8h.

set -euo pipefail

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

echo "[fix-lk-last] single task: low_kappa H=0.5 seed=1 N=4 arch=adnn"
echo "[fix-lk-last] OMP_NUM_THREADS=${OMP_NUM_THREADS}"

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
