#!/bin/bash
#SBATCH --job-name=crypto-pre
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/crypto_pre_%j.out
#SBATCH --error=results/slurm/crypto_pre_%j.err

# Crypto SOL/ETH — precompute log-signature features.
# Uses crypto_precompute.py adapted for crypto bar structure.
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/crypto_precompute.sbatch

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

CONFIG="config/crypto.yaml"
MAX_PARALLEL=8

echo "============================================"
echo " Crypto SOL/ETH — Precompute"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm

python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    print('ERROR: iisignature.logsigjoin not available')
    import sys; sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

T_START=$(date +%s)

python scripts/crypto/crypto_precompute.py --config "${CONFIG}"

T_END=$(date +%s)
echo ""
echo "============================================"
echo " Crypto Precompute Complete"
echo "============================================"
echo "  Time:     $(( T_END - T_START ))s"
echo "  Finished: $(date)"
