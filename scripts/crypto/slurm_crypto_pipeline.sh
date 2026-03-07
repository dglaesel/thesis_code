#!/bin/bash
# SLURM script for the crypto pipeline on bwUniCluster 3.0
# Submit from workspace root: sbatch scripts/crypto/slurm_crypto_pipeline.sh
#
# Pipeline stages:
#   1. Download data (serial)
#   2. Prepare data (serial)
#   3. Calibrate (serial, ~20 min)
#   4. Cointegration (serial, ~5 min)
#   5. Backtest (serial, ~30 min)
#   6. Regime detection (serial, ~5 min)
#
# After this completes, run:
#   sbatch --array=0-N scripts/crypto/slurm_crypto_precompute.sh
# Then:
#   sbatch --array=0-N scripts/crypto/slurm_crypto_walkforward.sh

#SBATCH --job-name=crypto_pipeline
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/crypto_pipeline_%j.out
#SBATCH --error=logs/crypto_pipeline_%j.err

set -euo pipefail

# Load Python module
if [ -f .python_module ]; then
    module load "$(cat .python_module)"
else
    module load devel/python/3.11 2>/dev/null || module load devel/python/3.12
fi

# Activate venv
source venv/bin/activate

# Verify iisignature logsigjoin
python -c "import iisignature; assert hasattr(iisignature, 'logsigjoin'), 'logsigjoin missing'; print('logsigjoin OK')"

mkdir -p logs results/crypto/SOL_ETH

echo "=== Stage 1: Download data ==="
python scripts/crypto/crypto_download_data.py --config config/crypto.yaml

echo "=== Stage 2: Prepare data ==="
python scripts/crypto/crypto_prepare_data.py --config config/crypto.yaml

echo "=== Stage 3: Calibrate ==="
python scripts/crypto/crypto_calibrate.py --config config/crypto.yaml

echo "=== Stage 4: Cointegration ==="
python scripts/crypto/crypto_cointegration.py --config config/crypto.yaml

echo "=== Stage 5: Backtest ==="
python scripts/crypto/crypto_backtest.py --config config/crypto.yaml

echo "=== Stage 6: Regime detection ==="
python scripts/crypto/crypto_regime_detector.py --config config/crypto.yaml

echo "=== Pipeline complete ==="
echo "Next steps:"
echo "  1. sbatch --array=0-N scripts/crypto/slurm_crypto_precompute.sh"
echo "  2. sbatch --array=0-N scripts/crypto/slurm_crypto_walkforward.sh"
echo "  (Check number of windows in regime output to set N)"
