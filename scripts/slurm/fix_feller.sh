#!/bin/bash
# Fix Feller violations: cancel old precompute, resubmit with the
# clamped xi fix (now in phase2_core.py).
# Usage: bash scripts/slurm/fix_feller.sh

set -euo pipefail
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "Cancelling old failing precompute (3919128)..."
scancel 3919128 2>/dev/null || true

echo "Resubmitting petro precompute for gp_014, gp_028, gp_029 (with Feller clamp)..."
sbatch --array=14,28,29 --exclude=uc3n001,uc3n048,uc3n062 \
    scripts/slurm/petroleum_qmax_precompute_array.sbatch

echo "Done. After precompute finishes, run:"
echo "  bash scripts/slurm/fix_petro_missing.sh"
