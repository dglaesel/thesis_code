#!/bin/bash
#SBATCH --job-name=eqm-setup
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm/eqm_setup_%j.out
#SBATCH --error=results/slurm/eqm_setup_%j.err

# Equities Q-MAX setup: generate per-grid-point configs and task list.
# Runs fast (single task, ~1 min). Array job reads from these outputs.

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

CONFIG_DIR="config/equities_qmax_configs"
GRID_JSON="results/equities/V_MA/15min/param_grid.json"
TASKLIST="config/equities_qmax_precompute_tasklist.txt"

mkdir -p results/slurm "${CONFIG_DIR}"

if [ ! -f "${GRID_JSON}" ]; then
    echo "ERROR: ${GRID_JSON} not found."
    exit 1
fi

# Generate 50 per-grid-point configs
echo "[setup] Generating per-grid-point configs..."
python scripts/historical_bank_generate_configs.py \
    --grid "${GRID_JSON}" \
    --base-config config/historical_bank_equities_qmax.yaml \
    --out-dir "${CONFIG_DIR}"

N_CONFIGS=$(ls "${CONFIG_DIR}"/gp_*.yaml 2>/dev/null | wc -l)
echo "[check] Generated ${N_CONFIGS} config files"
if [ "${N_CONFIGS}" -lt 50 ]; then
    echo "ERROR: Expected 50 configs but found ${N_CONFIGS}"
    exit 1
fi

# Write precompute tasklist: IDX H SEED (150 lines, 50 grid x 3 seeds)
python3 <<PYEOF > "${TASKLIST}"
import json
grid = json.load(open("${GRID_JSON}"))
for gp in grid["grid_points"]:
    idx = gp["idx"]
    H = gp["H"]
    for seed in (0, 1, 2):
        print(f"{idx:03d} {H:.6f} {seed}")
PYEOF

N_TASKS=$(wc -l < "${TASKLIST}")
echo "[check] Wrote ${N_TASKS} tasks to ${TASKLIST}"

# Verify iisignature available
python3 -c "
import iisignature
if not hasattr(iisignature, 'logsigjoin'):
    import sys
    print('ERROR: iisignature.logsigjoin not available')
    sys.exit(1)
print('[check] iisignature.logsigjoin available')
"

echo "[setup] done. Ready for array precompute."
