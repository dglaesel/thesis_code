#!/bin/bash
#SBATCH --job-name=pt-ov-grid
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_ov_grid_%j.out
#SBATCH --error=results/slurm/pt_ov_grid_%j.err

# Full overlay grid sweep: momentum × vol-targeting × historical VaR.
# All combinations of three independent risk overlays,
# plus a data-driven VaR mode (budget = IS 75th-pctile loss).
#
# Grid dimensions:
#   Momentum window:   {off, 2, 3, 4, 5, 10, 20}                        = 7
#   Vol target:        {off, 3000, 5000, 8000, 12000, 15000, 20000}      = 7
#   Hist VaR budget:   {off, 2000, 3000, 5000, 8000, 12000, data_driven} = 7
#   Total:             7 × 7 × 7 = 343 configs
#   Each takes ~30s → ~3h total
#
# Usage:
#   sbatch scripts/slurm/petroleum_overlay_full_grid.sbatch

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
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR="results/historical/petroleum/eval_overlay_full_grid"
mkdir -p "${OUTPUT_DIR}"

COMMON="--asset-class petroleum \
    --pair-name petroleum \
    --data-dir data/historical \
    --results-dir results/historical \
    --config config/historical_bank_qmax.yaml \
    --runs-root results/phase2/runs_qmax \
    --features-root results/phase2/features \
    --N 4 --arch adnn --hidden 64 --seeds 0,1,2 \
    --run-id-prefix petro_qm_gp \
    --feature-id-prefix petro_qm_gp \
    --oos-start 2021-01-01 \
    --output-dir ${OUTPUT_DIR} \
    --modes carryforward"

echo "============================================"
echo " Full overlay grid sweep"
echo " Momentum × VolTarget × HistVaR"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

# Compute data-driven VaR budget from IS episode returns.
# Use the baseline (no overlay) eval to get the IS-period 75th-pctile loss.
echo ""
echo "=== Computing data-driven VaR budget from baseline ==="
DD_VAR=$(python3 -c "
import json, glob, os, numpy as np

# Load baseline carry-forward to get episode returns
base = 'results/historical/petroleum/eval_1404/carryforward_overlay_none.json'
if not os.path.exists(base):
    # Fallback: use the first 50 episodes as pseudo-IS
    print(8000)
else:
    with open(base) as f:
        d = json.load(f)
    eps = d.get('results', [])
    # First 80 episodes (~1 year) as calibration for VaR
    cal_eps = eps[:80]
    deltas = [e.get('signature_W_episode', 0) for e in cal_eps]
    losses = [-d for d in deltas if d < 0]
    if losses:
        p75 = float(np.percentile(losses, 75))
        print(int(round(p75)))
    else:
        print(8000)
")
echo "  Data-driven VaR budget: \$${DD_VAR}"

COUNT=0
TOTAL=343

for MW in 0 2 3 4 5 10 20; do
    for VT in 0 3000 5000 8000 12000 15000 20000; do
        for VB in 0 2000 3000 5000 8000 12000 ${DD_VAR}; do
            COUNT=$((COUNT + 1))

            # Build tag — mark data-driven VaR
            if [ "${VB}" = "${DD_VAR}" ] && [ "${VB}" != "0" ]; then
                TAG="m${MW}_vt${VT}_vrDD"
            else
                TAG="m${MW}_vt${VT}_vr${VB}"
            fi

            # Skip if already exists (idempotent)
            OUT_FILE="${OUTPUT_DIR}/carryforward_overlay_none_${TAG}.json"
            if [ -f "${OUT_FILE}" ]; then
                echo "  [${COUNT}/${TOTAL}] ${TAG} (exists, skipping)"
                continue
            fi

            # Build overlay args
            OVERLAY_ARGS=""
            if [ "${MW}" -gt 0 ]; then
                OVERLAY_ARGS="${OVERLAY_ARGS} --momentum-window ${MW} --momentum-threshold 0.0"
            fi
            if [ "${VT}" -gt 0 ]; then
                OVERLAY_ARGS="${OVERLAY_ARGS} --vol-target ${VT}"
            fi
            if [ "${VB}" -gt 0 ]; then
                OVERLAY_ARGS="${OVERLAY_ARGS} --var-budget ${VB}"
            fi

            echo "  [${COUNT}/${TOTAL}] ${TAG}"
            python scripts/run_eval_1104.py ${COMMON} \
                ${OVERLAY_ARGS} \
                --output-tag "${TAG}" 2>&1 | tail -1
        done
    done
done

echo ""
echo "=== Grid complete: ${COUNT} configs ==="
N_JSON=$(find "${OUTPUT_DIR}" -name "*.json" | wc -l)
echo "  ${N_JSON} result JSONs"

# Summary: extract top 20 by Sharpe
echo ""
echo "=== TOP 20 BY SHARPE ==="
python3 -c "
import json, os, glob, math

files = sorted(glob.glob('${OUTPUT_DIR}/carryforward_*.json'))
results = []
for fn in files:
    tag = os.path.basename(fn).replace('carryforward_overlay_none_','').replace('.json','')
    with open(fn) as f:
        d = json.load(f)
    sig = d.get('aggregate',{}).get('per_strategy',{}).get('signature',{})
    if not sig: continue
    w = sig.get('W_final', 0)
    ep = sig.get('episode_W_delta_stats', {})
    m, s, n = ep.get('mean',0), ep.get('std',1), ep.get('n',400)
    sr = m / s * math.sqrt(n / 5.0) if s > 0 else 0
    fp = sig.get('fraction_profitable', 0)
    dd = sig.get('max_drawdown',{}).get('max_dd', 0)
    results.append((sr, w, fp, dd, tag))

results.sort(reverse=True)
print(f'{\"Tag\":<30s} {\"W(\$)\":>12s} {\"Sharpe\":>8s} {\"Win%\":>6s} {\"MaxDD\":>10s}')
print('-' * 70)
for sr, w, fp, dd, tag in results[:20]:
    print(f'{tag:<30s} \${w:>10,.0f} {sr:>8.4f} {fp:>5.1%} \${dd:>8,.0f}')

print()
print(f'Baseline (no overlay): W=\$192,342  Sharpe=0.3966')
print(f'Total configs: {len(results)}')
"

TAR_NAME="overlay_full_grid_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
echo "  Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/overlay_full_grid/

==============================================================================
EOF

echo "[pt-ov-grid] completed $(date)"
