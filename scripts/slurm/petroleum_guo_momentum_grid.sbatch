#!/bin/bash
#SBATCH --job-name=pt-gm-grid
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_gm_grid_%j.out
#SBATCH --error=results/slurm/pt_gm_grid_%j.err

# Full grid: Guo threshold × D filter × momentum window.
# Each eval takes ~30s, full grid ~40 min.
#
# Grid:
#   Guo threshold: 0.75, 1.00, 1.25, 1.50 (4 values, all soft mode)
#   D>0 filter: true, false (2 values)
#   Momentum window: 0 (off), 5, 10, 15, 20, 30, 40 (7 values)
#   Total: 4 × 2 × 7 = 56 configs
#
# Also runs:
#   - Momentum-only baselines (no Guo): 6 configs
#   Total: 62 configs
#
# Usage:
#   sbatch scripts/slurm/petroleum_guo_momentum_grid.sbatch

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

OUTPUT_DIR="results/historical/petroleum/eval_guo_momentum_grid"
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
echo " Guo × Momentum full grid"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

COUNT=0
TOTAL=62

# --- 1. Momentum-only baselines (no Guo overlay) ---
echo ""
echo "=== Momentum-only baselines ==="
for MW in 5 10 15 20 30 40; do
    COUNT=$((COUNT + 1))
    TAG="mom_only_${MW}"
    echo "  [${COUNT}/${TOTAL}] ${TAG}"
    python scripts/run_eval_1104.py ${COMMON} \
        --momentum-window ${MW} \
        --momentum-threshold 0.0 \
        --output-tag "${TAG}" 2>&1 | tail -1
done

# --- 2. Full Guo × momentum grid ---
echo ""
echo "=== Guo × Momentum grid (soft mode) ==="
for THRESH in 0.75 1.00 1.25 1.50; do
    for REQ_D in false true; do
        for MW in 0 5 10 15 20 30 40; do
            COUNT=$((COUNT + 1))
            if [ "${MW}" -eq 0 ]; then
                TAG="guo_t${THRESH}_d${REQ_D}_mom_off"
                MOM_ARGS=""
            else
                TAG="guo_t${THRESH}_d${REQ_D}_mom_${MW}"
                MOM_ARGS="--momentum-window ${MW} --momentum-threshold 0.0"
            fi
            echo "  [${COUNT}/${TOTAL}] ${TAG}"
            python scripts/run_eval_1104.py ${COMMON} \
                --overlay segmented_sig \
                --overlay-kwargs threshold ${THRESH} require_d_positive ${REQ_D} \
                    block_mode soft short_window 60 long_window 500 \
                    sizing_when_blocked 0.3 \
                ${MOM_ARGS} \
                --output-tag "${TAG}" 2>&1 | tail -1
        done
    done
done

echo ""
echo "=== Grid complete: ${COUNT} configs ==="
echo ""
N_JSON=$(find "${OUTPUT_DIR}" -name "*.json" | wc -l)
echo "  ${N_JSON} result JSONs in ${OUTPUT_DIR}"

# --- Quick summary: extract W and Sharpe from each ---
echo ""
echo "=== Results summary ==="
echo ""
python3 -c "
import json, os, glob, math

files = sorted(glob.glob('${OUTPUT_DIR}/carryforward_*.json'))
print(f'{'Tag':<45s} {'W(\$)':>12s} {'Sharpe':>8s} {'Win%':>6s}')
print('-' * 75)

best_sr = -999
best_tag = ''

for fn in files:
    tag = os.path.basename(fn).replace('carryforward_overlay_none_','').replace('.json','')
    with open(fn) as f:
        d = json.load(f)
    sig = d.get('aggregate',{}).get('per_strategy',{}).get('signature',{})
    if not sig:
        continue
    w = sig.get('W_final', 0)
    ep = sig.get('episode_W_delta_stats', {})
    m, s, n = ep.get('mean',0), ep.get('std',1), ep.get('n',400)
    sr = m / s * math.sqrt(n / 5.0) if s > 0 else 0
    fp = sig.get('fraction_profitable', 0)
    print(f'{tag:<45s} \${w:>10,.0f} {sr:>8.4f} {fp:>5.1%}')
    if sr > best_sr:
        best_sr = sr
        best_tag = tag
        best_w = w

print()
print(f'BEST: {best_tag}')
print(f'  W=\${best_w:,.0f}  Sharpe={best_sr:.4f}')
print(f'  Baseline: W=\$192,342  Sharpe=0.3966')
"

# --- Tar ---
TAR_NAME="guo_momentum_grid_$(date +%Y%m%d_%H%M%S).tar.gz"
TAR_PATH="results/historical/${TAR_NAME}"
tar czf "${TAR_PATH}" "${OUTPUT_DIR}"
echo ""
echo "  Tarball: ${TAR_PATH} ($(stat -c '%s' "${TAR_PATH}") bytes)"

cat <<EOF

==============================================================================
 DOWNLOAD
==============================================================================

scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/${TAR_PATH} C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/petro_historical_april/guo_sweep/

==============================================================================
EOF

echo "[pt-gm-grid] completed $(date)"
