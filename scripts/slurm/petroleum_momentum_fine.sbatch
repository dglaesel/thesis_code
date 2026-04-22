#!/bin/bash
#SBATCH --job-name=pt-mom-fine
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=uc3n001,uc3n008,uc3n016,uc3n019,uc3n022,uc3n048,uc3n062
#SBATCH --output=results/slurm/pt_mom_fine_%j.out
#SBATCH --error=results/slurm/pt_mom_fine_%j.err

# Fine-grained momentum sweep: windows 2,3,4 (filling the gap below 5).
#
# Usage:
#   sbatch scripts/slurm/petroleum_momentum_fine.sbatch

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
echo " Momentum fine sweep: windows 2,3,4"
echo " node=$(hostname)  started=$(date)"
echo "============================================"

for MW in 2 3 4; do
    TAG="mom_only_${MW}"
    echo "  [${MW}] ${TAG}"
    python scripts/run_eval_1104.py ${COMMON} \
        --momentum-window ${MW} \
        --momentum-threshold 0.0 \
        --output-tag "${TAG}" 2>&1 | tail -1
done

# Also best Guo + mom 2,3,4
for MW in 2 3 4; do
    TAG="guo_t1.00_dtrue_mom_${MW}"
    echo "  [${MW}+guo] ${TAG}"
    python scripts/run_eval_1104.py ${COMMON} \
        --overlay segmented_sig \
        --overlay-kwargs threshold 1.00 require_d_positive true \
            block_mode soft short_window 60 long_window 500 \
            sizing_when_blocked 0.3 \
        --momentum-window ${MW} \
        --momentum-threshold 0.0 \
        --output-tag "${TAG}" 2>&1 | tail -1
done

echo ""
echo "=== Results ==="
python3 -c "
import json, os, glob, math

files = sorted(glob.glob('${OUTPUT_DIR}/carryforward_*mom_only_[234].json') +
               glob.glob('${OUTPUT_DIR}/carryforward_*mom_only_5.json') +
               glob.glob('${OUTPUT_DIR}/carryforward_*dtrue_mom_[234].json') +
               glob.glob('${OUTPUT_DIR}/carryforward_*dtrue_mom_5.json'))

print(f'{\"Tag\":<40s} {\"W(\$)\":>12s} {\"Sharpe\":>8s} {\"Win%\":>6s}')
print('-' * 70)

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
    print(f'{tag:<40s} \${w:>10,.0f} {sr:>8.4f} {fp:>5.1%}')
"

echo "[pt-mom-fine] done $(date)"
