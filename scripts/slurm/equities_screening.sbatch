#!/bin/bash
#SBATCH --job-name=eq-screen
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/eq_screen_%j.out
#SBATCH --error=results/slurm/eq_screen_%j.err

# Equities screening: full battery on all 7 pairs + transaction costs + PDF report.
# Runs locally-designed screening scripts on HPC (much faster than laptop).
#
# Prerequisites:
#   - Yahoo daily CSVs uploaded to data/equities/{pair_name}/daily.csv
#   - scripts/ and config/ uploaded
#
# Usage:
#   sbatch scripts/slurm/equities_screening.sbatch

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
export PYTHONUNBUFFERED=1

echo "============================================"
echo " Equities Screening Pipeline"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm results/equities

# --- Step 1: Transaction cost analysis ---
echo ""
echo "========== Step 1/3: Transaction Costs =========="
T1_START=$(date +%s)
python scripts/equities_transaction_costs.py --out-dir results/equities
T1_END=$(date +%s)
echo "[step1] done in $((T1_END - T1_START))s"

# --- Step 2: Full screening battery (all 7 pairs) ---
echo ""
echo "========== Step 2/3: Screening Battery =========="
T2_START=$(date +%s)
python scripts/equities_screening.py
T2_END=$(date +%s)
echo "[step2] done in $((T2_END - T2_START))s"

# --- Step 3: PDF report ---
echo ""
echo "========== Step 3/3: Screening Report =========="
T3_START=$(date +%s)
python scripts/equities_screening_report.py
T3_END=$(date +%s)
echo "[step3] done in $((T3_END - T3_START))s"

# --- Auto-tar ---
OUT="results/equities/equities_screening_results.tar.gz"
FILES=()

for f in results/equities/*/screening_results.json; do
    [ -f "$f" ] && FILES+=("$f")
done

[ -f "results/equities/transaction_cost_analysis.json" ] && \
    FILES+=("results/equities/transaction_cost_analysis.json")
[ -f "results/equities/screening_report.pdf" ] && \
    FILES+=("results/equities/screening_report.pdf")
[ -f "results/equities/screening_report.md" ] && \
    FILES+=("results/equities/screening_report.md")
[ -f "results/equities/screening_summary.json" ] && \
    FILES+=("results/equities/screening_summary.json")

if [ ${#FILES[@]} -gt 0 ]; then
    tar czf "${OUT}" "${FILES[@]}"
    echo ""
    ls -lh "${OUT}"
    echo ""
    echo "Download with:"
    echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

# --- Decision Summary ---
echo ""
echo "========== DECISION SUMMARY =========="

python3 -c "
import json, os, glob
import numpy as np

pairs = sorted([os.path.basename(d) for d in glob.glob('results/equities/*/screening_results.json')])
pairs = [p.replace('/screening_results.json','').replace('\\\\screening_results.json','') for p in pairs]
pair_dirs = sorted(glob.glob('results/equities/*/screening_results.json'))

# Header
print()
print('='*80)
print('EQUITY SCREENING RANKING')
print('='*80)
hdr = f'{\"Pair\":12s} {\"H(rec)\":>7s} {\"HL(d)\":>7s} {\"ADF5%\":>7s} {\"ADF10%\":>8s} {\"beta_std\":>9s} {\"c(bps)\":>7s} {\"verdict\":>10s}'
print(hdr)
print('-'*80)

# Transaction costs
tc_path = 'results/equities/transaction_cost_analysis.json'
tc = {}
if os.path.exists(tc_path):
    with open(tc_path) as f:
        tc_data = json.load(f)
    for entry in (tc_data if isinstance(tc_data, list) else tc_data.get('pairs', [])):
        if isinstance(entry, dict) and 'pair' in entry:
            tc[entry['pair']] = entry.get('c_bps', 0)

for path in pair_dirs:
    pair = os.path.basename(os.path.dirname(path))
    with open(path) as f:
        d = json.load(f)
    s = d.get('screening', {})
    h = s.get('hurst', d.get('hurst_full', {}))
    h_rec = h.get('recommended_H', h.get('dfa', '?'))
    hl = s.get('half_life_days', d.get('half_life_days', '?'))
    coint = d.get('cointegration_full', s.get('cointegration_full', {}))
    adf5 = coint.get('rolling_adf_fraction_5pct', d.get('cointegration_full', {}).get('rolling_adf_fraction_5pct', '?'))
    adf10 = coint.get('rolling_adf_fraction_10pct', d.get('cointegration_full', {}).get('rolling_adf_fraction_10pct', '?'))
    hr = s.get('hedge_ratios', {})
    beta_std = hr.get('kalman', hr.get('ols', {})).get('std', '?')
    c_bps = tc.get(pair, '?')
    # Simple verdict
    verdict = ''
    if isinstance(h_rec, (int, float)) and h_rec < 0.45:
        verdict = 'GOOD'
    elif isinstance(h_rec, (int, float)) and h_rec < 0.55:
        verdict = 'OK'
    else:
        verdict = 'WEAK'
    h_str = f'{h_rec:.3f}' if isinstance(h_rec, float) else str(h_rec)
    hl_str = f'{hl:.1f}' if isinstance(hl, (int, float)) else str(hl)
    adf5_str = f'{adf5:.1%}' if isinstance(adf5, float) else str(adf5)
    adf10_str = f'{adf10:.1%}' if isinstance(adf10, float) else str(adf10)
    bs_str = f'{beta_std:.4f}' if isinstance(beta_std, float) else str(beta_std)
    c_str = f'{c_bps:.2f}' if isinstance(c_bps, float) else str(c_bps)
    print(f'{pair:12s} {h_str:>7s} {hl_str:>7s} {adf5_str:>7s} {adf10_str:>8s} {bs_str:>9s} {c_str:>7s} {verdict:>10s}')

# Per-pair H estimator detail
print()
print('='*80)
print('H ESTIMATOR COMPARISON (Full period)')
print('='*80)
h_names = ['log_qv','seg_sig_w100','whittle','dfa','rs','variogram','gph']
h_short = ['LogQV','SegSig','Whittle','DFA','R/S','Vario','GPH']
hdr2 = f'{\"Pair\":12s} ' + ''.join(f'{n:>8s}' for n in h_short) + '  | mean   std'
print(hdr2)
print('-'*80)
for path in pair_dirs:
    pair = os.path.basename(os.path.dirname(path))
    with open(path) as f:
        d = json.load(f)
    h = d.get('screening', {}).get('hurst', d.get('hurst_full', {}))
    row = f'{pair:12s} '
    vals = []
    for k in h_names:
        v = h.get(k)
        if v is not None and not (isinstance(v, float) and (v != v)):
            row += f'{v:>8.3f}'
            vals.append(v)
        else:
            row += f'{\"N/A\":>8s}'
    if vals:
        row += f'  | {np.mean(vals):.3f}  {np.std(vals):.3f}'
    print(row)

print()
print('='*80)
print('DECISION CHECKLIST')
print('='*80)
print('  1. Which pairs have H < 0.5? (mean-reverting)')
print('  2. Half-life reasonable? (10-60 days ideal for daily bars)')
print('  3. Rolling ADF > 50%? (sustained cointegration)')
print('  4. Beta stable? (low std = good)')
print('  5. Transaction costs acceptable? (< 5 bps preferred)')
print('  6. Select top 2 pairs for full pipeline')
"

T_TOTAL=$((T3_END - T1_START))
echo ""
echo "============================================"
echo " Equities Screening Complete"
echo "  Step 1 (costs):       $((T1_END - T1_START))s"
echo "  Step 2 (screening):   $((T2_END - T2_START))s"
echo "  Step 3 (report):      $((T3_END - T3_START))s"
echo "  Total:                ${T_TOTAL}s"
echo "  Finished:             $(date)"
echo "============================================"
