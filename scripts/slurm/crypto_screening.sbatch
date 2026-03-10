#!/bin/bash
#SBATCH --job-name=crypto-screen
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/crypto_screen_%j.out
#SBATCH --error=results/slurm/crypto_screen_%j.err

# Crypto screening: SOL/ETH full diagnostic battery.
#
# Prerequisites:
#   - Processed crypto data in data/crypto/processed/SOL_ETH/
#   - config/crypto.yaml uploaded
#
# Usage:
#   sbatch scripts/slurm/crypto_screening.sbatch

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
echo " Crypto Screening: SOL/ETH"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm results/crypto/SOL_ETH

T1_START=$(date +%s)
python scripts/crypto_screening.py --config config/crypto.yaml
T1_END=$(date +%s)
echo "[screening] done in $((T1_END - T1_START))s"

# --- Decision Summary ---
echo ""
echo "========== DECISION SUMMARY =========="

python3 -c "
import json, os

path = 'results/crypto/SOL_ETH/screening_results.json'
if not os.path.exists(path):
    print('  WARNING: screening_results.json not found')
    exit(0)

with open(path) as f:
    d = json.load(f)

print()
print('='*70)
print('CRYPTO SOL/ETH SCREENING')
print('='*70)
print(f'  Bars: {d.get(\"n_bars_5m\",\"?\")} (5-min), {d.get(\"n_days\",\"?\")} days')
print(f'  IS: {d.get(\"n_days_is\",\"?\")} days, OOS: {d.get(\"n_days_oos\",\"?\")} days')

# Hurst
for period, key in [('Full','hurst_full'),('IS','hurst_is'),('OOS','hurst_oos')]:
    h = d.get(key, {})
    if h:
        print(f'  H({period}): rec={h.get(\"recommended_H\",\"?\"):.3f}  '
              f'DFA={h.get(\"dfa\",\"?\"):.3f}  '
              f'Whittle={h.get(\"whittle\",\"?\"):.3f}  '
              f'R/S={h.get(\"rs\",\"?\"):.3f}  '
              f'mean={h.get(\"mean_H\",\"?\"):.3f}')

# Cointegration
print()
for period, key in [('Full','cointegration_full'),('IS','cointegration_is'),('OOS','cointegration_oos')]:
    c = d.get(key, {})
    if not c:
        continue
    adf_p = c.get('adf', {}).get('p_value', '?')
    kss_rej = c.get('kss', {}).get('reject_5pct', '?')
    joh_n = c.get('johansen', {}).get('n_cointegrating', '?')
    roll_5 = c.get('rolling_adf_fraction_5pct', '?')
    tera = c.get('terasvirta', {}).get('recommendation', '?')
    adf_str = f'{adf_p:.4f}' if isinstance(adf_p, float) else str(adf_p)
    roll_str = f'{roll_5:.1%}' if isinstance(roll_5, float) else str(roll_5)
    print(f'  Coint({period}): ADF_p={adf_str}  KSS_rej={kss_rej}  '
          f'Johansen={joh_n}  RollADF5%={roll_str}  Terasvirta={tera}')

# Key metrics
print()
hl = d.get('half_life_days', d.get('screening', {}).get('half_life_days', '?'))
vol_ar1 = d.get('vol_clustering_ar1', d.get('screening', {}).get('vol_clustering_ar1', '?'))
funding = d.get('net_funding_annual', d.get('screening', {}).get('net_funding_annual', '?'))
print(f'  Half-life: {hl} days' if not isinstance(hl, float) else f'  Half-life: {hl:.1f} days')
print(f'  Vol clustering AR(1): {vol_ar1}' if not isinstance(vol_ar1, float) else f'  Vol clustering AR(1): {vol_ar1:.4f}')
print(f'  Net funding drag: {funding}' if not isinstance(funding, float) else f'  Net funding drag: {funding:.1%}/yr')

print()
print('='*70)
print('DECISION CHECKLIST')
print('='*70)
print('  1. H < 0.5 across estimators? (mean-reverting)')
print('  2. ADF rejects in all periods? Rolling ADF > 50%?')
print('  3. Half-life reasonable for 5-min bars?')
print('  4. Funding drag acceptable? (-13% is significant)')
print('  5. OOS cointegration stable or weakening?')
print('  6. Compare to petroleum: stronger coint but higher costs')
"

# --- Auto-tar ---
OUT="results/crypto/crypto_screening_results.tar.gz"
FILES=()

[ -f "results/crypto/SOL_ETH/screening_results.json" ] && \
    FILES+=("results/crypto/SOL_ETH/screening_results.json")
[ -f "results/crypto/audit_report.md" ] && \
    FILES+=("results/crypto/audit_report.md")

if [ ${#FILES[@]} -gt 0 ]; then
    tar czf "${OUT}" "${FILES[@]}"
    echo ""
    ls -lh "${OUT}"
    echo ""
    echo "Download with:"
    echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
fi

echo ""
echo "============================================"
echo " Crypto Screening Complete"
echo "  Time: $((T1_END - T1_START))s"
echo "  Finished: $(date)"
echo "============================================"
