#!/bin/bash
#SBATCH --job-name=crypto-pipe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/crypto_pipe_%j.out
#SBATCH --error=results/slurm/crypto_pipe_%j.err

# Crypto SOL/ETH pipeline:
#   Step 1: Prepare data (5-min bars from raw downloads)
#   Step 2: Granularity sweep (frequency x K comparison, 7 H estimators)
#   Step 3: Calibrate (structural + state parameters, 7 H estimators)
#   Step 4: Cointegration analysis
#   Step 5: Backtest (model validation)
#   → Decision summary + Auto-tar + scp command
#
# Prerequisites:
#   - data/crypto/raw/SOLUSDT/ and ETHUSDT/ populated (from crypto_download_data.py)
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/crypto_pipeline.sbatch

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

CONFIG="config/crypto.yaml"
RESULTS="results/crypto/SOL_ETH"

echo "============================================"
echo " Crypto SOL/ETH Pipeline"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${RESULTS}"

# --- Step 1: Prepare data ---
echo ""
echo "========== Step 1/5: Prepare Data =========="
T1_START=$(date +%s)
python scripts/crypto/crypto_prepare_data.py --config "${CONFIG}"
T1_END=$(date +%s)
echo "[step1] done in $((T1_END - T1_START))s"

# --- Step 2: Granularity sweep ---
echo ""
echo "========== Step 2/5: Granularity Sweep =========="
T2_START=$(date +%s)
python scripts/crypto/crypto_granularity_sweep.py \
    --data-dir data/crypto/processed \
    --out-dir results/crypto \
    --pair SOL_ETH
T2_END=$(date +%s)
echo "[step2] done in $((T2_END - T2_START))s"

# --- Step 3: Calibrate ---
echo ""
echo "========== Step 3/5: Calibrate =========="
T3_START=$(date +%s)
python scripts/crypto/crypto_calibrate.py --config "${CONFIG}"
T3_END=$(date +%s)
echo "[step3] done in $((T3_END - T3_START))s"

# --- Step 4: Cointegration ---
echo ""
echo "========== Step 4/5: Cointegration =========="
T4_START=$(date +%s)
python scripts/crypto/crypto_cointegration.py --config "${CONFIG}" \
    --frequencies "5min,15min,30min,1h,daily"
T4_END=$(date +%s)
echo "[step4] done in $((T4_END - T4_START))s"

# --- Step 5: Backtest (3/2 model — original) ---
echo ""
echo "========== Step 5/7: Backtest (3/2 model) =========="
T5_START=$(date +%s)
python scripts/historical_backtest_v2.py \
    --asset-class crypto --pair-name "SOL_ETH" --vol-model three_halves \
    --data-dir "data/crypto/processed" --results-dir "results/crypto" \
    --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42
T5_END=$(date +%s)
echo "[step5] done in $((T5_END - T5_START))s"

# --- Step 6: Backtest (CIR model — experiment) ---
echo ""
echo "========== Step 6/7: Backtest (CIR model) =========="
T6_START=$(date +%s)
python scripts/historical_backtest_v2.py \
    --asset-class crypto --pair-name "SOL_ETH" --vol-model cir \
    --data-dir "data/crypto/processed" --results-dir "results/crypto" \
    --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42
T6_END=$(date +%s)
echo "[step6] done in $((T6_END - T6_START))s"

# --- Step 7: Roughness Diagnostics ---
echo ""
echo "========== Step 7/8: Roughness Diagnostics =========="
T7_START=$(date +%s)
python -m scripts.pretraining.run_roughness_diagnostics \
    --data "data/crypto/processed/SOL_ETH/bars_5m.csv" \
    --output "${RESULTS}/roughness" \
    --pair-name "SOL_ETH" \
    --freq "5min" \
    || echo "[step7] WARNING: roughness diagnostics failed"
T7_END=$(date +%s)
echo "[step7] done in $((T7_END - T7_START))s"

# --- Step 8: CIR Bias Correction + ACI ---
echo ""
echo "========== Step 8/8: CIR Bias Correction + ACI =========="
T8_START=$(date +%s)
python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${RESULTS}/calibrations.json" \
    --backtest "${RESULTS}/backtest_v2.json" \
    --output "${RESULTS}/cir_fixes" \
    --asset-class crypto \
    --horizons "horizon_1d" "horizon_3d" \
    || echo "[step8] WARNING: CIR bias correction failed"
T8_END=$(date +%s)
echo "[step8] done in $((T8_END - T8_START))s"

# --- Decision Summary ---
echo ""
echo "========== DECISION SUMMARY =========="

python3 -c "
import json, os
import numpy as np

RESULTS = '${RESULTS}'

# --- Granularity sweep ---
sweep_path = os.path.join('results/crypto', 'granularity_sweep.json')
if os.path.exists(sweep_path):
    with open(sweep_path) as f:
        sweep = json.load(f)
    print()
    print('='*70)
    print('GRANULARITY SWEEP')
    print('='*70)
    for pair_key, pr in sweep.items():
        hl = pr.get('half_life_days')
        hl_str = f'{hl:.1f}d' if hl else 'N/A'
        print(f'  {pair_key}: half-life={hl_str}')
        h_keys = ['H_whittle_intraday','H_log_qv','H_seg_sig_w100','H_dfa','H_rs','H_variogram','H_gph']
        h_names = ['Whittle','LogQV','SegSig','DFA','R/S','Vario','GPH']
        hdr = '    Freq   '+''.join(f'{n:>8s}' for n in h_names)+'  | mean   std'
        print(hdr)
        print('    '+'-'*(len(hdr)-4))
        for freq, fr in pr.get('frequencies', {}).items():
            row = f'    {freq:<7s}'
            vals = []
            for k in h_keys:
                v = fr.get(k)
                if v is not None:
                    row += f'{v:>8.3f}'
                    vals.append(v)
                else:
                    row += f'{\"N/A\":>8s}'
            if vals:
                row += f'  | {np.mean(vals):.3f}  {np.std(vals):.3f}'
            print(row)
        print()
        for freq, fr in pr.get('frequencies', {}).items():
            for kname, ka in fr.get('K_analysis', {}).items():
                nep = ka.get('n_episodes', 0)
                dep = ka.get('days_per_episode', 0)
                hl_ok = 'Y' if ka.get('episode_ge_halflife') else 'N'
                flag = ' <<' if ka.get('episode_ge_halflife') and nep >= 30 else ''
                print(f'    {freq:>6s} {kname}: {nep:>3d} eps, {dep:>5.1f} d/ep, HL={hl_ok}{flag}')

# --- Calibration summary ---
cal_path = os.path.join(RESULTS, 'calibrations.json')
if os.path.exists(cal_path):
    with open(cal_path) as f:
        data = json.load(f)
    cals = data if isinstance(data, list) else data.get('calibrations', data.get('structural', []))
    if isinstance(cals, list) and len(cals) > 0:
        print()
        print('='*70)
        print(f'CALIBRATION SUMMARY ({len(cals)} records)')
        print('='*70)
        h_keys = ['H_whittle','H_log_qv','H_seg_sig','H_variogram','H_dfa','H_rs','H_gph']
        for hk in h_keys:
            vals = [c[hk] for c in cals if isinstance(c, dict) and c.get(hk) is not None]
            if vals:
                print(f'    {hk:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  [{np.percentile(vals,5):.4f}, {np.percentile(vals,95):.4f}]')
        for pkey in ['kappa0','alpha_32','beta_32','xi_32','hedge_ratio']:
            vals = [c[pkey] for c in cals if isinstance(c, dict) and c.get(pkey) is not None]
            if vals:
                print(f'    {pkey:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}')

# --- Cointegration summary ---
coint_path = os.path.join(RESULTS, 'cointegration.json')
if os.path.exists(coint_path):
    with open(coint_path) as f:
        coint = json.load(f)
    print()
    print('='*70)
    print('COINTEGRATION SUMMARY')
    print('='*70)
    for period_key in ['full', 'is', 'oos']:
        sec = coint.get(period_key, {})
        if not sec:
            continue
        adf_p = sec.get('adf', {}).get('p_value', '?')
        joh_n = sec.get('johansen', {}).get('n_cointegrating', '?')
        roll = sec.get('rolling_adf', {}).get('fraction_reject_5pct', '?')
        adf_str = f'{adf_p:.4f}' if isinstance(adf_p, float) else str(adf_p)
        roll_str = f'{roll:.1%}' if isinstance(roll, float) else str(roll)
        print(f'  {period_key:6s}: ADF_p={adf_str}  Johansen={joh_n}  RollADF5%={roll_str}')

# --- Backtest summary ---
bt_path = os.path.join(RESULTS, 'backtest.json')
if os.path.exists(bt_path):
    with open(bt_path) as f:
        bt = json.load(f)
    print()
    print('='*70)
    print('BACKTEST SUMMARY')
    print('='*70)
    s = bt.get('summary', bt)
    for key in ['mean_coverage','mean_rmse','mean_variance_ratio','mean_energy_score','mean_pit_ks_pvalue']:
        v = s.get(key)
        if v is not None:
            print(f'  {key}: {v:.4f}')

print()
print('='*70)
print('DECISION CHECKLIST')
print('='*70)
print('  1. Which frequency + K combo? (look at HL constraint + kappa CV)')
print('  2. Do H estimators agree? (std across estimators)')
print('  3. Calibration stable? (low kappa std = good)')
print('  4. Backtest: coverage ~90%? PIT KS p > 0.05?')
print('  5. Cointegration: OOS weakening vs IS?')
print('  6. Funding drag (~13%/yr) — can strategy overcome this?')
"

# --- Auto-tar ---
echo ""
echo "========== Packaging Results =========="

OUT="results/crypto/crypto_pipeline_results.tar.gz"
tar czf "${OUT}" \
    "${RESULTS}/" \
    data/crypto/processed/SOL_ETH/ \
    results/crypto/granularity_sweep.json \
    2>/dev/null || tar czf "${OUT}" "${RESULTS}/"

ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"

T_TOTAL=$((T8_END - T1_START))
echo ""
echo "============================================"
echo " Crypto Pipeline Complete"
echo "============================================"
echo "  Step 1 (prepare):            $((T1_END - T1_START))s"
echo "  Step 2 (granularity):        $((T2_END - T2_START))s"
echo "  Step 3 (calibrate):          $((T3_END - T3_START))s"
echo "  Step 4 (cointegration):      $((T4_END - T4_START))s"
echo "  Step 5 (backtest 3/2):       $((T5_END - T5_START))s"
echo "  Step 6 (backtest CIR):       $((T6_END - T6_START))s"
echo "  Step 7 (roughness):          $((T7_END - T7_START))s"
echo "  Step 8 (CIR fixes+ACI):     $((T8_END - T8_START))s"
echo "  Total:                       ${T_TOTAL}s"
echo "  Finished:               $(date)"
