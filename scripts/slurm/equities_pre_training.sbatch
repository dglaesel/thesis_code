#!/bin/bash
#SBATCH --job-name=eq-pre-train
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/eq_pre_train_%j.out
#SBATCH --error=results/slurm/eq_pre_train_%j.err

###############################################################################
# Equity Pre-Training Pipeline (V/MA + XLF/VFH)
#
# Runs all steps before training:
#   Step 1: Prepare data at multiple frequencies (5min, 15min, 30min)
#   Step 2: Granularity sweep (data-driven K selection, 7 H estimators)
#   Step 3: Calibrate at all (pair, freq) combinations
#   Step 4: Grid construction for all combinations
#   Step 5: Backtest v2 (model validation, 1+5+10 day horizons, all pair/freq combos)
#   → Decision summary + Auto-tar + scp command
#
# Submit:
#   sbatch scripts/slurm/equities_pre_training.sbatch
#
# Results (all in equities_pre_training.tar.gz):
#   - granularity_sweep.json — K/frequency/H comparison
#   - {pair}/{freq}/calibrations.json  (6 combos, 7 H estimators each)
#   - {pair}/{freq}/param_grid.json    (6 combos)
#   - {pair}/{freq}/backtest_v2.json   (6 combos, 1+5+10 day horizons)
#   - preprocessing_report.json per pair
###############################################################################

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

mkdir -p results/slurm results/equities

PAIRS="V_MA XLF_VFH"
FREQS="5min 15min 30min"
IS_CUTOFF="2021-01-01"

# --- Trap: tar partial results on EXIT/TIMEOUT/SIGTERM ---
tar_partial_results() {
    echo ""
    echo "========== Packaging partial results (trap) =========="
    OUT="results/equities/equities_pre_training.tar.gz"
    tar czf "${OUT}" \
        results/equities/granularity_sweep.json \
        results/equities/V_MA/ \
        results/equities/XLF_VFH/ \
        data/equities/processed/V_MA/preprocessing_report.json \
        data/equities/processed/XLF_VFH/preprocessing_report.json \
        2>/dev/null || tar czf "${OUT}" results/equities/ 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
    fi
}
trap tar_partial_results EXIT

echo "======================================================================"
echo "EQUITY PRE-TRAINING PIPELINE"
echo "  Pairs:      ${PAIRS}"
echo "  Freqs:      ${FREQS}"
echo "  IS cutoff:  ${IS_CUTOFF}"
echo "  Node:       $(hostname)"
echo "  Started:    $(date)"
echo "======================================================================"

# ---- Step 1: Prepare data at multiple frequencies ----
echo ""
echo "====== STEP 1/5: Data Preparation ======"
T1_START=$(date +%s)

python scripts/equities_prepare_data.py \
    --pairs ${PAIRS} \
    --raw-dir data/equities/databento_1m \
    --out-dir data/equities/processed \
    --frequencies ${FREQS}

T1_END=$(date +%s)
echo "[step1] done in $((T1_END - T1_START))s"

# ---- Step 2: Granularity sweep (7 H estimators) ----
echo ""
echo "====== STEP 2/5: Granularity Sweep (7 H estimators) ======"
T2_START=$(date +%s)

python scripts/equities_granularity_sweep.py \
    --pairs ${PAIRS} \
    --data-dir data/equities/processed \
    --out-dir results/equities \
    --frequencies ${FREQS}

T2_END=$(date +%s)
echo "[step2] done in $((T2_END - T2_START))s"

# ---- Step 3: Calibrate at all (pair, freq) combinations ----
echo ""
echo "====== STEP 3/5: Rolling Calibration (7 H estimators per day) ======"
T3_START=$(date +%s)

for PAIR in ${PAIRS}; do
    for FREQ in ${FREQS}; do
        echo ""
        echo "  --- Calibrating: ${PAIR} @ ${FREQ} ---"
        python scripts/equities_calibrate.py \
            --pair "${PAIR}" \
            --freq "${FREQ}" \
            --data-dir data/equities/processed \
            --out-dir results/equities \
            --is-cutoff "${IS_CUTOFF}"
    done
done

T3_END=$(date +%s)
echo "[step3] done in $((T3_END - T3_START))s"

# ---- Step 4: Grid construction ----
echo ""
echo "====== STEP 4/5: Grid Construction ======"
T4_START=$(date +%s)

for PAIR in ${PAIRS}; do
    for FREQ in ${FREQS}; do
        echo ""
        echo "  --- Building grid: ${PAIR} @ ${FREQ} ---"
        python scripts/equities_grid.py \
            --pair "${PAIR}" \
            --freq "${FREQ}" \
            --results-dir results/equities \
            --out-dir results/equities \
            --is-cutoff "${IS_CUTOFF}" \
            || echo "  Grid skipped for ${PAIR}/${FREQ} (not enough IS samples?)"
    done
done

T4_END=$(date +%s)
echo "[step4] done in $((T4_END - T4_START))s"

# ---- Step 5: Backtest v2 (model validation) ----
echo ""
echo "====== STEP 5/5: Backtest v2 (1+5+10 day horizons) ======"
T5_START=$(date +%s)

for PAIR in ${PAIRS}; do
    for FREQ in ${FREQS}; do
        echo ""
        echo "  --- Backtest: ${PAIR} @ ${FREQ} ---"
        python scripts/historical_backtest_v2.py \
            --asset-class equities --pair-name "${PAIR}" --freq "${FREQ}" \
            --data-dir data/equities/processed --results-dir results/equities \
            --horizons "1,5,10" --n-eval 200 --n-paths 1000 --seed 42 \
            || echo "  Backtest skipped for ${PAIR}/${FREQ} (missing calibrations?)"
    done
done

T5_END=$(date +%s)
echo "[step5] done in $((T5_END - T5_START))s"

# ---- Step 6: Roughness diagnostics (per pair) ----
echo ""
echo "====== STEP 6/7: Roughness Diagnostics ======"
T6_START=$(date +%s)

for PAIR in ${PAIRS}; do
    # Use 5min bars for roughness (highest resolution)
    DATA_FILE="data/equities/processed/${PAIR}/5min/aligned.csv"
    if [ -f "${DATA_FILE}" ]; then
        echo "  --- Roughness: ${PAIR} ---"
        python -m scripts.pretraining.run_roughness_diagnostics \
            --data "${DATA_FILE}" \
            --output "results/equities/${PAIR}/roughness" \
            --pair-name "${PAIR}" \
            --freq "5min" \
            || echo "  Roughness failed for ${PAIR}"
    else
        echo "  No 5min data for ${PAIR}, skipping roughness"
    fi
done

T6_END=$(date +%s)
echo "[step6] done in $((T6_END - T6_START))s"

# ---- Step 7: CIR bias correction + ACI (per pair/freq) ----
echo ""
echo "====== STEP 7/7: CIR Bias Correction + ACI ======"
T7_START=$(date +%s)

for PAIR in ${PAIRS}; do
    for FREQ in ${FREQS}; do
        CAL_FILE="results/equities/${PAIR}/${FREQ}/calibrations.json"
        BT_FILE="results/equities/${PAIR}/${FREQ}/backtest_v2.json"
        if [ -f "${CAL_FILE}" ] && [ -f "${BT_FILE}" ]; then
            echo "  --- CIR fixes: ${PAIR} @ ${FREQ} ---"
            python -m scripts.pretraining.run_cir_fixes \
                --calibrations "${CAL_FILE}" \
                --backtest "${BT_FILE}" \
                --output "results/equities/${PAIR}/${FREQ}/cir_fixes" \
                --asset-class equities \
                --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
                --workers "${SLURM_CPUS_PER_TASK:-4}" \
                || echo "  CIR fixes failed for ${PAIR}/${FREQ}"
        else
            echo "  Missing calibrations or backtest for ${PAIR}/${FREQ}, skipping CIR"
        fi
    done
done

T7_END=$(date +%s)
echo "[step7] done in $((T7_END - T7_START))s"

# ---- Summary report (extract key decision metrics from JSONs) ----
echo ""
echo "====== DECISION SUMMARY ======"

python -c "
import json, os, sys
import numpy as np

# --- Granularity sweep summary ---
sweep_path = 'results/equities/granularity_sweep.json'
if os.path.exists(sweep_path):
    with open(sweep_path) as f:
        sweep = json.load(f)
    print()
    print('='*70)
    print('GRANULARITY SWEEP — KEY METRICS')
    print('='*70)
    for pair, pr in sweep.items():
        hl = pr.get('half_life_days')
        hl_str = f'{hl:.1f}d' if hl else 'N/A'
        adf = pr.get('rolling_adf_frac_5pct', 0)
        print(f'\n  {pair}:  half-life={hl_str}  ADF%={adf:.1%}  beta={pr.get(\"beta_ols\",0):.3f}')
        print()
        # H estimator comparison table
        h_keys = ['H_whittle_intraday','H_log_qv','H_seg_sig_w100','H_dfa','H_rs','H_variogram','H_gph']
        h_names = ['Whittle','LogQV','SegSig','DFA','R/S','Vario','GPH']
        hdr = '    Freq   '+''.join(f'{n:>8s}' for n in h_names)+'  | mean   std   range'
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
                row += f'  | {np.mean(vals):.3f}  {np.std(vals):.3f}  [{min(vals):.3f},{max(vals):.3f}]'
            print(row)
        # Viable combos
        print()
        for freq, fr in pr.get('frequencies', {}).items():
            bpd = fr.get('bars_per_day', 0)
            for kname, ka in fr.get('K_analysis', {}).items():
                nep = ka.get('n_episodes', 0)
                dep = ka.get('days_per_episode', 0)
                hl_ok = 'Y' if ka.get('episode_ge_halflife') else 'N'
                kcv = ka.get('kappa_cv', '?')
                hcv = ka.get('H_cv', '?')
                flag = ' <<' if ka.get('episode_ge_halflife') and nep >= 30 else ''
                print(f'    {freq:>6s} {kname}: {nep:>3d} eps, {dep:>5.1f} d/ep, HL={hl_ok}, kCV={kcv}, HCV={hcv}{flag}')
else:
    print('  WARNING: granularity_sweep.json not found')

# --- Calibration summary per (pair,freq) ---
print()
print('='*70)
print('CALIBRATION SUMMARY (IS period)')
print('='*70)
pairs = '${PAIRS}'.split()
freqs = '${FREQS}'.split()
is_cutoff = '${IS_CUTOFF}'
for pair in pairs:
    for freq in freqs:
        path = f'results/equities/{pair}/{freq}/calibrations.json'
        if not os.path.exists(path):
            print(f'  {pair}/{freq}: NOT FOUND')
            continue
        with open(path) as f:
            data = json.load(f)
        cals = data.get('calibrations', [])
        is_cals = [c for c in cals if c['date'] < is_cutoff]
        oos_cals = [c for c in cals if c['date'] >= is_cutoff]
        print(f'\n  {pair}/{freq}: {len(is_cals)} IS days, {len(oos_cals)} OOS days')
        for hkey in ['H_whittle','H_log_qv','H_seg_sig','H_dfa','H_rs','H_variogram','H_gph']:
            vals = [c[hkey] for c in is_cals if c.get(hkey) is not None]
            if vals:
                print(f'    {hkey:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  [{np.percentile(vals,5):.4f}, {np.percentile(vals,95):.4f}]')
        # kappa0 and CIR
        for pkey in ['kappa0','alpha_cir','theta_cir','xi_cir','hedge_ratio']:
            vals = [c[pkey] for c in is_cals if c.get(pkey) is not None]
            if vals:
                print(f'    {pkey:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}')

# --- Grid summary ---
print()
print('='*70)
print('GRID SUMMARY')
print('='*70)
for pair in pairs:
    for freq in freqs:
        path = f'results/equities/{pair}/{freq}/param_grid.json'
        if not os.path.exists(path):
            print(f'  {pair}/{freq}: NO GRID (skipped or failed)')
            continue
        with open(path) as f:
            grid = json.load(f)
        n = grid.get('n_grid_points', 0)
        d = grid.get('d_effective', '?')
        ev = grid.get('explained_variance', 0)
        feller_fix = grid.get('n_feller_fix', 0)
        print(f'  {pair}/{freq}: {n} grid points, d_eff={d}, var={ev:.4f}, feller_fixes={feller_fix}')

# --- Backtest v2 summary ---
print()
print('='*70)
print('BACKTEST V2 SUMMARY')
print('='*70)
for pair in pairs:
    for freq in freqs:
        path = f'results/equities/{pair}/{freq}/backtest_v2.json'
        if not os.path.exists(path):
            print(f'  {pair}/{freq}: NO BACKTEST')
            continue
        with open(path) as f:
            bt = json.load(f)
        for horizon_key, hdata in bt.items():
            if isinstance(hdata, dict) and 'summary' in hdata:
                s = hdata['summary']
                mc = s.get('mean_coverage')
                nc = s.get('normal_coverage')
                vr = s.get('mean_variance_ratio')
                crps = s.get('mean_crps')
                pit_p = s.get('pooled_pit_ks_pvalue')
                n_all = s.get('n_eval_windows', 0)
                n_blowup = s.get('n_blowup_rho', 0)
                if mc is not None:
                    print(f'  {pair}/{freq} {horizon_key}: cov={mc:.3f}  vr={vr:.3f}  crps={crps:.4f}  blowups={n_blowup}/{n_all}')
                    if nc is not None:
                        print(f'    normal({n_all-n_blowup}): cov={nc:.3f}')
                    if pit_p is not None:
                        print(f'    pooled PIT KS p={pit_p:.4f}')

print()
print('='*70)
print('DECISION CHECKLIST')
print('='*70)
print('  1. Which (freq, K) combo for each pair? (look at HL constraint + kappa/H CV)')
print('  2. Do H estimators agree? (look at std across estimators)')
print('  3. Is calibration stable IS→OOS? (compare IS vs OOS H distributions)')
print('  4. Grid viable? (need >= 20 IS samples, d_eff >= 2)')
print('  5. Feller satisfied? (few feller_fixes = good)')
print('  6. Backtest: 1-day coverage ~90%? PIT KS p > 0.05? VR ~1.0?')
"

# ---- Auto-tar results ----
echo ""
echo "====== PACKAGING RESULTS ======"
OUT="results/equities/equities_pre_training.tar.gz"
tar czf "${OUT}" \
    results/equities/granularity_sweep.json \
    results/equities/V_MA/ \
    results/equities/XLF_VFH/ \
    data/equities/processed/V_MA/preprocessing_report.json \
    data/equities/processed/XLF_VFH/preprocessing_report.json \
    2>/dev/null || true

ls -lh "${OUT}"

# ---- Final timing summary ----
T_TOTAL=$((T7_END - T1_START))
echo ""
echo "======================================================================"
echo "EQUITY PRE-TRAINING PIPELINE COMPLETE"
echo "======================================================================"
echo "  Step 1 (data prep):       $((T1_END - T1_START))s"
echo "  Step 2 (granularity):     $((T2_END - T2_START))s"
echo "  Step 3 (calibration):     $((T3_END - T3_START))s"
echo "  Step 4 (grid):            $((T4_END - T4_START))s"
echo "  Step 5 (backtest v2):     $((T5_END - T5_START))s"
echo "  Step 6 (roughness):       $((T6_END - T6_START))s"
echo "  Step 7 (CIR fixes+ACI):  $((T7_END - T7_START))s"
echo "  Total:                    ${T_TOTAL}s"
echo "  Finished:                 $(date)"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
echo ""
echo "Key files to review:"
echo "  1. granularity_sweep.json — K/frequency/H decision"
echo "  2. {pair}/{freq}/calibrations.json — parameter distributions (7 H estimators)"
echo "  3. {pair}/{freq}/param_grid.json — grid for training"
echo "  4. {pair}/{freq}/backtest_v2.json — model validation (1+5+10 day horizons)"
echo "======================================================================"
