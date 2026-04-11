#!/bin/bash
#SBATCH --job-name=petro-adj-full
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/petro_adj_full_%j.out
#SBATCH --error=results/slurm/petro_adj_full_%j.err

# Full adjusted petroleum pipeline (single automated job):
#   Step 1: Backward ratio adjustment on raw 1-min CSVs
#   Step 2: Hourly aggregation on adjusted data
#   Step 3: Verification plots
#   Step 4: Recalibrate on adjusted data
#   Step 5: Enhanced backtest (v2: 400 dates, 1+5+10 day, new metrics)
#   Step 6: Rebuild grid from adjusted calibrations
#   Step 7: Seasonal + full cointegration battery
#   → Auto-tar all results
#   → Print scp download command
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/petroleum_adjusted_full_pipeline.sbatch

set -euo pipefail

# --- HPC environment ---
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
export PYTHONUNBUFFERED=1

ADJ_DATA="data/historical_adjusted"
ADJ_RESULTS="results/historical_adjusted"

# --- Trap: tar partial results on EXIT/TIMEOUT/SIGTERM ---
tar_partial_results() {
    echo ""
    echo "========== Packaging partial results (trap) =========="
    OUT="results/historical_adjusted/petroleum_adjusted_full_pipeline.tar.gz"
    tar czf "${OUT}" \
        "${ADJ_DATA}/petroleum/" \
        "${ADJ_DATA}/verification/" \
        "${ADJ_DATA}/preprocessing_report.json" \
        "${ADJ_RESULTS}/petroleum/" \
        2>/dev/null || tar czf "${OUT}" "${ADJ_DATA}" "${ADJ_RESULTS}" 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
    fi
}
trap tar_partial_results EXIT

echo "============================================"
echo " Adjusted Petroleum Full Pipeline"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${ADJ_DATA}/raw" "${ADJ_DATA}/verification" "${ADJ_RESULTS}/petroleum"

# ============================================================
# Step 1: Backward Ratio Adjustment
# ============================================================
echo ""
echo "========== Step 1/7: Backward Ratio Adjustment =========="
T1_START=$(date +%s)

python scripts/backward_ratio_adjust.py \
    --raw-dir data/historical/raw \
    --out-dir "${ADJ_DATA}/raw"

T1_END=$(date +%s)
echo "[step1] done in $((T1_END - T1_START))s"

# ============================================================
# Step 2: Hourly Aggregation
# ============================================================
echo ""
echo "========== Step 2/7: Hourly Aggregation =========="
T2_START=$(date +%s)

python scripts/prepare_historical_data.py \
    --raw-dir "${ADJ_DATA}/raw" \
    --out-dir "${ADJ_DATA}" \
    --pairs petroleum

T2_END=$(date +%s)
echo "[step2] done in $((T2_END - T2_START))s"

# ============================================================
# Step 3: Verification Plots
# ============================================================
echo ""
echo "========== Step 3/7: Verification Plots =========="
T3_START=$(date +%s)

python scripts/verify_ratio_adjustment.py \
    --raw-dir data/historical/raw \
    --adj-dir "${ADJ_DATA}" \
    --out-dir "${ADJ_DATA}/verification"

T3_END=$(date +%s)
echo "[step3] done in $((T3_END - T3_START))s"

# ============================================================
# Step 4: Recalibrate
# ============================================================
echo ""
echo "========== Step 4/7: Recalibrate =========="
T4_START=$(date +%s)

python scripts/historical_calibrate.py \
    --data-dir "${ADJ_DATA}" \
    --out-dir "${ADJ_RESULTS}"

T4_END=$(date +%s)
echo "[step4] done in $((T4_END - T4_START))s"

# ============================================================
# Step 5: Enhanced Backtest (v2)
# ============================================================
echo ""
echo "========== Step 5/7: Enhanced Backtest v2 =========="
T5_START=$(date +%s)

python scripts/historical_backtest_v2.py \
    --asset-class petroleum \
    --data-dir "${ADJ_DATA}" \
    --results-dir "${ADJ_RESULTS}" \
    --n-eval 400 --n-paths 1000 --seed 42 \
    --horizons "1,5,10"

T5_END=$(date +%s)
echo "[step5] done in $((T5_END - T5_START))s"

# ============================================================
# Step 6: Grid Construction
# ============================================================
echo ""
echo "========== Step 6/7: Grid Construction =========="
T6_START=$(date +%s)

python scripts/historical_grid.py \
    --results-dir "${ADJ_RESULTS}" \
    --out-dir "${ADJ_RESULTS}" \
    --var-threshold 0.90 \
    --margin 0.15 \
    --seed 42

T6_END=$(date +%s)
echo "[step6] done in $((T6_END - T6_START))s"

# ============================================================
# Step 7: Seasonal + Cointegration Battery
# ============================================================
echo ""
echo "========== Step 7/7: Seasonal + Cointegration =========="
T7_START=$(date +%s)

python scripts/petroleum_seasonal_cointegration.py \
    --data-dir "${ADJ_DATA}" \
    --results-dir "${ADJ_RESULTS}" \
    --out-dir "${ADJ_RESULTS}/petroleum"

T7_END=$(date +%s)
echo "[step7] done in $((T7_END - T7_START))s"

# ============================================================
# Step 8: Roughness Diagnostics
# ============================================================
echo ""
echo "========== Step 8/9: Roughness Diagnostics =========="
T8_START=$(date +%s)

python -m scripts.pretraining.run_roughness_diagnostics \
    --data "${ADJ_DATA}/petroleum/hourly.csv" \
    --output "${ADJ_RESULTS}/petroleum/roughness" \
    --pair-name "HO_RB" \
    --freq "1h" \
    || echo "[step8] WARNING: roughness diagnostics failed"

T8_END=$(date +%s)
echo "[step8] done in $((T8_END - T8_START))s"

# ============================================================
# Step 9: CIR Bias Correction + ACI
# ============================================================
echo ""
echo "========== Step 9/9: CIR Bias Correction + ACI =========="
T9_START=$(date +%s)

python -m scripts.pretraining.run_cir_fixes \
    --calibrations "${ADJ_RESULTS}/petroleum/calibrations.json" \
    --backtest "${ADJ_RESULTS}/petroleum/backtest_v2.json" \
    --output "${ADJ_RESULTS}/petroleum/cir_fixes" \
    --asset-class petroleum \
    --horizons "horizon_1d" "horizon_5d" "horizon_10d" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    || echo "[step9] WARNING: CIR bias correction failed"

T9_END=$(date +%s)
echo "[step9] done in $((T9_END - T9_START))s"

# ============================================================
# Auto-tar all results
# ============================================================
echo ""
echo "========== Packaging Results =========="

OUT="results/historical_adjusted/petroleum_adjusted_full_pipeline.tar.gz"

tar czf "${OUT}" \
    "${ADJ_DATA}/petroleum/" \
    "${ADJ_DATA}/verification/" \
    "${ADJ_DATA}/preprocessing_report.json" \
    "${ADJ_RESULTS}/petroleum/" \
    "${ADJ_RESULTS}/cointegration_summary.json" \
    "${ADJ_RESULTS}/h_comparison_summary.json" \
    2>/dev/null || true

# Fallback: tar everything if specific list fails
if [ ! -f "${OUT}" ] || [ ! -s "${OUT}" ]; then
    echo "[tar] Specific file list failed, archiving full directories..."
    tar czf "${OUT}" "${ADJ_DATA}" "${ADJ_RESULTS}"
fi

ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"

# ============================================================
# Decision Summary (extract key metrics from JSONs)
# ============================================================
echo ""
echo "========== DECISION SUMMARY =========="

python -c "
import json, os, sys
import numpy as np

ADJ_RESULTS = '${ADJ_RESULTS}'
ADJ_DATA = '${ADJ_DATA}'

# --- Ratio adjustment report ---
adj_report = os.path.join(ADJ_DATA, 'raw', 'adjustment_report.json')
if os.path.exists(adj_report):
    with open(adj_report) as f:
        adj = json.load(f)
    print()
    print('='*70)
    print('RATIO ADJUSTMENT SUMMARY')
    print('='*70)
    for comm, info in adj.items():
        if isinstance(info, dict) and 'n_rolls' in info:
            print(f'  {comm}: {info[\"n_rolls\"]} rolls, '
                  f'cum_factor=[{info.get(\"cumulative_factor_range\", [\"?\",\"?\"])[0]:.4f}, '
                  f'{info.get(\"cumulative_factor_range\", [\"?\",\"?\"])[1]:.4f}], '
                  f'max_|log_ratio|={info.get(\"max_abs_log_ratio\", \"?\"):.4f}')

# --- Calibration summary (4 classical H estimators) ---
# H_whittle, H_log_qv, H_seg_sig were dropped 2026-04-12; only the 4 classical
# estimators remain.
cal_path = os.path.join(ADJ_RESULTS, 'petroleum', 'calibrations.json')
if os.path.exists(cal_path):
    with open(cal_path) as f:
        data = json.load(f)
    cals = data.get('calibrations', [])
    print()
    print('='*70)
    print(f'CALIBRATION SUMMARY ({len(cals)} days)')
    print('='*70)
    h_keys = ['H_dfa','H_rs','H_variogram','H_gph']
    print('  H estimator comparison (all calibration days):')
    print(f'    {\"Estimator\":15s} {\"mean\":>8s} {\"std\":>8s} {\"5%\":>8s} {\"95%\":>8s} {\"count\":>6s}')
    print(f'    {\"-\"*55}')
    for hk in h_keys:
        vals = [c[hk] for c in cals if c.get(hk) is not None]
        if vals:
            print(f'    {hk:15s} {np.mean(vals):>8.4f} {np.std(vals):>8.4f} '
                  f'{np.percentile(vals,5):>8.4f} {np.percentile(vals,95):>8.4f} {len(vals):>6d}')
    # Key structural params
    print()
    for pkey in ['kappa0','alpha_cir','theta_cir','xi_cir','hedge_ratio']:
        vals = [c[pkey] for c in cals if c.get(pkey) is not None]
        if vals:
            print(f'    {pkey:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}')

# --- Backtest v2 summary ---
bt_path = os.path.join(ADJ_RESULTS, 'petroleum', 'backtest_v2.json')
if os.path.exists(bt_path):
    with open(bt_path) as f:
        bt = json.load(f)
    print()
    print('='*70)
    print('BACKTEST V2 SUMMARY')
    print('='*70)
    for horizon_key, hdata in bt.items():
        if isinstance(hdata, dict) and 'summary' in hdata:
            s = hdata['summary']
            gran = s.get('eval_granularity', 'daily')
            h_meth = s.get('h_method', 'log_qv')
            n_all = s.get('n_eval_windows', 0)
            n_blowup = s.get('n_blowup_rho', 0)
            n_clamp = s.get('n_hedge_clamped', 0)
            n_rv = s.get('n_rv_scaled', 0)
            print(f'  {horizon_key} ({gran}, H={h_meth}):')
            mc = s.get('mean_coverage')
            nc = s.get('normal_coverage')
            vr = s.get('mean_variance_ratio')
            crps = s.get('mean_crps')
            pit_p = s.get('pooled_pit_ks_pvalue')
            print(f'    all({n_all}): cov={mc:.3f}  vr={vr:.3f}  crps={crps:.4f}' if mc else f'    no data')
            if nc is not None:
                print(f'    normal({n_all-n_blowup}): cov={nc:.3f}')
            if pit_p is not None:
                print(f'    pooled PIT KS p={pit_p:.4f}  (n={s.get(\"pooled_pit_n\",0)})')
            print(f'    fixes: {n_clamp} hedge-clamped, {n_rv} rv-scaled, {n_blowup} blowups detected')

# --- Grid summary ---
grid_path = os.path.join(ADJ_RESULTS, 'petroleum', 'param_grid.json')
if os.path.exists(grid_path):
    with open(grid_path) as f:
        grid = json.load(f)
    print()
    print('='*70)
    print('GRID SUMMARY')
    print('='*70)
    n = grid.get('n_grid_points', 0)
    d = grid.get('d_effective', '?')
    ev = grid.get('explained_variance', 0)
    ff = grid.get('n_feller_fix', 0)
    print(f'  Grid: {n} points, d_eff={d}, explained_var={ev:.4f}, feller_fixes={ff}')
    eigs = grid.get('eigenvalues', [])
    if eigs:
        print(f'  Eigenvalues: {[round(e,4) for e in eigs[:5]]}')

# --- Cointegration summary ---
coint_path = os.path.join(ADJ_RESULTS, 'petroleum', 'seasonal_cointegration.json')
if os.path.exists(coint_path):
    with open(coint_path) as f:
        coint = json.load(f)
    print()
    print('='*70)
    print('COINTEGRATION SUMMARY')
    print('='*70)
    for variant in ['Z_adj', 'Z_deseas_2h', 'Z_deseas_3h']:
        for period in ['full', 'OOS']:
            key = f'{variant}_{period}'
            bat = coint.get('batteries', {}).get(key, {})
            if bat:
                adf_p = bat.get('adf', {}).get('p_value', '?')
                roll_frac = bat.get('rolling_adf', {}).get('fraction_reject_5pct', '?')
                print(f'  {key:25s}: ADF p={adf_p}, rolling ADF%={roll_frac}')

print()
print('='*70)
print('DECISION CHECKLIST')
print('='*70)
print('  1. Ratio adjustment: Are roll-day |dZ| reduced? (check verification plots)')
print('  2. H estimators: Do they agree? (look at std across 7 estimators)')
print('  3. Backtest v2: normal_coverage ~90%? pooled PIT p > 0.05? var_ratio ~1.0?')
print('  4. Grid: compare n_points and d_eff vs unadjusted grid')
print('  5. Cointegration: did adjustment + deseasonalization improve ADF%?')
print('  6. If grid changed materially → retrain (STOP 4)')
"

# ============================================================
# Final Timing
# ============================================================
T_TOTAL=$((T9_END - T1_START))
echo ""
echo "============================================"
echo " Full Pipeline Complete"
echo "============================================"
echo "  Step 1 (ratio adjust):     $((T1_END - T1_START))s"
echo "  Step 2 (aggregation):      $((T2_END - T2_START))s"
echo "  Step 3 (verification):     $((T3_END - T3_START))s"
echo "  Step 4 (calibration):      $((T4_END - T4_START))s"
echo "  Step 5 (backtest v2):      $((T5_END - T5_START))s"
echo "  Step 6 (grid):             $((T6_END - T6_START))s"
echo "  Step 7 (seasonal+coint):   $((T7_END - T7_START))s"
echo "  Step 8 (roughness):        $((T8_END - T8_START))s"
echo "  Step 9 (CIR fixes+ACI):   $((T9_END - T9_START))s"
echo "  Total:                     ${T_TOTAL}s"
echo "  Finished:                  $(date)"
