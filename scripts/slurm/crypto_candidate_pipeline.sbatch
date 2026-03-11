#!/bin/bash
#SBATCH --job-name=crypto-cand
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/crypto_cand_%j.out
#SBATCH --error=results/slurm/crypto_cand_%j.err

# Crypto Candidate Pair Pipeline
#   Runs the full pretraining pipeline for all 4 candidate pairs:
#     BTC_ETH, ETH_BNB, ARB_OP, AAVE_UNI
#
#   Per pair:  prepare → granularity → calibrate → cointegration → backtest(3/2) → backtest(CIR)
#   Then:      screening (all pairs) → roughness diagnostics → CIR bias correction
#
# Prerequisites:
#   - data/crypto/raw/{BTCUSDT,ETHUSDT,BNBUSDT,ARBUSDT,OPUSDT,AAVEUSDT,UNIUSDT}/ populated
#     (downloaded locally via crypto_download_data.py, scp'd to HPC)
#
# Usage:
#   cd $(ws_find thesis)/thesis-empirical
#   sbatch scripts/slurm/crypto_candidate_pipeline.sbatch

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

# --- Configuration ---
CONFIGS=(
    "config/crypto_btc_eth.yaml"
    "config/crypto_eth_bnb.yaml"
    "config/crypto_arb_op.yaml"
    "config/crypto_aave_uni.yaml"
)
PAIR_NAMES=("BTC_ETH" "ETH_BNB" "ARB_OP" "AAVE_UNI")
OOS_STARTS=("2023-01-01" "2023-01-01" "2024-07-01" "2023-01-01")

SCREENING_OUTPUT="results/crypto/screening"

# --- Trap: tar partial results on EXIT/TIMEOUT/SIGTERM ---
tar_partial_results() {
    echo ""
    echo "========== Packaging partial results (trap) =========="
    OUT="results/crypto/crypto_candidate_results.tar.gz"
    tar czf "${OUT}" \
        results/crypto/BTC_ETH/ \
        results/crypto/ETH_BNB/ \
        results/crypto/ARB_OP/ \
        results/crypto/AAVE_UNI/ \
        results/crypto/screening/ \
        2>/dev/null || tar czf "${OUT}" results/crypto/ 2>/dev/null || true
    if [ -f "${OUT}" ] && [ -s "${OUT}" ]; then
        ls -lh "${OUT}"
        echo "Download with:"
        echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
    fi
}
trap tar_partial_results EXIT

echo "============================================"
echo " Crypto Candidate Pipeline (4 pairs)"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

mkdir -p results/slurm "${SCREENING_OUTPUT}"

PIPELINE_START=$(date +%s)
FAILED_PAIRS=()

# =============================================
# PHASE 1: Per-pair pipeline
# =============================================
for i in "${!CONFIGS[@]}"; do
    CONFIG="${CONFIGS[$i]}"
    PAIR="${PAIR_NAMES[$i]}"
    OOS_START="${OOS_STARTS[$i]}"
    PAIR_RESULTS="results/crypto/${PAIR}"

    echo ""
    echo "############################################################"
    echo " PAIR ${PAIR} (config: ${CONFIG})"
    echo "############################################################"

    mkdir -p "${PAIR_RESULTS}"

    # --- Step 1: Prepare data ---
    echo ""
    echo "========== [${PAIR}] Step 1/6: Prepare Data =========="
    T_START=$(date +%s)
    if python scripts/crypto/crypto_prepare_data.py --config "${CONFIG}"; then
        T_END=$(date +%s)
        echo "[${PAIR}] step1 (prepare) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] FAILED at step1 (prepare)"
        FAILED_PAIRS+=("${PAIR}:prepare")
        continue
    fi

    # --- Step 2: Granularity sweep ---
    echo ""
    echo "========== [${PAIR}] Step 2/6: Granularity Sweep =========="
    T_START=$(date +%s)
    if python scripts/crypto/crypto_granularity_sweep.py \
        --data-dir data/crypto/processed \
        --out-dir "results/crypto/${PAIR}" \
        --pair "${PAIR}" \
        --oos-start "${OOS_START}"; then
        T_END=$(date +%s)
        echo "[${PAIR}] step2 (granularity) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: granularity sweep failed, continuing..."
    fi

    # --- Step 3: Calibrate ---
    echo ""
    echo "========== [${PAIR}] Step 3/6: Calibrate =========="
    T_START=$(date +%s)
    if python scripts/crypto/crypto_calibrate.py --config "${CONFIG}"; then
        T_END=$(date +%s)
        echo "[${PAIR}] step3 (calibrate) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] FAILED at step3 (calibrate)"
        FAILED_PAIRS+=("${PAIR}:calibrate")
        continue
    fi

    # --- Step 4: Cointegration ---
    echo ""
    echo "========== [${PAIR}] Step 4/6: Cointegration =========="
    T_START=$(date +%s)
    if python scripts/crypto/crypto_cointegration.py --config "${CONFIG}" \
        --frequencies "5min,15min,30min,1h,daily"; then
        T_END=$(date +%s)
        echo "[${PAIR}] step4 (cointegration) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: cointegration failed, continuing..."
    fi

    # --- Step 5: Backtest (3/2 model) ---
    echo ""
    echo "========== [${PAIR}] Step 5/6: Backtest (3/2 model) =========="
    T_START=$(date +%s)
    if python scripts/historical_backtest_v2.py \
        --asset-class crypto --pair-name "${PAIR}" --vol-model three_halves \
        --data-dir "data/crypto/processed" --results-dir "results/crypto" \
        --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42; then
        T_END=$(date +%s)
        echo "[${PAIR}] step5 (backtest 3/2) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: backtest 3/2 failed, continuing..."
    fi

    # --- Step 6: Backtest (CIR model) ---
    echo ""
    echo "========== [${PAIR}] Step 6/6: Backtest (CIR model) =========="
    T_START=$(date +%s)
    if python scripts/historical_backtest_v2.py \
        --asset-class crypto --pair-name "${PAIR}" --vol-model cir \
        --data-dir "data/crypto/processed" --results-dir "results/crypto" \
        --horizons "1,3" --n-eval 200 --n-paths 1000 --seed 42; then
        T_END=$(date +%s)
        echo "[${PAIR}] step6 (backtest CIR) done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: backtest CIR failed, continuing..."
    fi

    echo ""
    echo "[${PAIR}] Per-pair pipeline complete."
done

# =============================================
# PHASE 2: Cross-pair screening
# =============================================
echo ""
echo "############################################################"
echo " PHASE 2: Cross-Pair Screening"
echo "############################################################"

echo ""
echo "========== Crypto Pair Screening =========="
T_START=$(date +%s)
python -m scripts.pretraining.run_crypto_screening \
    --output "${SCREENING_OUTPUT}" \
    --no-download \
    --data-dir "data/crypto/processed" \
    --pairs "${PAIR_NAMES[@]}"
T_END=$(date +%s)
echo "[screening] done in $((T_END - T_START))s"

# =============================================
# PHASE 3: Roughness diagnostics (per pair)
# =============================================
echo ""
echo "############################################################"
echo " PHASE 3: Roughness Diagnostics"
echo "############################################################"

for i in "${!PAIR_NAMES[@]}"; do
    PAIR="${PAIR_NAMES[$i]}"
    BARS_FILE="data/crypto/processed/${PAIR}/bars_5m.csv"
    ROUGH_OUTPUT="results/crypto/${PAIR}/roughness"

    if [ ! -f "${BARS_FILE}" ]; then
        echo "[${PAIR}] No bars file, skipping roughness diagnostics"
        continue
    fi

    echo ""
    echo "========== [${PAIR}] Roughness Diagnostics =========="
    T_START=$(date +%s)
    if python -m scripts.pretraining.run_roughness_diagnostics \
        --data "${BARS_FILE}" \
        --output "${ROUGH_OUTPUT}" \
        --pair-name "${PAIR}" \
        --freq "5min"; then
        T_END=$(date +%s)
        echo "[${PAIR}] roughness done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: roughness diagnostics failed"
    fi
done

# =============================================
# PHASE 4: CIR bias correction (per pair)
# =============================================
echo ""
echo "############################################################"
echo " PHASE 4: CIR Bias Correction"
echo "############################################################"

for i in "${!PAIR_NAMES[@]}"; do
    PAIR="${PAIR_NAMES[$i]}"
    CAL_FILE="results/crypto/${PAIR}/calibrations.json"
    BT_FILE="results/crypto/${PAIR}/backtest_v2.json"
    CIR_OUTPUT="results/crypto/${PAIR}/cir_fixes"

    if [ ! -f "${CAL_FILE}" ]; then
        echo "[${PAIR}] No calibrations.json, skipping CIR bias correction"
        continue
    fi
    if [ ! -f "${BT_FILE}" ]; then
        echo "[${PAIR}] No backtest_v2.json, skipping CIR bias correction"
        continue
    fi

    echo ""
    echo "========== [${PAIR}] CIR Bias Correction =========="
    T_START=$(date +%s)
    if python -m scripts.pretraining.run_cir_fixes \
        --calibrations "${CAL_FILE}" \
        --backtest "${BT_FILE}" \
        --output "${CIR_OUTPUT}" \
        --asset-class crypto \
        --horizons "horizon_1d" "horizon_3d" \
        --workers "${SLURM_CPUS_PER_TASK:-4}"; then
        T_END=$(date +%s)
        echo "[${PAIR}] CIR fixes done in $((T_END - T_START))s"
    else
        echo "[${PAIR}] WARNING: CIR bias correction failed"
    fi
done

# =============================================
# DECISION SUMMARY
# =============================================
echo ""
echo "############################################################"
echo " DECISION SUMMARY"
echo "############################################################"

python3 -c "
import json, os, sys
import numpy as np

PAIRS = ['BTC_ETH', 'ETH_BNB', 'ARB_OP', 'AAVE_UNI']

# --- Screening results ---
screen_path = 'results/crypto/screening/screening_summary.json'
if os.path.exists(screen_path):
    with open(screen_path) as f:
        screen = json.load(f)
    print()
    print('=' * 70)
    print('SCREENING RANKING')
    print('=' * 70)
    print(f\"{'Rank':>4s}  {'Pair':<12s}  {'Score':>6s}  {'Verdict':<10s}  {'EG_p':>7s}  {'RollADF%':>8s}  {'HL_d':>6s}  {'H_ens':>5s}\")
    print('-' * 70)
    for r in screen.get('ranked_pairs', []):
        hl = r.get('half_life_days')
        hl_str = f\"{hl:.1f}\" if hl is not None else 'N/A'
        radf = r.get('rolling_adf_frac')
        radf_str = f\"{radf:.1%}\" if radf is not None else 'N/A'
        eg = r.get('eg_p')
        eg_str = f\"{eg:.4f}\" if eg is not None else 'N/A'
        h = r.get('H_ensemble')
        h_str = f\"{h:.3f}\" if h is not None else 'N/A'
        print(f\"{r['rank']:>4d}  {r['pair_name']:<12s}  {r['score']:>6.2f}  {r['verdict']:<10s}  {eg_str:>7s}  {radf_str:>8s}  {hl_str:>6s}  {h_str:>5s}\")
        if r.get('rejection_reasons'):
            for reason in r['rejection_reasons']:
                print(f'       -> {reason}')

# --- Per-pair calibration + backtest summaries ---
for pair in PAIRS:
    base = f'results/crypto/{pair}'
    print()
    print(f'--- {pair} ---')

    # Calibration
    cal_path = os.path.join(base, 'calibrations.json')
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            data = json.load(f)
        cals = data if isinstance(data, list) else data.get('calibrations', data.get('structural', []))
        if isinstance(cals, list) and len(cals) > 0:
            for key in ['kappa0', 'H_whittle', 'H_variogram', 'hedge_ratio', 'alpha_32', 'xi_32']:
                vals = [c[key] for c in cals if isinstance(c, dict) and c.get(key) is not None]
                if vals:
                    print(f'  {key:15s}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}')

    # Cointegration
    coint_path = os.path.join(base, 'cointegration.json')
    if os.path.exists(coint_path):
        with open(coint_path) as f:
            coint = json.load(f)
        for period in ['full', 'is', 'oos']:
            sec = coint.get(period, {})
            if sec:
                adf_p = sec.get('adf', {}).get('p_value', '?')
                joh_n = sec.get('johansen', {}).get('n_cointegrating', '?')
                adf_str = f'{adf_p:.4f}' if isinstance(adf_p, float) else str(adf_p)
                print(f'  Coint {period}: ADF_p={adf_str}  Johansen={joh_n}')

    # Backtest
    bt_path = os.path.join(base, 'backtest_v2.json')
    if os.path.exists(bt_path):
        with open(bt_path) as f:
            bt = json.load(f)
        s = bt.get('summary', bt)
        for key in ['mean_coverage', 'mean_rmse', 'mean_variance_ratio']:
            v = s.get(key)
            if v is not None:
                print(f'  Backtest {key}: {v:.4f}')

    # CIR bias
    cir_path = os.path.join(base, 'cir_fixes', 'cir_bias_correction.json')
    if os.path.exists(cir_path):
        with open(cir_path) as f:
            cir = json.load(f)
        bias = cir.get('bias_correction', {})
        if bias:
            print(f\"  CIR bias: xi_mle={bias.get('xi_mle', '?'):.4f}  xi_corrected={bias.get('xi_corrected', '?'):.4f}  correction={bias.get('correction_pct', '?'):.1f}%\")

print()
print('=' * 70)
print('DECISION CHECKLIST')
print('=' * 70)
print('  1. Which pair has best screening score + verdict?')
print('  2. Do H estimators agree? (check roughness diagnostics)')
print('  3. CIR bias: how large is discretization correction?')
print('  4. Backtest: coverage ~90%? VR close to 1?')
print('  5. Cointegration: OOS weakening vs IS?')
print('  6. Funding drag (~13%/yr) — can strategy overcome?')
print('  7. DECISION: Pick the pair with strongest structural coupling + best calibration stability')
"

# --- Report failures ---
if [ ${#FAILED_PAIRS[@]} -gt 0 ]; then
    echo ""
    echo "WARNING: The following pairs had critical failures:"
    for f in "${FAILED_PAIRS[@]}"; do
        echo "  - ${f}"
    done
fi

# --- Auto-tar ---
echo ""
echo "========== Packaging Results =========="

OUT="results/crypto/crypto_candidate_results.tar.gz"
tar czf "${OUT}" \
    results/crypto/BTC_ETH/ \
    results/crypto/ETH_BNB/ \
    results/crypto/ARB_OP/ \
    results/crypto/AAVE_UNI/ \
    results/crypto/screening/ \
    data/crypto/processed/ \
    2>/dev/null || tar czf "${OUT}" results/crypto/

ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"

PIPELINE_END=$(date +%s)
echo ""
echo "============================================"
echo " Crypto Candidate Pipeline Complete"
echo "============================================"
echo "  Total time: $((PIPELINE_END - PIPELINE_START))s"
echo "  Finished: $(date)"
