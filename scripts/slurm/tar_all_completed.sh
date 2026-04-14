#!/bin/bash
# Tar all completed results for download. Login node.
# Usage: bash scripts/slurm/tar_all_completed.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " Tarring completed results — $(date)"
echo "============================================================"

# 1. Synthetic T2 sig (200 results: 100 alin + 100 adnn)
echo ""
echo "[1] Synthetic T2 sig results..."
T2_BASE="results/phase2/runs/20260301_141024/tier_T2/level_L1"
tar czf results/t2_sig_results.tar.gz \
    $(find ${T2_BASE} -path "*/arch_alin/summary.json" -o -path "*/arch_adnn/summary.json") \
    2>/dev/null
echo "  $(tar tzf results/t2_sig_results.tar.gz | wc -l) files"
ls -lh results/t2_sig_results.tar.gz

# 2. LSTM T1 (whatever is done)
echo ""
echo "[2] LSTM T1 results..."
T1_LSTM_BASE="results/phase2/runs/20260224_123331/level_L1"
T1_COUNT=$(find ${T1_LSTM_BASE} -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
echo "  ${T1_COUNT}/25 available"
if [ "$T1_COUNT" -gt 0 ]; then
    cd ${T1_LSTM_BASE}
    tar czf "${OLDPWD}/results/lstm_t1_results.tar.gz" \
        $(find . -path "*/arch_alstm/summary.json") 2>/dev/null
    cd "${OLDPWD}"
    ls -lh results/lstm_t1_results.tar.gz
fi

# 3. LSTM T2 (whatever is done)
echo ""
echo "[3] LSTM T2 results..."
T2_LSTM_BASE="results/phase2/runs/20260301_141024/tier_T2/level_L1"
T2_COUNT=$(find ${T2_LSTM_BASE} -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
echo "  ${T2_COUNT}/25 available"
if [ "$T2_COUNT" -gt 0 ]; then
    cd ${T2_LSTM_BASE}
    tar czf "${OLDPWD}/results/lstm_t2_results.tar.gz" \
        $(find . -path "*/arch_alstm/summary.json") 2>/dev/null
    cd "${OLDPWD}"
    ls -lh results/lstm_t2_results.tar.gz
fi

# 4. Petroleum historical training
echo ""
echo "[4] Petroleum historical training..."
tar czf results/petro_historical_train.tar.gz \
    $(find results/phase2/runs_qmax/petro_qm_gp*/tier_T2 -name "summary.json" 2>/dev/null) \
    2>/dev/null
echo "  $(tar tzf results/petro_historical_train.tar.gz | wc -l) files"
ls -lh results/petro_historical_train.tar.gz

echo ""
echo "============================================================"
echo " DOWNLOAD COMMANDS:"
echo "============================================================"
echo ""
P="$(pwd)"
for f in t2_sig_results lstm_t1_results lstm_t2_results petro_historical_train; do
    [ -f "results/${f}.tar.gz" ] && \
    echo "scp ma_dglaesel@uc3.scc.kit.edu:${P}/results/${f}.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/"
done
echo ""
