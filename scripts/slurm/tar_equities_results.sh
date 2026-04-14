#!/bin/bash
# Tar equities historical training results. Login node.
# Usage: bash scripts/slurm/tar_equities_results.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "Tarring equities historical results..."
tar czf results/eq_historical_train.tar.gz \
    $(find results/equities/V_MA/runs_qmax/eq_vma_qm_gp* -name "summary.json") \
    2>/dev/null
N=$(tar tzf results/eq_historical_train.tar.gz | wc -l)
echo "  ${N} files"
ls -lh results/eq_historical_train.tar.gz

echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/results/eq_historical_train.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/equities_historical_april/"
