#!/bin/bash
# Tar eval results for download. Login node.
# Usage: bash scripts/slurm/tar_eval_results.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "Tarring eval results..."

tar czf results/eval_1404_all.tar.gz \
    results/historical/petroleum/eval_1404/ \
    results/equities/V_MA/eval_1404/ \
    2>/dev/null

N=$(tar tzf results/eval_1404_all.tar.gz | wc -l)
echo "  ${N} files"
ls -lh results/eval_1404_all.tar.gz

P="$(pwd)"
echo ""
echo "scp ma_dglaesel@uc3.scc.kit.edu:${P}/results/eval_1404_all.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/"
