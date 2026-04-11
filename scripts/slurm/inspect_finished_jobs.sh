#!/bin/bash
# inspect_finished_jobs.sh
#
# For each job ID passed as an argument, print:
#   - the sacct row(s) for that job (state, elapsed, exit code, node, MaxRSS)
#   - the path, size, and last 30 lines of the .out file
#   - the path, size, and last 30 lines of the .err file (if non-empty)
#
# Auto-detects which file naming convention to use by trying every known
# prefix (lstm_t1_, lstm_t2_, eqm_pre_rerun_, eqm_pre_, pt_qm_, eq_qm_,
# pqm_pre_, eqm_setup_, pt_petro_, pt_eq_, pt_crypto_) and using the first
# one that exists.
#
# Read-only. Never modifies, deletes, or kills anything.
#
# Usage:
#   bash scripts/slurm/inspect_finished_jobs.sh JOBID [JOBID ...]
#
# Examples:
#   bash scripts/slurm/inspect_finished_jobs.sh 3904834_10 3904834_16 3904834_17
#   bash scripts/slurm/inspect_finished_jobs.sh 3906553 3906554 3906555
#
# To enumerate ALL recently-finished tasks of a master array job:
#   sacct -u $USER -j 3904834 --format=JobID -nX | grep -v ".batch\|.extern" \
#     | xargs bash scripts/slurm/inspect_finished_jobs.sh

set -uo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

if [ $# -eq 0 ]; then
    echo "Usage: bash $0 JOBID [JOBID ...]"
    echo "  e.g. bash $0 3904834_10 3904834_16 3904834_17"
    exit 1
fi

# Known .out filename prefixes, in priority order
PREFIXES=(
    "lstm_t1"
    "lstm_t2"
    "eqm_pre_rerun"
    "eqm_pre"
    "pt_qm"
    "eq_qm"
    "pqm_pre"
    "eqm_setup"
    "pt_petro"
    "pt_eq"
    "pt_crypto"
)

find_outfile() {
    local jid=$1
    for prefix in "${PREFIXES[@]}"; do
        local p="results/slurm/${prefix}_${jid}.out"
        if [ -f "$p" ]; then
            echo "$p"
            return
        fi
    done
    echo ""
}

inspect_one() {
    local jid=$1
    echo "=============================================================================="
    echo " JOB ${jid}"
    echo "=============================================================================="

    # ---- sacct ----
    sacct_out=$(sacct -j "$jid" \
        --format=JobID,JobName%18,State%20,Elapsed,ExitCode,NodeList%15,MaxRSS,ReqMem \
        2>/dev/null)
    if [ -n "$sacct_out" ] && [ "$(echo "$sacct_out" | wc -l)" -gt 1 ]; then
        echo ""
        echo "  sacct:"
        echo "$sacct_out" | sed 's/^/    /'
    else
        echo ""
        echo "  sacct: no records found for ${jid}"
    fi

    # ---- .out file ----
    out=$(find_outfile "$jid")
    if [ -z "$out" ]; then
        echo ""
        echo "  out_file: NOT FOUND"
        echo "  (tried prefixes: ${PREFIXES[*]})"
        echo ""
        return
    fi
    out_size=$(stat -c '%s' "$out" 2>/dev/null || echo 0)
    out_lines=$(wc -l < "$out" 2>/dev/null || echo 0)
    echo ""
    echo "  out_file: ${out}"
    echo "  out_size: ${out_size} bytes (${out_lines} lines)"
    echo "  --- last 30 lines of out ---"
    tail -30 "$out" 2>/dev/null | sed 's/^/    /'

    # ---- .err file ----
    err="${out%.out}.err"
    if [ -f "$err" ]; then
        err_size=$(stat -c '%s' "$err" 2>/dev/null || echo 0)
        echo ""
        echo "  err_file: ${err}"
        echo "  err_size: ${err_size} bytes"
        if [ "$err_size" -gt 0 ]; then
            echo "  --- last 30 lines of err ---"
            tail -30 "$err" 2>/dev/null | sed 's/^/    /'
        else
            echo "  (err is empty)"
        fi
    else
        echo ""
        echo "  err_file: NOT FOUND"
    fi
    echo ""
}

for jid in "$@"; do
    inspect_one "$jid"
done
