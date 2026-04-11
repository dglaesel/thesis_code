#!/bin/bash
# diagnose_equities_training.sh
#
# Investigate the discrepancy between:
#   - pipeline_status.sh reporting 0/150 equities training summaries
#   - squeue showing eq_qm tasks running (or completed)
#
# The pipeline_status glob is:
#   results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json
#
# This script answers, in order:
#   1. Does results/equities/V_MA/runs_qmax/ even exist? With what subtree?
#   2. How does that subtree compare to the working petroleum layout
#      (results/phase2/runs_qmax/petro_qm_gp*)?
#   3. Are summary.json files present at any depth — and if so, where?
#      (Glob mismatch test.)
#   4. What does sacct say about the most recent eq_qm array job — how
#      many tasks are RUNNING / COMPLETED / FAILED / PENDING?
#   5. For a few sample tasks: how big are the .out / .err files,
#      what was the last output line, and is python actually doing work
#      or has it stalled at the import banner?
#   6. Are there any partial / unfinished run dirs (created but no
#      summary.json yet)?
#
# Read-only. Never modifies, deletes, or kills anything.
#
# Usage:
#   bash scripts/slurm/diagnose_equities_training.sh
#   bash scripts/slurm/diagnose_equities_training.sh | tee /tmp/eq_diag.log

set -uo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

EQ_ROOT="results/equities/V_MA/runs_qmax"
PT_ROOT="results/phase2/runs_qmax"
EQ_GLOB="${EQ_ROOT}/eq_vma_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json"
PT_GLOB="${PT_ROOT}/petro_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json"

hr() { printf -- '------------------------------------------------------------------------------\n'; }
sec() { echo ""; printf '== %s ==\n' "$1"; hr; }

echo "=============================================================================="
echo " DIAGNOSE EQUITIES TRAINING  $(date)"
echo " project: ${PROJECT_DIR}"
echo "=============================================================================="

# ------------------------------------------------------------------------------
# 1. Does the runs_qmax directory exist? What's in it?
# ------------------------------------------------------------------------------
sec "1. Top-level directory tree under ${EQ_ROOT}"

if [ ! -d "${EQ_ROOT}" ]; then
    echo "  *** ${EQ_ROOT} DOES NOT EXIST ***"
    echo "  Conclusion: training has not produced any output yet."
    echo "  Either every task is still in its first second of work, or"
    echo "  every task crashed before mkdir of the run dir."
else
    echo "  ${EQ_ROOT} EXISTS"
    echo ""
    echo "  Top-level entries (depth=1):"
    ls -1 "${EQ_ROOT}" 2>/dev/null | head -20 | sed 's/^/    /'
    n_top=$(ls -1 "${EQ_ROOT}" 2>/dev/null | wc -l)
    echo "  ... total ${n_top} top-level entries"
    echo ""
    echo "  Sample subtree of FIRST grid-point dir (depth=4):"
    first=$(ls -1d "${EQ_ROOT}"/eq_vma_qm_gp* 2>/dev/null | head -1)
    if [ -n "$first" ]; then
        echo "    sample dir: ${first}"
        find "$first" -maxdepth 4 -mindepth 1 2>/dev/null | head -30 | sed 's/^/      /'
    else
        echo "    *** no eq_vma_qm_gp* dirs found ***"
    fi
fi

# ------------------------------------------------------------------------------
# 2. Compare to working petroleum layout
# ------------------------------------------------------------------------------
sec "2. Sample petroleum layout (known-good)"

if [ -d "${PT_ROOT}" ]; then
    pt_first=$(ls -1d "${PT_ROOT}"/petro_qm_gp* 2>/dev/null | head -1)
    if [ -n "$pt_first" ]; then
        echo "  sample dir: ${pt_first}"
        find "$pt_first" -maxdepth 4 -mindepth 1 2>/dev/null | head -30 | sed 's/^/    /'
    fi
else
    echo "  ${PT_ROOT} not found (cannot compare layouts)"
fi

# ------------------------------------------------------------------------------
# 3. Glob mismatch test — are summaries somewhere we're not looking?
# ------------------------------------------------------------------------------
sec "3. Glob mismatch test"

n_at_expected=$(ls $EQ_GLOB 2>/dev/null | wc -l)
echo "  Expected glob: ${EQ_GLOB}"
echo "    matches: ${n_at_expected}"

# Try several alternate globs
declare -a alt_globs=(
    "${EQ_ROOT}/eq_vma_qm_gp*/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json"
    "${EQ_ROOT}/eq_vma_qm_gp*/tier_T2/level_L1/H_*/seed_*/N_4/arch_adnn/summary.json"
    "${EQ_ROOT}/eq_vma_qm_gp*/*/H_*/seed_*/*/N_4/arch_adnn/summary.json"
    "${EQ_ROOT}/eq_vma_qm_gp*/**/summary.json"
)
for g in "${alt_globs[@]}"; do
    n=$(ls $g 2>/dev/null | wc -l)
    printf "  alt glob (n=%4d):  %s\n" "$n" "$g"
done

echo ""
echo "  Brute-force find of any summary.json under ${EQ_ROOT}:"
if [ -d "${EQ_ROOT}" ]; then
    n_find=$(find "${EQ_ROOT}" -name summary.json -type f 2>/dev/null | wc -l)
    echo "    find found: ${n_find}"
    if [ "${n_find}" -gt 0 ]; then
        echo "    first 5 paths:"
        find "${EQ_ROOT}" -name summary.json -type f 2>/dev/null | head -5 | sed 's/^/      /'
    fi
fi

# ------------------------------------------------------------------------------
# 4. sacct: state distribution of the most recent eq_qm array job
# ------------------------------------------------------------------------------
sec "4. sacct state distribution for most recent eq_qm array"

# Find the latest job-array by looking at .out files
LATEST_OUT=$(ls -t results/slurm/eq_qm_*.out 2>/dev/null | head -1)
if [ -n "$LATEST_OUT" ]; then
    # eq_qm_<JOBID>_<ARRAYIDX>.out
    JOBID=$(basename "$LATEST_OUT" | sed -E 's/^eq_qm_([0-9]+)_.*$/\1/')
    echo "  Most recent eq_qm job array (from .out files): ${JOBID}"
    if command -v sacct >/dev/null 2>&1; then
        echo ""
        echo "  sacct -j ${JOBID} (state counts):"
        sacct -j "${JOBID}" -X -n -o State 2>/dev/null \
            | awk '{print $1}' \
            | sort | uniq -c \
            | sed 's/^/    /'
        echo ""
        echo "  sacct -j ${JOBID} (first 15 task lines):"
        sacct -j "${JOBID}" -X -n -o JobID,State,Elapsed,NodeList 2>/dev/null \
            | head -15 | sed 's/^/    /'
    else
        echo "  sacct not available on this host."
    fi
else
    echo "  No eq_qm_*.out files found in results/slurm/"
fi

# ------------------------------------------------------------------------------
# 5. Sample task .out files: are they stalled at import or actually running?
# ------------------------------------------------------------------------------
sec "5. Sample task .out files (first 6)"

ls -t results/slurm/eq_qm_*.out 2>/dev/null \
    | head -6 \
    | while read -r f; do
        if [ ! -f "$f" ]; then continue; fi
        sz=$(stat -c '%s' "$f" 2>/dev/null || echo 0)
        mtime=$(stat -c '%Y' "$f" 2>/dev/null || echo 0)
        now=$(date +%s)
        age=$(( (now - mtime) / 60 ))
        nlines=$(wc -l < "$f" 2>/dev/null || echo 0)
        echo ""
        echo "  >>> $(basename "$f")"
        echo "      size=${sz} bytes  lines=${nlines}  age=${age} min"
        echo "      LAST 5 LINES:"
        tail -5 "$f" 2>/dev/null | sed 's/^/        /'
        # If size is suspiciously small, the task is stuck at the banner
        if [ "$sz" -lt 2000 ]; then
            echo "      [!] tiny .out — likely stuck at banner / import / Lustre stall"
        fi
    done

# ------------------------------------------------------------------------------
# 6. Partial run dirs that haven't produced summary.json yet
# ------------------------------------------------------------------------------
sec "6. Partial run dirs (run dir created but no summary.json)"

if [ -d "${EQ_ROOT}" ]; then
    # Find leaf dirs that look like a training output dir (have arch_adnn or arch_alin)
    n_arch=$(find "${EQ_ROOT}" -type d -name "arch_*" 2>/dev/null | wc -l)
    n_arch_with_summary=$(find "${EQ_ROOT}" -type d -name "arch_*" 2>/dev/null \
        | while read -r d; do [ -f "${d}/summary.json" ] && echo 1; done | wc -l)
    n_arch_partial=$(( n_arch - n_arch_with_summary ))
    echo "  arch_* dirs total      : ${n_arch}"
    echo "  arch_* with summary.json: ${n_arch_with_summary}"
    echo "  arch_* partial         : ${n_arch_partial}"

    if [ "${n_arch_partial}" -gt 0 ]; then
        echo ""
        echo "  Sample partial dirs (first 5):"
        find "${EQ_ROOT}" -type d -name "arch_*" 2>/dev/null \
            | while read -r d; do
                if [ ! -f "${d}/summary.json" ]; then
                    echo "$d"
                fi
              done | head -5 | sed 's/^/    /'
        echo ""
        echo "  What's inside one partial dir:"
        partial=$(find "${EQ_ROOT}" -type d -name "arch_*" 2>/dev/null \
            | while read -r d; do
                if [ ! -f "${d}/summary.json" ]; then echo "$d"; break; fi
              done)
        if [ -n "$partial" ]; then
            echo "    ${partial}"
            ls -la "$partial" 2>/dev/null | head -10 | sed 's/^/      /'
        fi
    fi
fi

# ------------------------------------------------------------------------------
# 7. Current queue — what eq_qm tasks are squeue actually showing?
# ------------------------------------------------------------------------------
sec "7. Current squeue for eq_qm (and recent job state via sacct)"

if command -v squeue >/dev/null 2>&1; then
    echo "  squeue (eq_qm only):"
    squeue -u "$USER" -o "%.18i %.12j %.2t %.10M %.10L %.20R" 2>/dev/null \
        | awk 'NR==1 || /eq[-_]qm/' | sed 's/^/    /'

    n_run=$(squeue -u "$USER" -h -t R -n eq-qm 2>/dev/null | wc -l)
    n_pd=$(squeue -u "$USER" -h -t PD -n eq-qm 2>/dev/null | wc -l)
    echo ""
    echo "  eq-qm running: ${n_run}   pending: ${n_pd}"
else
    echo "  squeue not available."
fi

# ------------------------------------------------------------------------------
# Headline verdict
# ------------------------------------------------------------------------------
sec "VERDICT"

if [ ! -d "${EQ_ROOT}" ]; then
    echo "  No runs_qmax/ directory at all. Either:"
    echo "    - tasks crashed before any mkdir, or"
    echo "    - the YAML is writing somewhere else (check runs_root in"
    echo "      config/historical_bank_equities_qmax.yaml — should be"
    echo "      results/equities/V_MA/runs_qmax)."
elif [ "${n_at_expected:-0}" -eq 0 ] && [ "${n_find:-0}" -gt 0 ]; then
    echo "  *** GLOB MISMATCH ***"
    echo "  ${n_find} summary.json files exist, but the pipeline_status glob"
    echo "  matches 0. The path layout has drifted from petroleum's."
    echo "  Fix: update the EQ_TRAIN_COUNT glob in pipeline_status.sh."
elif [ "${n_at_expected:-0}" -eq 0 ] && [ "${n_find:-0}" -eq 0 ]; then
    echo "  No summary.json files anywhere under ${EQ_ROOT}."
    echo "  Look at section 5: are .out files growing or stuck at banner?"
    echo "    - tiny .out (<2KB) for hours -> Lustre import stall."
    echo "      Fix: add PYTHONDONTWRITEBYTECODE=1 + temporal stagger to"
    echo "      equities_qmax_train.sbatch (same fix used for petroleum)."
    echo "    - .out growing -> tasks just haven't reached the writeback yet."
else
    echo "  ${n_at_expected} summary.json files found at the expected glob."
    echo "  pipeline_status should already see these — re-run it to confirm."
fi

echo ""
echo "=============================================================================="
echo " DONE  $(date)"
echo "=============================================================================="
