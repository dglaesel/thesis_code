#!/bin/bash
# check_all_pipelines.sh — Comprehensive status check for ALL active pipelines.
# Checks completion, prints errors for failures, and gives a final summary.
#
# Usage:  bash scripts/slurm/check_all_pipelines.sh

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TAIL_LINES=25
SEP="════════════════════════════════════════════════════════════════════════"
SUBSEP="────────────────────────────────────────────────────────────────────────"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

TOTAL_OK=0
TOTAL_FAIL=0
TOTAL_MISSING=0
SUMMARY_LINES=""

add_summary() {
    local status="$1" pipeline="$2" detail="$3"
    if [ "$status" = "OK" ]; then
        SUMMARY_LINES="${SUMMARY_LINES}  ${GREEN}✓${NC} ${pipeline}: ${detail}\n"
        TOTAL_OK=$((TOTAL_OK + 1))
    elif [ "$status" = "FAIL" ]; then
        SUMMARY_LINES="${SUMMARY_LINES}  ${RED}✗${NC} ${pipeline}: ${detail}\n"
        TOTAL_FAIL=$((TOTAL_FAIL + 1))
    else
        SUMMARY_LINES="${SUMMARY_LINES}  ${YELLOW}?${NC} ${pipeline}: ${detail}\n"
        TOTAL_MISSING=$((TOTAL_MISSING + 1))
    fi
}

# Helper: check a single slurm job by its .out file
check_slurm_job() {
    local label="$1" out_file="$2"

    if [ ! -f "${out_file}" ]; then
        echo -e "  ${YELLOW}[MISSING]${NC} ${label}: ${out_file} not found"
        add_summary "MISS" "${label}" "output file not found"
        return
    fi

    local err_file="${out_file%.out}.err"
    local size=$(stat -c '%s' "${out_file}" 2>/dev/null || echo "0")

    # Check for JOB FEEDBACK block (bwUniCluster appends this)
    local state=$(grep -oP 'State: \K[A-Z_]+' "${out_file}" 2>/dev/null | tail -1)
    local exit_code=$(grep -oP 'exit code \K[0-9]+' "${out_file}" 2>/dev/null | tail -1)
    local mem_used=$(grep -oP 'Memory Utilized: \K.*' "${out_file}" 2>/dev/null | tail -1)
    local walltime=$(grep -oP 'Job Wall-clock time: \K.*' "${out_file}" 2>/dev/null | tail -1)

    if [ -z "${state}" ]; then
        # No JOB FEEDBACK — check if the script printed a completion marker
        if grep -q "\[.*completed\|completed.*$(date +%Y)\|done\|DONE" "${out_file}" 2>/dev/null; then
            state="COMPLETED"
        elif [ "${size}" -lt 100 ]; then
            state="UNKNOWN(empty)"
        else
            state="UNKNOWN"
        fi
    fi

    if [ "${state}" = "COMPLETED" ]; then
        echo -e "  ${GREEN}[OK]${NC} ${label}: ${state} (${walltime:-?}, ${mem_used:-?})"
        add_summary "OK" "${label}" "${state} ${walltime:-}"
    else
        echo -e "  ${RED}[FAIL]${NC} ${label}: ${state} (exit=${exit_code:-?}, ${walltime:-?}, ${mem_used:-?})"
        add_summary "FAIL" "${label}" "${state} exit=${exit_code:-?}"

        # Print tail of .err if it exists and has content
        if [ -f "${err_file}" ]; then
            local err_size=$(stat -c '%s' "${err_file}" 2>/dev/null || echo "0")
            if [ "${err_size}" -gt 0 ]; then
                echo "    ERR (last ${TAIL_LINES} lines of ${err_file}):"
                tail -${TAIL_LINES} "${err_file}" | sed 's/^/    | /'
            fi
        fi
        # Also print tail of .out for context
        echo "    OUT (last ${TAIL_LINES} lines):"
        tail -${TAIL_LINES} "${out_file}" | sed 's/^/    | /'
    fi
}

echo "${SEP}"
echo " COMPREHENSIVE PIPELINE STATUS CHECK  $(date)"
echo "${SEP}"

# ══════════════════════════════════════════════════════════════════════════
# 1. LSTM T1
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 1. LSTM TIER 1 (25 tasks: 5 H × 5 seeds)"
echo "${SUBSEP}"

FEAT_T1="20260224_123331"
RUNS_ROOT="results/phase2/runs"
H_VALUES="0.125 0.25 0.375 0.5 0.75"
SEEDS="0 1 2 3 4"

format_h_tag() {
    python3 -c "
x = float('${1}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
"
}

T1_DONE=0
T1_MISS=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T1}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            T1_DONE=$((T1_DONE + 1))
        else
            T1_MISS=$((T1_MISS + 1))
            echo -e "  ${RED}[MISSING]${NC} T1 H=${H} seed=${SEED}: no summary.json"
            # Find most recent slurm output for this task
            TASK_LINE=$(grep -n "^${H} " config/tier1_lstm_tasklist.txt 2>/dev/null | grep " ${SEED}$" | head -1)
            if [ -n "${TASK_LINE}" ]; then
                TASK_IDX=$(($(echo "${TASK_LINE}" | cut -d: -f1) - 1))
                # Check latest job's output
                LATEST_OUT=$(ls -t results/slurm/lstm_t1_*_${TASK_IDX}.out 2>/dev/null | head -1)
                if [ -n "${LATEST_OUT}" ]; then
                    echo "    Latest output: ${LATEST_OUT}"
                    tail -10 "${LATEST_OUT}" | sed 's/^/    | /'
                    LATEST_ERR="${LATEST_OUT%.out}.err"
                    if [ -f "${LATEST_ERR}" ] && [ "$(stat -c '%s' "${LATEST_ERR}")" -gt 0 ]; then
                        echo "    ERR:"
                        tail -5 "${LATEST_ERR}" | sed 's/^/    | /'
                    fi
                fi
            fi
        fi
    done
done

echo ""
echo "  T1 LSTM: ${T1_DONE}/25 complete, ${T1_MISS} missing"
if [ ${T1_MISS} -eq 0 ]; then
    add_summary "OK" "LSTM T1" "25/25 complete"
else
    add_summary "FAIL" "LSTM T1" "${T1_DONE}/25 complete, ${T1_MISS} missing"
fi

# Print test_J for completed tasks
if [ ${T1_DONE} -gt 0 ]; then
    echo ""
    echo "  Results (test_J by H, mean ± std across seeds):"
    for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        VALS=""
        for SEED in ${SEEDS}; do
            S="${RUNS_ROOT}/${FEAT_T1}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm/summary.json"
            if [ -f "${S}" ]; then
                J=$(python3 -c "import json; print(json.load(open('${S}')).get('test_J', '?'))" 2>/dev/null)
                VALS="${VALS} ${J}"
            fi
        done
        if [ -n "${VALS}" ]; then
            python3 -c "
import statistics
vals = [float(v) for v in '${VALS}'.split()]
n = len(vals)
m = statistics.mean(vals)
s = statistics.stdev(vals) if n > 1 else 0
print(f'    H={\"${H}\":>6s}  n={n}  mean={m:>10.4f}  std={s:>8.4f}')
" 2>/dev/null
        fi
    done
fi

# ══════════════════════════════════════════════════════════════════════════
# 2. LSTM T2
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 2. LSTM TIER 2 (25 tasks: 5 H × 5 seeds)"
echo "${SUBSEP}"

FEAT_T2="20260301_141024"
T2_DONE=0
T2_MISS=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        RUN_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ -f "${RUN_DIR}/summary.json" ]; then
            T2_DONE=$((T2_DONE + 1))
        else
            T2_MISS=$((T2_MISS + 1))
            echo -e "  ${RED}[MISSING]${NC} T2 H=${H} seed=${SEED}: no summary.json"
            TASK_LINE=$(grep -n "^${H} " config/tier2_lstm_tasklist.txt 2>/dev/null | grep " ${SEED}$" | head -1)
            if [ -n "${TASK_LINE}" ]; then
                TASK_IDX=$(($(echo "${TASK_LINE}" | cut -d: -f1) - 1))
                LATEST_OUT=$(ls -t results/slurm/lstm_t2_*_${TASK_IDX}.out 2>/dev/null | head -1)
                if [ -n "${LATEST_OUT}" ]; then
                    echo "    Latest output: ${LATEST_OUT}"
                    tail -10 "${LATEST_OUT}" | sed 's/^/    | /'
                    LATEST_ERR="${LATEST_OUT%.out}.err"
                    if [ -f "${LATEST_ERR}" ] && [ "$(stat -c '%s' "${LATEST_ERR}")" -gt 0 ]; then
                        echo "    ERR:"
                        tail -5 "${LATEST_ERR}" | sed 's/^/    | /'
                    fi
                fi
            fi
        fi
    done
done

echo ""
echo "  T2 LSTM: ${T2_DONE}/25 complete, ${T2_MISS} missing"
if [ ${T2_MISS} -eq 0 ]; then
    add_summary "OK" "LSTM T2" "25/25 complete"
else
    add_summary "FAIL" "LSTM T2" "${T2_DONE}/25 complete, ${T2_MISS} missing"
fi

if [ ${T2_DONE} -gt 0 ]; then
    echo ""
    echo "  Results (test_J by H, mean ± std across seeds):"
    for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        VALS=""
        for SEED in ${SEEDS}; do
            S="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm/summary.json"
            if [ -f "${S}" ]; then
                J=$(python3 -c "import json; print(json.load(open('${S}')).get('test_J', '?'))" 2>/dev/null)
                VALS="${VALS} ${J}"
            fi
        done
        if [ -n "${VALS}" ]; then
            python3 -c "
import statistics
vals = [float(v) for v in '${VALS}'.split()]
n = len(vals)
m = statistics.mean(vals)
s = statistics.stdev(vals) if n > 1 else 0
print(f'    H={\"${H}\":>6s}  n={n}  mean={m:>10.4f}  std={s:>8.4f}')
" 2>/dev/null
        fi
    done
fi

# ══════════════════════════════════════════════════════════════════════════
# 3. GUO FILTER SWEEP
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 3. GUO FILTER SWEEP (petroleum carry-forward)"
echo "${SUBSEP}"

GUO_OUT=$(ls -t results/slurm/pt_guo_sweep_*.out 2>/dev/null | head -1)
if [ -n "${GUO_OUT}" ]; then
    GUO_JOB=$(echo "${GUO_OUT}" | grep -oP '\d+(?=\.out)')
    check_slurm_job "Guo sweep (job ${GUO_JOB})" "${GUO_OUT}"

    # Count result files
    N_GUO_JSON=$(ls results/historical/petroleum/eval_guo_sweep/carryforward_*.json 2>/dev/null | wc -l)
    echo "  Result JSONs: ${N_GUO_JSON} files in eval_guo_sweep/"
    if [ "${N_GUO_JSON}" -gt 0 ]; then
        ls -1 results/historical/petroleum/eval_guo_sweep/carryforward_*.json 2>/dev/null | sed 's/^/    /'
    fi
else
    echo -e "  ${YELLOW}[NOT RUN]${NC} No pt_guo_sweep output files found"
    add_summary "MISS" "Guo sweep" "no output files"
fi

# ══════════════════════════════════════════════════════════════════════════
# 4. PCA EQUITIES PHASE 0
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 4. PCA EQUITIES PHASE 0 (diagnostics)"
echo "${SUBSEP}"

PCA_OUT=$(ls -t results/slurm/pca_eq_phase0_*.out 2>/dev/null | head -1)
if [ -n "${PCA_OUT}" ]; then
    PCA_JOB=$(echo "${PCA_OUT}" | grep -oP '\d+(?=\.out)')
    check_slurm_job "PCA Phase 0 (job ${PCA_JOB})" "${PCA_OUT}"

    # Check result files
    for K in 2 3 4 5; do
        F="results/experimental/pca_equities/pca_residual_k${K}.csv"
        if [ -f "${F}" ]; then
            ROWS=$(wc -l < "${F}")
            echo "    pca_residual_k${K}.csv: ${ROWS} rows"
        fi
    done
    if [ -f "results/experimental/pca_equities/diagnostics/comparison_table.json" ]; then
        echo "    comparison_table.json: present"
        # Print STOP/GO verdict
        grep -A1 "RECOMMENDATION" "${PCA_OUT}" 2>/dev/null | sed 's/^/    /'
    fi
else
    echo -e "  ${YELLOW}[NOT RUN]${NC} No pca_eq_phase0 output files found"
    add_summary "MISS" "PCA Phase 0" "no output files"
fi

# ══════════════════════════════════════════════════════════════════════════
# 5. PETROLEUM EVAL (baseline + overlays)
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 5. PETROLEUM HISTORICAL EVAL (1404 + adjusted + sweeps)"
echo "${SUBSEP}"

for LABEL_OUT in \
    "Eval 1404:pt_eval_1404" \
    "Eval adjusted:pt_eval_adj" \
    "CF sweep:pt_cf_sweep" \
    ; do
    LABEL="${LABEL_OUT%%:*}"
    PREFIX="${LABEL_OUT##*:}"
    LATEST=$(ls -t results/slurm/${PREFIX}_*.out 2>/dev/null | head -1)
    if [ -n "${LATEST}" ]; then
        JOB=$(echo "${LATEST}" | grep -oP '\d+(?=\.out)')
        check_slurm_job "${LABEL} (job ${JOB})" "${LATEST}"
    else
        echo -e "  ${YELLOW}[N/A]${NC} ${LABEL}: no output files"
    fi
done

# ══════════════════════════════════════════════════════════════════════════
# 6. EQUITIES HISTORICAL EVAL
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 6. EQUITIES HISTORICAL EVAL"
echo "${SUBSEP}"

for LABEL_OUT in \
    "Eval 1404:eq_eval_1404" \
    "CF sweep:eq_cf_sweep" \
    ; do
    LABEL="${LABEL_OUT%%:*}"
    PREFIX="${LABEL_OUT##*:}"
    LATEST=$(ls -t results/slurm/${PREFIX}_*.out 2>/dev/null | head -1)
    if [ -n "${LATEST}" ]; then
        JOB=$(echo "${LATEST}" | grep -oP '\d+(?=\.out)')
        check_slurm_job "${LABEL} (job ${JOB})" "${LATEST}"
    else
        echo -e "  ${YELLOW}[N/A]${NC} ${LABEL}: no output files"
    fi
done

# ══════════════════════════════════════════════════════════════════════════
# 7. RECENT SACCT (last 30 jobs)
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SUBSEP}"
echo " 7. RECENT SLURM JOBS (sacct, last 30)"
echo "${SUBSEP}"
echo ""

printf "%-22s %-20s %-18s %-8s %-12s %-12s\n" \
       "JobID" "Name" "State" "Exit" "Elapsed" "MaxRSS"
echo "${SUBSEP}"

sacct -u "$(whoami)" \
    --format=JobID%22,JobName%20,State%18,ExitCode%8,Elapsed%12,MaxRSS%12 \
    --noheader --parsable2 \
    -S 2026-04-14 \
    | grep -v '\.batch' \
    | grep -v '\.extern' \
    | tail -30 \
    | while IFS='|' read -r jobid name state exit_code elapsed maxrss; do
        # Color based on state
        if [ "${state}" = "COMPLETED" ]; then
            COL="${GREEN}"
        elif echo "${state}" | grep -qE "FAILED|OUT_OF_MEMORY|TIMEOUT|CANCELLED"; then
            COL="${RED}"
        else
            COL="${YELLOW}"
        fi
        printf "${COL}%-22s %-20s %-18s${NC} %-8s %-12s %-12s\n" \
               "${jobid}" "${name}" "${state}" "${exit_code}" "${elapsed}" "${maxrss}"
    done

# ══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "${SEP}"
echo " FINAL SUMMARY"
echo "${SEP}"
echo ""
echo -e "${SUMMARY_LINES}"
echo ""

TOTAL=$((TOTAL_OK + TOTAL_FAIL + TOTAL_MISSING))
if [ ${TOTAL_FAIL} -eq 0 ] && [ ${TOTAL_MISSING} -eq 0 ]; then
    echo -e "${GREEN}All ${TOTAL} pipelines OK.${NC}"
elif [ ${TOTAL_FAIL} -eq 0 ]; then
    echo -e "${YELLOW}${TOTAL_OK} OK, ${TOTAL_MISSING} unknown/not-run.${NC}"
else
    echo -e "${RED}${TOTAL_FAIL} FAILED${NC}, ${TOTAL_OK} OK, ${TOTAL_MISSING} unknown."
fi

echo ""
echo "[check_all_pipelines] done $(date)"
